"""Entry points for the three operating modes: live, backtest, and diagnose."""
import datetime
import os as _os
import time

import numpy as np

from .config import (
    LOCK_MIN,
    PROJECT_ROOT,
    SQUEEZE_FLOW_WINDOW,
    SQUEEZE_THRESHOLD,
    TRADE_MIN_PREMIUM,
    UPDATE_SEC,
    DATASET,
    _DATA_UNAVAILABLE,
)
from .book import OrderBook
from .data import (
    build_chain_from_book,
    build_chain_hist,
    get_0dte_symbols_hist,
    get_bbo_snapshot,
    get_oi,
    get_trades_agg_flow,
)
from .deps import db
from .feed import DataFeed
from .gravity import calc_gravity
from .report import print_result

def run_live(api_key):
    today    = datetime.date.today()
    date_str = today.strftime("%Y%m%d")

    print(f"\n=== LIVE MODE v14  {date_str} ===")
    print(f"    SQUEEZE_THRESHOLD={SQUEEZE_THRESHOLD}  "
          f"FLOW_WINDOW={SQUEEZE_FLOW_WINDOW}s  "
          f"MIN_PREMIUM=${TRADE_MIN_PREMIUM}")

    # ── Step 1: fetch OI ─────────────────────────────────
    hist_client = db.Historical(api_key)
    sym_df = get_0dte_symbols_hist(hist_client, date_str)
    if sym_df.empty:
        print("No 0DTE contracts, exiting"); return
    raw_syms = sym_df["raw_symbol"].tolist()
    oi_map   = get_oi(hist_client, date_str, raw_syms)

    # ── Step 2: start the DataFeed thread ─────────────────
    book = OrderBook()
    feed = DataFeed(api_key, book, today)
    feed.start()

    print("  [main] waiting for the feed to warm up...")
    for _ in range(30):
        time.sleep(1)
        n_sym, n_bbo = book.size()
        if n_sym > 100 and n_bbo > 50:
            break
    n_sym, n_bbo = book.size()
    print(f"  [main] feed warm-up complete: {n_sym} contracts  {n_bbo} BBO")

    # ── Step 3: main compute loop ─────────────────────────
    def t_close():
        now = datetime.datetime.now()
        close = now.replace(hour=16, minute=0, second=0, microsecond=0)
        return (close - now).total_seconds() / 60

    # v27 Fix-1 (run_backtest only): cumulative_aggr/spread_cost are not used on the run_live
    # path, because OrderBook already accumulates them via add_agg_flow / add_spread_cost.

    last_stable = None

    try:
        while True:
            now   = datetime.datetime.now()
            t_min = t_close()

            if t_min <= 0:
                print("Market closed."); break
            if now.hour < 9 or (now.hour == 9 and now.minute < 30):
                print(f"  Waiting for the open... ({now.strftime('%H:%M:%S')})"); time.sleep(30); continue

            sym_info, bbo = book.snapshot()
            n_sym, n_bbo  = len(sym_info), len(bbo)

            print(f"\n[{now.strftime('%H:%M:%S')}] {t_min:.0f}min left | "
                  f"Feed: {'ok' if feed.connected else 'reconnecting'} | "
                  f"Book: {n_sym} contracts {n_bbo} BBO | "
                  f"Queue: {feed._record_queue.qsize()}")

            if n_bbo < 20:
                print("  Not enough BBO, skipping"); time.sleep(30); continue

            spot_approx = last_stable.get("P_pcp", 7000) if last_stable else 7000
            records     = build_chain_from_book(sym_info, bbo, oi_map, spot_approx)

            if not records:
                print("  No valid contracts"); time.sleep(30); continue

            spot = np.mean([r["strike"] for r in
                            sorted(records, key=lambda x: abs(x["strike"] - spot_approx))[:4]])

            # v14: fetch the net aggressive flow over the past SQUEEZE_FLOW_WINDOW seconds
            agg_flow = book.get_recent_agg_flow(SQUEEZE_FLOW_WINDOW)
            # v26: the spread cost the aggressor actually paid
            spread_cost_total = book.get_recent_spread_cost(SQUEEZE_FLOW_WINDOW)
            # v21: take a volume snapshot (thread-safe)
            with book._flow_lock:
                vol_snapshot  = dict(book.volume_by_strike)
                aggr_snapshot = dict(book.aggr_volume_by_strike)

            result = calc_gravity(records, spot, t_min, last_stable,
                                   agg_flow=agg_flow,
                                   volume_by_strike=vol_snapshot,
                                   aggr_volume_by_strike=aggr_snapshot,
                                   book=book,                    # v26: quote magnet
                                   spread_cost=spread_cost_total)# v26: spread cost

            if result and not result.get("locked") and t_min >= LOCK_MIN:
                last_stable = result.copy()

            print_result(result)

            if result:
                # v23: a single rolling JSONL file (replaces the v22 one-.txt-per-snapshot scheme)
                #   - log location: <script_dir>/snapshots/snapshots_YYYYMMDD.jsonl
                #   - append mode, one JSON object per line, easy to parse later with pandas / jq
                #   - numpy scalars/arrays fall back to default=str for serialization
                import json as _json
                _snap_dir  = _os.path.join(str(PROJECT_ROOT),
                                           "snapshots")
                _os.makedirs(_snap_dir, exist_ok=True)
                _snap_path = _os.path.join(_snap_dir, f"snapshots_{date_str}.jsonl")
                try:
                    with open(_snap_path, "a", encoding="utf-8") as f:
                        f.write(_json.dumps(result, default=str, ensure_ascii=False) + "\n")
                except Exception as _e:
                    print(f"  [WARN] failed to write snapshot: {_e}")

            time.sleep(UPDATE_SEC)

    finally:
        print("\n[main] stopping DataFeed...")
        feed.stop()
        feed.join(timeout=10)
        print("[main] exit.")

def run_backtest(api_key, date_str, actual_close=None):
    client = db.Historical(api_key)
    print(f"\n=== BACKTEST {date_str} ===\n")
    sym_df = get_0dte_symbols_hist(client, date_str)
    if sym_df.empty: print("No 0DTE contracts"); return

    raw_syms             = sym_df["raw_symbol"].tolist()
    oi_map               = get_oi(client, date_str, raw_syms)
    results, last_stable = [], None

    # v27 Fix-1: cumulative aggressive volume + spread cost for the day
    # Physical meaning: the cumulative position the dealer actually built + the aggressor's total information spend for the day
    # Each snapshot adds its window-only data into the cumulative totals, which are passed to calc_gravity
    cumulative_aggr: dict       = {}     # K -> {C_buy/C_sell/P_buy/P_sell}
    cumulative_spread_cost: float = 0.0

    base  = datetime.datetime.strptime(f"{date_str}T09:30:00", "%Y%m%dT%H:%M:%S")
    times = [base + datetime.timedelta(minutes=m) for m in range(0, 391, 10)]

    # v23: squeeze_history warm-up (fixes flow_z=0 on the first backtest round)
    # Seed the history with 8 copies of the opening squeeze_multiplier so the z-score is usable from round 2.
    # Practical effect: an unusually large first-round flow (gap day) is immediately recognized as an outlier.
    _backtest_sq_seed: list = []   # filled after the first round, then passed into last_stable

    for dt in times:
        snap  = dt.strftime("%Y-%m-%dT%H:%M:%S")
        t_min = (dt.replace(hour=16, minute=0) - dt).total_seconds() / 60
        if t_min <= 0: break
        print(f"\n[{snap[11:16]}] {t_min:.0f}min left")
        spot_approx = (last_stable.get("P_pcp") if last_stable
                       else float(sym_df["strike"].median())
                       if not sym_df.empty else 7000)
        bbo_df      = get_bbo_snapshot(client, date_str, snap, raw_syms, spot_approx)
        if bbo_df is _DATA_UNAVAILABLE: break   # the API data ends here, all later timestamps are invalid
        if bbo_df.empty: print("  No BBO data"); continue
        records = build_chain_hist(sym_df, bbo_df, oi_map, spot_approx)
        if not records: print("  No valid contracts"); continue
        spot = np.mean([r["strike"] for r in
                        sorted(records, key=lambda x: abs(x["strike"] - spot_approx))[:4]])

        # v14: backtest aggressive flow (historical trades schema, the side field gives the aggressor directly)
        # v26: also returns spread_cost and aggr_volume_by_strike
        # v27 Fix-1: accumulate aggr_volume_by_strike for the day (no longer reset per snapshot)
        agg_flow, spread_cost_total, aggr_volume_snapshot = get_trades_agg_flow(
            client, date_str, snap, raw_syms, sym_df,
            spot_approx=spot, window_sec=SQUEEZE_FLOW_WINDOW,
            bbo_df=bbo_df,
        )

        # Add into the day's cumulative totals (physically: the net short position the dealer actually built)
        for _K_acc, _vol_acc in (aggr_volume_snapshot or {}).items():
            _entry_acc = cumulative_aggr.setdefault(
                _K_acc, {"C_buy": 0, "C_sell": 0, "P_buy": 0, "P_sell": 0}
            )
            for _k_acc, _v_acc in _vol_acc.items():
                _entry_acc[_k_acc] += _v_acc

        # cumulative_spread_cost accumulates likewise (reflecting the aggressor's total information spend for the day)
        cumulative_spread_cost += float(spread_cost_total)

        print(f"  [FLOW] window: agg_flow={agg_flow:+.0f}  spread_cost={spread_cost_total:.0f}")
        print(f"  [FLOW] cumul:  strikes={len(cumulative_aggr)}  spread_cost_total={cumulative_spread_cost:.0f}")

        # Pass the cumulative totals to calc_gravity (aggr_volume reflects the day's accumulated position)
        # agg_flow / spread_cost still use the window version (momentum signals need time decay)
        result = calc_gravity(records, spot, t_min, last_stable,
                              agg_flow=agg_flow,
                              volume_by_strike=None,
                              aggr_volume_by_strike=cumulative_aggr,        # v27 Fix-1: cumulative version
                              book=None,                                    # no OrderBook in the backtest
                              spread_cost=spread_cost_total)                # v26
        if result and not result.get("locked") and t_min >= LOCK_MIN:
            last_stable = result.copy()
            # v23: after the first round, seed squeeze_history with this round's squeeze_multiplier (8 copies)
            # so the z-score is computable from round 2 and the critical opening window no longer relies on a fixed threshold
            if not _backtest_sq_seed:
                _sq0 = float(result.get("squeeze_multiplier", 0.0))
                _backtest_sq_seed = [_sq0] * 8
                last_stable["squeeze_history"] = _backtest_sq_seed[:]
        print_result(result, actual_close)
        if result: results.append(result)

    if actual_close and results:
        def _mae(key):
            xs = [abs(float(r[key]) - actual_close) for r in results
                  if r.get(key) is not None]
            return (np.mean(xs), len(xs)) if xs else (float("nan"), 0)

        errs   = [abs(r.get("P_gravity", r.get("P_pcp", 7000)) - actual_close) for r in results if r.get("P_gravity") is not None]
        hits   = [1 for r in results if r.get("lower") and r.get("upper") and r["lower"] <= actual_close <= r["upper"]]
        e_errs = [abs(r.get("P_energy", r.get("P_pcp", 7000)) - actual_close) for r in results if r.get("P_energy") is not None]
        print(f"\nActual close: {actual_close}")
        print(f"P_gravity  MAE={np.mean(errs):.2f}  hit rate (RND interval)={len(hits)/len(results)*100:.1f}%")
        print(f"P_energy   MAE={np.mean(e_errs):.2f}")

        # ── v31-fix: the real forecast output is close_pred, so it must be evaluated separately ──
        #   The old version only looked at P_gravity, but ConfDamp/PatchA/weight tuning all move close_pred,
        #   which is decoupled from P_gravity, so tuning showed no change in MAE.
        #   Also compares median / mode / mean side by side (modeling doc section 8.3 + the memo A/B plan):
        #     - close_pred (median-based) should have MAE <= mode/mean (if not, check the measure correction)
        cp_mae, cp_n   = _mae("close_pred")
        med_mae, _     = _mae("rnd_median")
        mode_mae, _    = _mae("rnd_mode")
        mean_mae, _    = _mae("rnd_mean")
        bkt_mae, _     = _mae("close_bucket")
        print(f"── Close forecast A/B (n={cp_n}) ──")
        print(f"close_pred MAE={cp_mae:.2f}   <- main forecast (continuous, MAE target)")
        print(f"close_bucket MAE={bkt_mae:.2f}  <- pin classification (mode -> 5pt)")
        print(f"  Pure RND quantile reference: median={med_mae:.2f}  mode={mode_mae:.2f}  mean={mean_mae:.2f}")
        # close_pred hit rate (a hit means landing within +/-0.5 sigma, which discriminates better than the RND 90% interval)
        _sig_mean = np.mean([r.get("sigma_em", 20.0) or 20.0 for r in results])
        cp_hits = sum(1 for r in results if r.get("close_pred") is not None
                      and abs(float(r["close_pred"]) - actual_close) < 0.5 * _sig_mean)
        print(f"close_pred hit rate (+/-0.5 sigma ~= {0.5*_sig_mean:.0f}pt)={cp_hits/len(results)*100:.1f}%")

def run_diagnose(api_key, date_str):
    client = db.Historical(api_key)
    print(f"\n=== DIAGNOSE {date_str} ===\n")
    sym_df = get_0dte_symbols_hist(client, date_str)
    if sym_df.empty: return
    raw_syms = sym_df["raw_symbol"].tolist()[:5]
    date     = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"

    # ── cmbp-1 structure ──────────────────────────────────────
    print("--- cmbp-1 columns ---")
    try:
        df = client.timeseries.get_range(
            dataset=DATASET, schema="cmbp-1", symbols=raw_syms,
            start=f"{date}T14:00:00-04:00", end=f"{date}T14:01:00-04:00", limit=5,
        ).to_df().reset_index()
        print(f"  columns: {list(df.columns)}")
        if not df.empty:
            print(df[["instrument_id", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]].head())
    except Exception as e:
        print(f"  {e}")

    # ── v14: trades structure diagnostics ─────────────────────
    print("\n--- trades columns & sample (critical for diagnosing agg_flow=0) ---")
    try:
        df_t = client.timeseries.get_range(
            dataset=DATASET, schema="trades", symbols=raw_syms,
            start=f"{date}T15:00:00-04:00", end=f"{date}T15:02:00-04:00", limit=20,
        ).to_df().reset_index()
        print(f"  columns: {list(df_t.columns)}")
        print(f"  rows: {len(df_t)}")
        if not df_t.empty:
            print(f"  first 5 rows:\n{df_t.head()}")
            # Distribution of the side field (tells you whether it is a string or an integer)
            if "side" in df_t.columns:
                print(f"\n  side value counts: {df_t['side'].value_counts().to_dict()}")
                print(f"  side dtype : {df_t['side'].dtype}")
            else:
                print("  side column is missing!")
            # symbol column check
            for col in ("symbol", "raw_symbol", "instrument_id"):
                if col in df_t.columns:
                    print(f"  symbol column candidate '{col}': {df_t[col].iloc[0] if len(df_t) else 'N/A'}")
    except Exception as e:
        print(f"  trades diagnostics failed: {e}")
