"""Databento retrieval: open interest, definitions, BBO snapshots, and trade flow."""
import datetime
import time

import numpy as np
import pandas as pd

from .config import (
    DATASET,
    SPOT_RANGE,
    SQUEEZE_FLOW_WINDOW,
    TRADE_MIN_PREMIUM,
    _DATA_UNAVAILABLE,
)

def get_oi(client, date_str, raw_symbols):
    import re
    date   = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
    oi_map = {}
    print("  [OI] fetching statistics...")
    oi_end = f"{date}T09:35:00-04:00"

    def _parse_batch(df_stat):
        if df_stat.empty or "stat_type" not in df_stat.columns:
            return
        for _, row in df_stat[df_stat["stat_type"] == 9].iterrows():
            raw = row.get("symbol") or row.get("raw_symbol")
            val = row.get("quantity", 0) or 0
            if raw and val > 0:
                oi_map[str(raw).strip()] = float(val)

    for i in range(0, len(raw_symbols), 500):
        try:
            data = client.timeseries.get_range(
                dataset=DATASET, schema="statistics",
                symbols=raw_symbols[i:i + 500], stype_in="raw_symbol",
                start=f"{date}T00:00:00-04:00", end=oi_end,
            )
            _parse_batch(data.to_df())
        except Exception as e:
            err = str(e)
            m   = re.search(r"available up to '([^']+)'", err)
            if m:
                try:
                    avail_end = datetime.datetime.fromisoformat(m.group(1))
                    safe_end  = avail_end - datetime.timedelta(seconds=30)
                    data = client.timeseries.get_range(
                        dataset=DATASET, schema="statistics",
                        symbols=raw_symbols[i:i + 500], stype_in="raw_symbol",
                        start=f"{date}T00:00:00-04:00", end=safe_end,
                    )
                    _parse_batch(data.to_df())
                except Exception:
                    pass
    print(f"  [OI] done: {len(oi_map)} records")
    return oi_map

def get_0dte_symbols_hist(client, date_str, max_retries=3):
    import re
    date = datetime.date.fromisoformat(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}")
    print("  [DEF] fetching 0DTE definitions...")

    end_param = (date + datetime.timedelta(days=1)
                 if date < datetime.date.today()
                 else datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=20))

    last_err = None
    df = pd.DataFrame()
    for attempt in range(max_retries):
        try:
            df = client.timeseries.get_range(
                dataset=DATASET, schema="definition",
                symbols="SPXW.OPT", stype_in="parent",
                start=date, end=end_param,
            ).to_df()
            last_err = None
            break
        except Exception as e:
            last_err = e
            err = str(e)
            m = re.search(r"available up to '([^']+)'", err)
            if m:
                try:
                    avail_end = datetime.datetime.fromisoformat(m.group(1))
                    end_param = avail_end - datetime.timedelta(seconds=30)
                    continue
                except Exception:
                    pass
            if "504" in err or "timeout" in err.lower():
                time.sleep(10 * (attempt + 1))
            else:
                print(f"  [ERROR] {e}"); return pd.DataFrame()

    if last_err or df.empty:
        print(f"  [ERROR] {last_err}"); return pd.DataFrame()

    df = df[df["expiration"].dt.date == date].copy()
    df["strike"] = df["strike_price"].astype(float)
    df["otype"]  = df["instrument_class"].map({"C": "C", "P": "P"})
    df = df[df["otype"].isin(["C", "P"])]
    result = df[["instrument_id", "raw_symbol", "strike", "otype"]].drop_duplicates("raw_symbol")
    print(f"  [DEF] {len(result)} contracts  Strike: {result['strike'].min():.0f}-{result['strike'].max():.0f}")
    return result

def build_chain_from_book(sym_info: dict, bbo: dict, oi_map: dict, spot: float):
    records = []
    for raw_sym, meta in sym_info.items():
        quote = bbo.get(raw_sym)
        if quote is None:
            continue
        K     = meta["strike"]
        otype = meta["otype"]
        bid   = quote["bid"]
        ask   = quote["ask"]
        if bid <= 0 or ask <= 0 or ask <= bid:
            continue
        if spot > 0 and abs(K - spot) / spot > SPOT_RANGE * 2:
            continue

        mid       = quote["mid"]
        spread    = ask - bid
        raw_depth = quote["bid_sz"] + quote["ask_sz"]
        depth     = raw_depth if raw_depth > 0 else (1.0 / spread if spread > 0 else 1.0)
        oi_val    = oi_map.get(raw_sym, 0.0)

        records.append({
            "instrument_id": meta["instrument_id"],
            "raw_symbol":    raw_sym,
            "strike": K, "otype": otype,
            "bid": bid, "ask": ask, "mid": mid,
            "spread": spread, "depth": depth,
            "liquidity": depth / spread if spread > 0 else 0,
            "oi": oi_val,
        })
    return records

def get_bbo_snapshot(client, date_str, snapshot_time, raw_symbols, spot_approx=7000):
    def parse_strike(sym):
        try: return int(sym.strip()[-8:]) / 1000
        except: return None

    lo, hi   = spot_approx * 0.95, spot_approx * 1.05
    filtered = [s for s in raw_symbols if lo <= (parse_strike(s) or 0) <= hi]
    if not filtered: filtered = raw_symbols[:300]
    print(f"  [BBO] @ {snapshot_time[11:16]}  contracts:{len(filtered)}")

    snap_et = pd.Timestamp(snapshot_time).tz_localize("America/New_York")
    open_et = pd.Timestamp(
        f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}T09:30:00"
    ).tz_localize("America/New_York")
    start_et = max(snap_et - pd.Timedelta(minutes=5), open_et)
    end_et   = snap_et + pd.Timedelta(minutes=1)
    if (end_et - start_et).total_seconds() < 120:
        end_et = start_et + pd.Timedelta(minutes=2)

    def fmt_tz(ts):
        s   = ts.strftime("%Y-%m-%dT%H:%M:%S")
        off = ts.strftime("%z")
        return s + off[:3] + ":" + off[3:]

    all_rows = []
    import re as _re_bbo
    # On data_end_after_available_end, clamp end once globally and retry
    _clamped_end = None   # the globally clamped end (reused by all batches so it only triggers once)
    for i in range(0, len(filtered), 200):
        _end_to_use = fmt_tz(_clamped_end) if _clamped_end else fmt_tz(end_et)
        try:
            df_b = client.timeseries.get_range(
                dataset=DATASET, schema="cmbp-1",
                symbols=filtered[i:i + 200],
                start=fmt_tz(start_et), end=_end_to_use, limit=30000,
            ).to_df()
            if not df_b.empty: all_rows.append(df_b)
        except Exception as e:
            err = str(e)
            if "data_start_after_available_end" in err:
                # start is out of range too -> this timestamp and everything after is invalid, abort the whole backtest
                _m = _re_bbo.search(r"available end of [^(]+\('([^']+)'\)", err)
                _avail = _m.group(1) if _m else "unknown"
                print(f"  [BBO] Databento data ends at {_avail}; all later snapshots are unavailable -> aborting backtest")
                return _DATA_UNAVAILABLE
            elif "data_end_after_available_end" in err:
                # end is beyond the available range -> extract the cutoff from the error message, clamp and retry this batch
                _m = _re_bbo.search(r"available up to '([^']+)'", err)
                if _m:
                    try:
                        _avail_ts = pd.Timestamp(_m.group(1))
                        _clamped_end = _avail_ts - pd.Timedelta(seconds=30)
                        print(f"  [BBO] end out of range, clamping to {_clamped_end.strftime('%H:%M')} ET and retrying...")
                        df_b = client.timeseries.get_range(
                            dataset=DATASET, schema="cmbp-1",
                            symbols=filtered[i:i + 200],
                            start=fmt_tz(start_et), end=fmt_tz(_clamped_end), limit=30000,
                        ).to_df()
                        if not df_b.empty: all_rows.append(df_b)
                    except Exception as e2:
                        if "No data" not in str(e2):
                            print(f"  cmbp-1 retry error: {e2}")
                else:
                    print(f"  cmbp-1 error: {e}")
            elif "No data" not in err:
                print(f"  cmbp-1 error: {e}")

    if not all_rows: return pd.DataFrame()
    df       = pd.concat(all_rows, ignore_index=True).reset_index()
    sort_col = "ts_recv" if "ts_recv" in df.columns else df.columns[0]
    grp_col  = "symbol" if ("symbol" in df.columns and df["symbol"].notna().any()) else "instrument_id"
    df       = df.sort_values(sort_col).groupby(grp_col).last().reset_index()
    if "bid_px_00" in df.columns and "ask_px_00" in df.columns:
        df["midprice"] = (df["bid_px_00"] + df["ask_px_00"]) / 2
    print(f"  [BBO] records:{len(df)}  valid mid:{df['midprice'].notna().sum() if 'midprice' in df.columns else 0}")
    return df

def build_chain_hist(sym_df, bbo_df, oi_map, spot):
    if sym_df.empty or bbo_df.empty: return []
    merged  = sym_df.merge(bbo_df, on="instrument_id", how="inner")
    records = []
    for _, row in merged.iterrows():
        K, otype = float(row["strike"]), row["otype"]
        bid = float(row.get("bid_px_00") or 0)
        ask = float(row.get("ask_px_00") or 0)
        if bid <= 0 or ask <= 0 or ask <= bid: continue
        if spot > 0 and abs(K - spot) / spot > SPOT_RANGE * 2: continue
        mid_col = row.get("midprice")
        mid     = float(mid_col) if mid_col and not np.isnan(float(mid_col)) and float(mid_col) > 0 else (bid + ask) / 2
        spread  = ask - bid
        rd      = float(row.get("bid_sz_00") or 0) + float(row.get("ask_sz_00") or 0)
        depth   = rd if rd > 0 else (1.0 / spread if spread > 0 else 1.0)
        raw_sym = str(row.get("raw_symbol") or "").strip()
        records.append({
            "instrument_id": int(row["instrument_id"]),
            "raw_symbol": raw_sym, "strike": K, "otype": otype,
            "bid": bid, "ask": ask, "mid": mid, "spread": spread, "depth": depth,
            "liquidity": depth / spread if spread > 0 else 0,
            "oi": oi_map.get(raw_sym, 0.0),
        })
    return records

def get_trades_agg_flow(client, date_str, snapshot_time, raw_symbols, sym_df,
                        spot_approx, window_sec=SQUEEZE_FLOW_WINDOW,
                        bbo_df=None):
    """
    Backtest version of the net aggressive Delta flow.

    v26 upgrade: returns (agg_flow, spread_cost_total, aggr_volume_by_strike)
      aggr_volume_by_strike feeds the backtest intraday GEX drift / wall_defensibility

    Aggressor inference (two paths, highest priority first):

    (1) the side field (used directly whenever it is not 'N')
       Databento convention (see the official docs):
         side = 'A' (ask) -> sell aggressor -> flow_sign = -1
         side = 'B' (bid) -> buy aggressor  -> flow_sign = +1

    (2) tick-rule fallback (side='N', the norm for OPRA historical data)
       current price > previous -> uptick   -> buy aggressor
       current price < previous -> downtick -> sell aggressor
       current price = previous -> inherit the last valid direction

    Impact formula: size x price x flow_sign x spot_sign
      spot_sign = +1 (Call)，-1 (Put)
    """
    snap_et  = pd.Timestamp(snapshot_time).tz_localize("America/New_York")
    start_et = snap_et - pd.Timedelta(seconds=window_sec)
    open_et  = pd.Timestamp(
        f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}T09:30:00"
    ).tz_localize("America/New_York")
    start_et = max(start_et, open_et)

    if start_et >= snap_et:
        return 0.0, 0.0, {}

    def _strike(sym):
        try: return int(sym.strip()[-8:]) / 1000
        except: return None

    lo, hi   = spot_approx * 0.95, spot_approx * 1.05
    filtered = [s for s in raw_symbols if lo <= (_strike(s) or 0) <= hi]
    if not filtered:
        return 0.0, 0.0, {}

    sym_otype = {str(r).strip(): o
                 for r, o in zip(sym_df["raw_symbol"], sym_df["otype"])}
    sym_strike = {str(r).strip(): float(k)
                  for r, k in zip(sym_df["raw_symbol"], sym_df["strike"])}
    iid_otype = {int(i): o
                 for i, o in zip(sym_df["instrument_id"], sym_df["otype"])}
    iid_strike = {int(i): float(k)
                  for i, k in zip(sym_df["instrument_id"], sym_df["strike"])}

    def fmt_tz(ts):
        s   = ts.strftime("%Y-%m-%dT%H:%M:%S")
        off = ts.strftime("%z")
        return s + off[:3] + ":" + off[3:]

    agg_flow    = 0.0
    spread_cost_total = 0.0   # v26
    aggr_volume_by_strike: dict = {}   # v26
    total_rows  = 0
    passed_rows = 0
    side_used   = 0
    tick_used   = 0

    # v26: build an approximate raw_sym -> mid map from bbo_df (used for spread cost)
    raw_to_mid = {}
    if bbo_df is not None and not bbo_df.empty:
        try:
            for _, br in bbo_df.iterrows():
                rs = str(br.get("raw_symbol") or br.get("symbol") or "").strip()
                if not rs:
                    continue
                bid_v = float(br.get("bid_px_00") or 0)
                ask_v = float(br.get("ask_px_00") or 0)
                if bid_v > 0 and ask_v > 0:
                    raw_to_mid[rs] = (bid_v + ask_v) / 2.0
        except Exception:
            pass

    for i in range(0, len(filtered), 500):
        try:
            df = client.timeseries.get_range(
                dataset=DATASET, schema="trades",
                symbols=filtered[i:i + 500], stype_in="raw_symbol",
                start=fmt_tz(start_et), end=fmt_tz(snap_et),
            ).to_df().reset_index()
        except Exception as e:
            if "No data" not in str(e):
                print(f"  [FLOW] trades error @{snapshot_time[11:16]}: {e}")
            continue

        if df.empty:
            continue

        total_rows += len(df)

        # Sort by time (the tick rule depends on ordering)
        ts_col = next((c for c in ("ts_event", "ts_recv") if c in df.columns), None)
        if ts_col:
            df = df.sort_values(ts_col)

        # Per-symbol tick rule state
        last_prices: dict = {}
        last_signs:  dict = {}

        for _, row in df.iterrows():
            # (1) otype + strike (the symbol column may carry trailing spaces, so strip before lookup)
            raw_sym = None
            for col in ("symbol", "raw_symbol"):
                if col in df.columns:
                    v = str(row.get(col, "")).strip()
                    if v:
                        raw_sym = v
                        break
            otype = sym_otype.get(raw_sym) if raw_sym else None
            K_t   = sym_strike.get(raw_sym) if raw_sym else None
            if otype is None and "instrument_id" in df.columns:
                try:
                    iid_v = int(row["instrument_id"])
                    otype = iid_otype.get(iid_v)
                    if K_t is None:
                        K_t = iid_strike.get(iid_v)
                except Exception:
                    pass
            if otype is None:
                continue

            # ② price
            try:
                price = float(row.get("price", 0) or 0)
            except Exception:
                continue
            if price < TRADE_MIN_PREMIUM:
                continue

            # ③ size
            try:
                size = int(row.get("size", 0) or 0)
            except Exception:
                continue
            if size <= 0:
                continue

            # (4) aggressor direction: side first, fall back to the tick rule on 'N'
            side = str(row.get("side", "N")).strip().upper()
            key  = raw_sym or str(row.get("instrument_id", ""))

            if side == "A":
                flow_sign = -1
                last_signs[key]  = -1
                last_prices[key] = price
                side_used += 1
            elif side == "B":
                flow_sign = 1
                last_signs[key]  = 1
                last_prices[key] = price
                side_used += 1
            else:
                prev = last_prices.get(key)
                last_prices[key] = price
                if prev is None:
                    continue

                # v27 Fix-5: a price too close to mid is most likely mechanical flow, so filter it out
                # OPRA historical data is 100% side='N', so everything goes through the tick rule.
                # In quiet periods a single print crossing the midpoint gets misread as an aggressor.
                # Keep only prints that paid a real spread cost (information driven).
                _mid_filter_v = raw_to_mid.get(raw_sym) if raw_sym else None
                if _mid_filter_v is not None and _mid_filter_v > 0:
                    # The spread is unavailable (the trades schema has no bid/ask),
                    # so use max(0.05, mid x 0.5%) as the minimum spread estimate
                    _spread_est = max(0.05, _mid_filter_v * 0.005)
                    if abs(price - _mid_filter_v) < 0.25 * _spread_est:
                        continue   # mechanical flow, skip

                if price > prev:
                    flow_sign = 1;  last_signs[key] = 1
                elif price < prev:
                    flow_sign = -1; last_signs[key] = -1
                else:
                    flow_sign = last_signs.get(key, 0)
                if flow_sign == 0:
                    continue
                tick_used += 1

            spot_sign  = 1 if otype == "C" else -1
            agg_flow  += size * price * flow_sign * spot_sign
            passed_rows += 1

            # v26: spread cost = |trade_px - mid| × size
            mid_v = raw_to_mid.get(raw_sym) if raw_sym else None
            if mid_v is not None and mid_v > 0:
                spread_cost_total += abs(price - mid_v) * size

            # v26: aggressive volume by strike
            if K_t is not None:
                entry = aggr_volume_by_strike.setdefault(
                    K_t, {"C_buy": 0, "C_sell": 0, "P_buy": 0, "P_sell": 0}
                )
                if otype == "C":
                    if flow_sign > 0: entry["C_buy"]  += size
                    else:             entry["C_sell"] += size
                else:
                    if flow_sign > 0: entry["P_buy"]  += size
                    else:             entry["P_sell"] += size

    if total_rows > 0:
        print(f"  [FLOW] total={total_rows} passed={passed_rows} "
              f"side={side_used} tick={tick_used} "
              f"agg_flow={agg_flow:+.2f}  "
              f"spread_cost={spread_cost_total:.2f}  "
              f"aggr_strikes={len(aggr_volume_by_strike)}")
    else:
        print(f"  [FLOW] no trade data @{snapshot_time[11:16]}")

    return agg_flow, spread_cost_total, aggr_volume_by_strike
