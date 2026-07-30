"""Persistent dual-session Databento Live feed with automatic reconnection."""
import datetime
import queue
import threading
import time

from .book import OrderBook
from .config import DATAFEED_QUEUE_SIZE, DATASET, TRADE_MIN_PREMIUM
from .deps import db
from .symbols import _parse_raw_symbol

class DataFeed(threading.Thread):
    """
    v14 dual-session x dual-thread data architecture.

    ┌──────────────────────────────────────────────────────────────┐
    │  Session A (cmbp-1)  │  Session B (trades)                   │
    │  Databento Live      │  Databento Live                       │
    │  callback: _enqueue  │  callback: _enqueue  (same function)  │
    └────────┬─────────────┴──────────┬───────────────────────────┘
             └──────────┬─────────────┘
                   queue.Queue(100_000)
                        │
                   FlowProcessor thread
                        ├─ SymbolMappingMsg → OrderBook.update_symbol()
                        ├─ CMBP1Msg         → OrderBook.update_quote()
                        └─ TradeMsg         → _handle_trade() → add_agg_flow()

    BBO low-latency guarantees:
      - the receive callback only enqueues (~100ns); no computation, no locking
      - FlowProcessor processing latency is fully isolated and never slows CMBP1 ingestion
      - the two sessions reconnect independently; one dropping does not affect the other
    """

    MAX_BACKOFF = 60

    def __init__(self, api_key: str, book: "OrderBook", today: datetime.date):
        super().__init__(name="DataFeed", daemon=True)
        self.api_key   = api_key
        self.book      = book
        self.today     = today
        self._stop     = threading.Event()
        self.connected = False                          # BBO session status
        self._record_queue: queue.Queue = queue.Queue(maxsize=DATAFEED_QUEUE_SIZE)

    def stop(self):
        self._stop.set()

    def run(self):
        # FlowProcessor must start before the Live connection opens, otherwise early messages are lost
        proc = threading.Thread(
            target=self._processor_loop,
            name="FlowProcessor",
            daemon=True,
        )
        proc.start()

        backoff = 5
        while not self._stop.is_set():
            try:
                self._connect_and_drain()
                backoff = 5
            except Exception as e:
                self.connected = False
                print(f"  [Feed] connection lost: {e}, reconnecting in {backoff}s...")
                self._stop.wait(timeout=backoff)
                backoff = min(backoff * 2, self.MAX_BACKOFF)

    # ── connection layer: two independent Live sessions ──────
    def _connect_and_drain(self):
        print("  [Feed] connecting to Databento Live (BBO + Trades)...")

        # Session A：BBO（cmbp-1）
        live_bbo = db.Live(key=self.api_key, slow_reader_behavior="warn")
        live_bbo.subscribe(dataset=DATASET, schema="cmbp-1",
                           stype_in="parent", symbols="SPXW.OPT")
        live_bbo.add_callback(self._enqueue_record)

        # Session B: tick-by-tick trades
        # Reason for a separate session: when both are subscribed on one session, the
        # SymbolMappingMsg for trades may arrive with a different iid and overwrite the
        # BBO session's mapping. Separate sessions fully isolate the two SymbolMapping streams.
        # Both sessions share the same _enqueue_record callback, so no extra synchronization is needed.
        live_trades = db.Live(key=self.api_key, slow_reader_behavior="warn")
        live_trades.subscribe(dataset=DATASET, schema="trades",
                              stype_in="parent", symbols="SPXW.OPT")
        live_trades.add_callback(self._enqueue_record)

        try:
            live_bbo.start()
            live_trades.start()
            self.connected = True
            print("  [Feed] BBO session + Trades session both connected")
            while not self._stop.is_set():
                time.sleep(1)
        finally:
            self.connected = False
            for live in (live_bbo, live_trades):
                try:
                    live.stop()
                except Exception:
                    pass

    # ── receive layer: ultra-light, enqueue only ────────────
    def _enqueue_record(self, rec):
        """
        Invoked from Databento Live's internal thread.
        Never performs computation or takes locks - put_nowait only.
        Silently drops when the queue is full (protection against the pre-close TradeMsg flood).
        """
        try:
            self._record_queue.put_nowait(rec)
        except queue.Full:
            pass

    # ── processing layer: dedicated FlowProcessor thread ────
    def _processor_loop(self):
        """Consume _record_queue continuously until _stop is set."""
        while not self._stop.is_set():
            try:
                rec = self._record_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self._process_record(rec)
            except Exception:
                pass  # keep the loop alive; a single bad message must not stop processing

    def _process_record(self, rec):
        """
        Message dispatch (formerly _on_record; the TradeMsg branch was added in v14).

        SymbolMappingMsg: sent by both sessions.
          - from the cmbp-1 session -> update OrderBook (iid -> raw_sym mapping)
          - from the trades session -> update OrderBook too; the iid may differ, but
            _handle_trade only needs iid_map to resolve raw_sym
        """

        # ── SymbolMappingMsg ─────────────────────────────────
        if isinstance(rec, db.SymbolMappingMsg):
            raw_sym = getattr(rec, "stype_out_symbol", "") or ""
            if not raw_sym:
                return
            parsed = _parse_raw_symbol(raw_sym, self.today)
            if parsed:
                strike, otype, exp = parsed
                if exp == self.today:
                    self.book.update_symbol(rec.instrument_id, raw_sym, strike, otype)
            return

        # ── CMBP1Msg: BBO update ────────────────────────────
        if isinstance(rec, db.CMBP1Msg):
            try:
                lvl = rec.levels[0]
                bid = lvl.pretty_bid_px
                ask = lvl.pretty_ask_px
                bsz = lvl.bid_sz
                asz = lvl.ask_sz
            except (IndexError, AttributeError):
                return
            if bid is None or ask is None:
                return
            try:
                if not (bid > 0.01 and ask > 0.01 and ask > bid):
                    return
            except TypeError:
                return
            self.book.update_quote(rec.instrument_id, bid, ask, bsz or 0, asz or 0)
            return

        # ── TradeMsg: v14 aggressive flow detection ─────────
        if isinstance(rec, db.TradeMsg):
            self._handle_trade(rec)

    def _handle_trade(self, rec):
        """
        v14 core: infer the aggressor side from TradeMsg, compute notional Delta impact and accumulate it.

        Filter chain (loosest to strictest):
          1. premium < TRADE_MIN_PREMIUM -> deep-OTM noise, drop
          2. size <= 0                   -> invalid print, drop
          3. iid not in iid_map          -> symbol not ready, drop
          4. no current BBO              -> aggressor side unknowable, drop
          5. mid-market fill (bid < px < ask) -> direction ambiguous, drop

        Impact computation:
          impact = size × premium × flow_sign × spot_sign
            flow_sign : Aggressive Buy = +1，Aggressive Sell = -1
            spot_sign : Call = +1 (dealer forced long delta -> pushes spot up)
                        Put  = -1 (dealer forced short delta -> pushes spot down)
        """
        # (1) parse the trade price (supports both the pretty_price attribute and fixed-point int64)
        try:
            trade_px = float(
                getattr(rec, "pretty_price", None) or rec.price / 1_000_000_000
            )
        except Exception:
            return
        if trade_px <= 0:
            return

        # (2) deep-OTM filter: low-premium contracts are noisy and their notional impact is negligible
        if trade_px < TRADE_MIN_PREMIUM:
            return

        # (3) size filter
        trade_sz = getattr(rec, "size", 0) or 0
        if trade_sz <= 0:
            return

        # ④ iid → raw_symbol → meta
        raw_sym = self.book.iid_map.get(rec.instrument_id)
        if not raw_sym:
            return
        sym_meta = self.book.sym_info.get(raw_sym)
        if not sym_meta:
            return

        # (5) compare against the current BBO to infer the aggressor (simplified Lee-Ready)
        quote = self.book.bbo.get(raw_sym)
        if not quote:
            return
        bid, ask = quote["bid"], quote["ask"]
        if bid <= 0 or ask <= 0:
            return

        if trade_px >= ask:
            flow_sign = 1      # lifting the offer -> buyer initiated (= Databento side 'B', bid aggressor)
        elif trade_px <= bid:
            flow_sign = -1     # hitting the bid   -> seller initiated (= Databento side 'A', ask aggressor)
        else:
            return             # mid-market fill, direction unclear, ignore

        # (6) compute and accumulate the notional Delta impact
        spot_sign = 1 if sym_meta["otype"] == "C" else -1
        impact    = trade_sz * trade_px * flow_sign * spot_sign
        self.book.add_agg_flow(impact)

        # v26: spread cost = what the aggressor paid for immediacy
        # Unlike premium (capital commitment), spread_cost reflects information-driven urgency
        mid_at_trade = (bid + ask) / 2.0
        spread_cost  = abs(trade_px - mid_at_trade) * trade_sz
        self.book.add_spread_cost(spread_cost)

        # v21: volume statistics (used for P/C ratio and the volume magnet)
        K_t = sym_meta["strike"]
        with self.book._flow_lock:
            entry = self.book.volume_by_strike.setdefault(K_t, {"C": 0, "P": 0})
            entry[sym_meta["otype"]] += trade_sz
            # Fix5: split aggressive buy/sell direction (aggressive flow breakdown)
            aentry = self.book.aggr_volume_by_strike.setdefault(
                K_t, {"C_buy": 0, "C_sell": 0, "P_buy": 0, "P_sell": 0}
            )
            otype = sym_meta["otype"]
            if otype == "C":
                if flow_sign > 0: aentry["C_buy"]  += trade_sz
                else:             aentry["C_sell"] += trade_sz
            else:
                if flow_sign > 0: aentry["P_buy"]  += trade_sz
                else:             aentry["P_sell"] += trade_sz
