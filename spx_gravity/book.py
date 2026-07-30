"""Thread-safe in-memory order book shared by the feed and compute threads."""
import threading
import time
from collections import deque

import numpy as np

class OrderBook:
    """
    Persistent in-memory snapshot. Written by the DataFeed thread, read by the ComputeEngine thread.

    Structure:
        sym_info         : raw_symbol → {instrument_id, strike, otype}
        bbo              : raw_symbol → {bid, ask, bid_sz, ask_sz, mid, ts}
        iid_map          : instrument_id → raw_symbol
        agg_flow_events  : deque[(monotonic_ts, impact)]  <- added in v14
    """

    def __init__(self):
        self._lock      = threading.RLock()
        self._flow_lock = threading.Lock()    # separate lock: high-frequency TradeMsg writes must not block BBO reads
        self.sym_info   = {}
        self.bbo        = {}
        self.iid_map    = {}
        self.agg_flow_events: deque = deque()  # (monotonic_ts, impact)
        # v21: volume statistics (Strike x Put/Call, used for P/C ratio and the volume magnet)
        self.volume_by_strike: dict = {}       # K → {"C": int, "P": int}
        self.aggr_volume_by_strike: dict = {}  # K → {"C_buy","C_sell","P_buy","P_sell"}
        # added in v26: cumulative spread cost ("the premium paid for immediacy")
        self.spread_cost_events: deque = deque()  # (monotonic_ts, cost)
        # added in v26: quote stability history (per raw_symbol -> rolling (ts, spread, depth))
        from collections import defaultdict as _dd
        self.quote_history: dict = _dd(lambda: deque(maxlen=300))

    # ── symbol / BBO writes (called by the BBO session's FlowProcessor) ──
    def update_symbol(self, iid: int, raw_sym: str, strike: float, otype: str):
        with self._lock:
            self.iid_map[iid] = raw_sym
            self.sym_info[raw_sym] = {
                "instrument_id": iid,
                "raw_symbol":    raw_sym,
                "strike":        strike,
                "otype":         otype,
            }

    def update_quote(self, iid: int, bid: float, ask: float,
                     bid_sz: int, ask_sz: int):
        with self._lock:
            raw = self.iid_map.get(iid)
            if raw is None:
                return
            self.bbo[raw] = {
                "bid": bid, "ask": ask,
                "bid_sz": bid_sz, "ask_sz": ask_sz,
                "mid": (bid + ask) / 2,
                "ts":  time.monotonic(),
            }
            # v26: record quote history for the stability score (late-session quote magnet)
            # spread + depth + timestamp, maxlen=300 ~= 5 min of high-frequency updates
            self.quote_history[raw].append(
                (time.monotonic(), ask - bid, (bid_sz or 0) + (ask_sz or 0))
            )

    # ── v14: aggressive flow writes (called by the Trades session's FlowProcessor)
    def add_agg_flow(self, impact: float):
        """O(1) append, called at high frequency by the FlowProcessor thread."""
        ts = time.monotonic()
        with self._flow_lock:
            self.agg_flow_events.append((ts, impact))

    # ── v26: spread cost accumulation ──────────────────────
    def add_spread_cost(self, cost: float):
        """Record the true cost of one aggressive fill crossing the spread (abs(trade_px - mid) * size)."""
        ts = time.monotonic()
        with self._flow_lock:
            self.spread_cost_events.append((ts, cost))

    def get_recent_agg_flow(self, window_sec: float = 120.0) -> float:
        """
        Return the net aggressive Delta accumulated over the past window_sec seconds.
        Amortized O(1) left-side trimming, O(k) summation, k <= number of active events.
        Called once per iteration by the ComputeEngine main loop.
        """
        cutoff = time.monotonic() - window_sec
        with self._flow_lock:
            while self.agg_flow_events and self.agg_flow_events[0][0] < cutoff:
                self.agg_flow_events.popleft()
            return sum(ev[1] for ev in self.agg_flow_events)

    def get_recent_spread_cost(self, window_sec: float = 120.0) -> float:
        """v26: total spread cost over the past window_sec seconds (what aggressors actually paid)."""
        cutoff = time.monotonic() - window_sec
        with self._flow_lock:
            while self.spread_cost_events and self.spread_cost_events[0][0] < cutoff:
                self.spread_cost_events.popleft()
            return sum(ev[1] for ev in self.spread_cost_events)

    def get_quote_stability(self, raw_sym: str, window_sec: float = 300.0) -> float:
        """
        v26: compute the quote stability score of a single contract.
        score = avg_depth / avg_spread / (1 + spread_CV)
        High = MM persistently posts a tight, stable spread with deep size -> explicit commitment to settle at that strike.
        """
        cutoff = time.monotonic() - window_sec
        h = [(s, d) for ts, s, d in self.quote_history.get(raw_sym, [])
             if ts >= cutoff]
        if len(h) < 10:
            return 0.0
        spreads = np.array([x[0] for x in h], dtype=float)
        depths  = np.array([x[1] for x in h], dtype=float)
        avg_d = float(np.mean(depths))
        avg_s = max(float(np.mean(spreads)), 0.01)
        cv_s  = float(np.std(spreads)) / avg_s
        return float(avg_d / avg_s / (1.0 + cv_s))

    # ── snapshots and utilities ───────────────────────────
    def snapshot(self):
        with self._lock:
            return dict(self.sym_info), dict(self.bbo)

    def size(self):
        with self._lock:
            return len(self.sym_info), len(self.bbo)

    def clear(self):
        with self._lock:
            self.sym_info.clear()
            self.bbo.clear()
            self.iid_map.clear()
            self.quote_history.clear()
        with self._flow_lock:
            self.agg_flow_events.clear()
            self.spread_cost_events.clear()
            self.volume_by_strike.clear()
            self.aggr_volume_by_strike.clear()
