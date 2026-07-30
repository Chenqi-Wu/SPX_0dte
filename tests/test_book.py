"""The shared in-memory OrderBook: quote handling, flow windows, and concurrency."""
import threading
import time

import pytest

from spx_gravity.book import OrderBook


@pytest.fixture
def book():
    b = OrderBook()
    b.update_symbol(1, "SPXW  260506C07000000", 7000.0, "C")
    b.update_symbol(2, "SPXW  260506P07000000", 7000.0, "P")
    return b


class TestSymbolsAndQuotes:
    def test_symbol_registration_populates_the_id_map(self, book):
        assert book.iid_map[1] == "SPXW  260506C07000000"
        assert book.sym_info["SPXW  260506C07000000"]["strike"] == 7000.0
        assert book.sym_info["SPXW  260506C07000000"]["otype"] == "C"

    def test_quote_update_computes_the_midpoint(self, book):
        book.update_quote(1, 10.0, 12.0, 50, 60)
        q = book.bbo["SPXW  260506C07000000"]
        assert q["mid"] == pytest.approx(11.0)
        assert q["bid"] == 10.0 and q["ask"] == 12.0
        assert q["bid_sz"] == 50 and q["ask_sz"] == 60

    def test_quote_for_an_unknown_id_is_ignored(self, book):
        book.update_quote(999, 1.0, 2.0, 1, 1)
        assert 999 not in book.iid_map
        assert len(book.bbo) == 0

    def test_size_and_clear(self, book):
        book.update_quote(1, 10.0, 12.0, 5, 5)
        assert book.size()[0] >= 1
        book.clear()
        assert book.size() == (0, 0)

    def test_snapshot_returns_symbols_and_quotes(self, book):
        book.update_quote(1, 10.0, 12.0, 5, 5)
        sym_info, bbo = book.snapshot()
        assert "SPXW  260506C07000000" in sym_info
        assert bbo["SPXW  260506C07000000"]["mid"] == pytest.approx(11.0)

    def test_snapshot_is_a_shallow_copy_of_the_containers(self, book):
        """The compute thread iterates the snapshot while the feed thread keeps
        writing, so the top-level dicts must not be the live ones."""
        book.update_quote(1, 10.0, 12.0, 5, 5)
        _, bbo = book.snapshot()
        book.update_symbol(9, "NEW_SYMBOL", 7100.0, "C")
        book.update_quote(9, 1.0, 2.0, 5, 5)
        assert "NEW_SYMBOL" not in bbo


class TestAggressiveFlow:
    def test_flow_accumulates_within_the_window(self, book):
        for _ in range(4):
            book.add_agg_flow(25.0)
        assert book.get_recent_agg_flow(window_sec=60) == pytest.approx(100.0)

    def test_opposing_flow_nets_out(self, book):
        book.add_agg_flow(100.0)
        book.add_agg_flow(-40.0)
        assert book.get_recent_agg_flow(window_sec=60) == pytest.approx(60.0)

    def test_events_outside_the_window_are_trimmed(self, book):
        book.add_agg_flow(500.0)
        time.sleep(0.05)
        assert book.get_recent_agg_flow(window_sec=0.01) == pytest.approx(0.0)

    def test_empty_book_reports_zero_flow(self, book):
        assert book.get_recent_agg_flow(window_sec=60) == pytest.approx(0.0)

    def test_spread_cost_accumulates_and_expires(self, book):
        book.add_spread_cost(10.0)
        book.add_spread_cost(5.0)
        assert book.get_recent_spread_cost(window_sec=60) == pytest.approx(15.0)
        time.sleep(0.05)
        assert book.get_recent_spread_cost(window_sec=0.01) == pytest.approx(0.0)


class TestQuoteStability:
    def test_unknown_symbol_scores_zero(self, book):
        assert book.get_quote_stability("NOT_A_SYMBOL") == pytest.approx(0.0)

    def test_tight_deep_quotes_outscore_wide_thin_ones(self, book):
        """The magnet score rewards persistent narrow spreads with real size."""
        book.update_symbol(3, "TIGHT", 7000.0, "C")
        book.update_symbol(4, "WIDE", 7000.0, "C")
        for _ in range(12):
            book.update_quote(3, 10.00, 10.10, 500, 500)   # tight and deep
            book.update_quote(4, 10.00, 12.00, 5, 5)       # wide and thin
        assert book.get_quote_stability("TIGHT") > book.get_quote_stability("WIDE")


class TestConcurrency:
    def test_concurrent_writers_lose_no_flow(self, book):
        """The flow deque has its own lock so high-frequency trade writes never
        block BBO reads - and must not drop events under contention."""
        n_threads, per_thread = 8, 500

        def writer():
            for _ in range(per_thread):
                book.add_agg_flow(1.0)

        threads = [threading.Thread(target=writer) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        total = book.get_recent_agg_flow(window_sec=300)
        assert total == pytest.approx(float(n_threads * per_thread))

    def test_quote_writes_and_snapshots_interleave_safely(self, book):
        stop = threading.Event()
        errors = []

        def writer():
            i = 0
            while not stop.is_set():
                book.update_quote(1, 10.0 + i % 3, 12.0 + i % 3, 10, 10)
                i += 1

        def reader():
            try:
                for _ in range(2000):
                    book.snapshot()
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        w = threading.Thread(target=writer, daemon=True)
        r = threading.Thread(target=reader)
        w.start(); r.start(); r.join(); stop.set(); w.join(timeout=2)
        assert not errors
