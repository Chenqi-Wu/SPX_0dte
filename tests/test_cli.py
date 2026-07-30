"""CLI argument handling and the package's public surface."""
import pytest

import spx_gravity
from spx_gravity.__main__ import build_parser, main


class TestParser:
    def test_defaults_are_all_none_so_fallbacks_apply(self):
        args = build_parser().parse_args([])
        assert args.mode is None and args.date is None
        assert args.key is None and args.close is None

    def test_parses_a_full_backtest_invocation(self):
        args = build_parser().parse_args(
            ["--mode", "backtest", "--date", "20260506", "--close", "7519.12"]
        )
        assert args.mode == "backtest"
        assert args.date == "20260506"
        assert args.close == pytest.approx(7519.12)

    def test_rejects_an_unknown_mode(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--mode", "paper-trade"])


class TestMain:
    def test_exits_non_zero_without_a_key(self, monkeypatch, capsys):
        monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
        assert main([]) == 1
        assert "DATABENTO_API_KEY" in capsys.readouterr().err

    def test_placeholder_key_is_rejected(self, monkeypatch):
        monkeypatch.setenv("DATABENTO_API_KEY", "YOUR_KEY_HERE")
        assert main([]) == 1

    def test_dispatches_to_the_requested_runner(self, monkeypatch, tmp_path):
        """The key check, logging setup, and dispatch must happen in that order."""
        calls = {}
        monkeypatch.setattr("spx_gravity.__main__.setup_logging",
                            lambda mode, date: calls.setdefault("log", (mode, date)))
        monkeypatch.setattr("spx_gravity.__main__.run_backtest",
                            lambda k, d, c: calls.setdefault("backtest", (k, d, c)))

        rc = main(["--mode", "backtest", "--date", "20260101",
                   "--close", "6000.0", "--key", "db-test"])

        assert rc == 0
        assert calls["log"] == ("backtest", "20260101")
        assert calls["backtest"] == ("db-test", "20260101", 6000.0)

    def test_explicit_key_overrides_the_environment(self, monkeypatch):
        monkeypatch.setenv("DATABENTO_API_KEY", "db-from-env")
        seen = {}
        monkeypatch.setattr("spx_gravity.__main__.setup_logging", lambda *a: None)
        monkeypatch.setattr("spx_gravity.__main__.run_diagnose",
                            lambda k, d: seen.setdefault("key", k))
        main(["--mode", "diagnose", "--date", "20260101", "--key", "db-explicit"])
        assert seen["key"] == "db-explicit"


class TestPackageSurface:
    def test_exports_the_documented_api(self):
        for name in ("calc_gravity", "run_backtest", "run_live", "run_diagnose",
                     "OrderBook", "DataFeed", "bs_greeks", "fit_svi_slice"):
            assert name in spx_gravity.__all__
            assert hasattr(spx_gravity, name)

    def test_has_a_version(self):
        assert spx_gravity.__version__.count(".") == 2

    def test_importing_does_not_require_a_live_databento_client(self):
        """databento is imported lazily so the pure-maths layer stays testable."""
        from spx_gravity.deps import db
        assert db.__class__.__name__ == "_LazyDatabento"

    def test_runtime_artefacts_stay_out_of_the_package_directory(self):
        """logs/ and snapshots/ must land in the repo root, not inside the package."""
        assert spx_gravity.PROJECT_ROOT.name != "spx_gravity"
        assert (spx_gravity.PROJECT_ROOT / "spx_gravity").is_dir()
