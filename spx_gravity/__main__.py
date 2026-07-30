"""Command-line entry point: ``python -m spx_gravity``."""
import argparse
import datetime
import os
import sys

from .logging_utils import setup_logging
from .runners import run_backtest, run_diagnose, run_live

#: Fallbacks used when a flag is omitted. Kept so the module stays runnable with
#: no arguments, matching the behaviour of the original single-file script.
DEFAULT_MODE = "backtest"
DEFAULT_DATE = "20260506"
DEFAULT_CLOSE = 7519.12


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spx_gravity",
        description="SPX 0DTE closing gravity model (Databento).",
        epilog="The Databento key is read from $DATABENTO_API_KEY unless --key is given.",
    )
    parser.add_argument(
        "--mode",
        choices=["live", "backtest", "diagnose"],
        default=None,
        help=f"operating mode (default: {DEFAULT_MODE})",
    )
    parser.add_argument("--key", default=None, help="Databento API key override")
    parser.add_argument(
        "--date",
        default=None,
        help=f"session date YYYYMMDD for backtest/diagnose (default: {DEFAULT_DATE})",
    )
    parser.add_argument(
        "--close",
        type=float,
        default=None,
        help="actual settlement price; enables error reporting in backtest",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    mode = args.mode or DEFAULT_MODE
    key = args.key or os.getenv("DATABENTO_API_KEY", "")
    date = args.date or DEFAULT_DATE
    close = args.close if args.close is not None else DEFAULT_CLOSE

    if not key or key == "YOUR_KEY_HERE":
        print(
            "No Databento API key found.\n"
            "  export DATABENTO_API_KEY='your_key_here'   (macOS/Linux)\n"
            "  $env:DATABENTO_API_KEY='your_key_here'     (PowerShell)\n"
            "or pass --key.",
            file=sys.stderr,
        )
        return 1

    log_date = date if mode != "live" else datetime.date.today().strftime("%Y%m%d")
    setup_logging(mode, log_date)

    if mode == "live":
        run_live(key)
    elif mode == "diagnose":
        run_diagnose(key, date)
    else:
        run_backtest(key, date, close)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
