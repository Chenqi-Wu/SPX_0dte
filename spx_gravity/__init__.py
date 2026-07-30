"""SPX 0DTE Closing Gravity Model.

Estimates where SPX is likely to settle on the 0DTE close by treating the close
as a three-force equilibrium rather than a weighted average of static
option-chain anchors:

  1. Where the dealer wants to go  - P_mm_eq, the spot at which net dealer delta
                                     (opening OI + today's aggressive flow)
                                     crosses zero.
  2. Where the dealer can hold     - P_pin (gamma-weighted pin), wall
                                     defensibility, and late-session quote
                                     stability (P_quote_magnet).
  3. How far aggressors can push   - squeeze detection from delta-weighted
                                     aggressive flow, normalised by
                                     vega-weighted book depth.

Run as a module::

    python -m spx_gravity --mode backtest --date 20260506 --close 7519.12

See docs/METHODOLOGY.md for the derivations and CHANGELOG.md for version history.
"""
import asyncio
import sys

# Must be set before any event loop is created by the Databento Live client.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from .config import (  # noqa: E402
    BASE_IMPACT,
    LOCK_MIN,
    OI_MIN,
    PROJECT_ROOT,
    SPOT_RANGE,
    UPDATE_SEC,
)
from .book import OrderBook  # noqa: E402
from .feed import DataFeed  # noqa: E402
from .greeks import bs_greeks, calc_iv, poisson_pin_prob  # noqa: E402
from .gravity import calc_gravity  # noqa: E402
from .report import print_result  # noqa: E402
from .runners import run_backtest, run_diagnose, run_live  # noqa: E402
from .structure import (  # noqa: E402
    classify_market_regime,
    detect_oi_structure,
)
from .surface import (  # noqa: E402
    build_vol_surface,
    extract_rnd_from_svi,
    fit_svi_slice,
    scan_butterfly_zone,
    svi_gamma_pure,
    svi_gk,
)

__version__ = "31.0.0"

__all__ = [
    "OrderBook",
    "DataFeed",
    "bs_greeks",
    "calc_iv",
    "poisson_pin_prob",
    "fit_svi_slice",
    "svi_gk",
    "svi_gamma_pure",
    "scan_butterfly_zone",
    "extract_rnd_from_svi",
    "build_vol_surface",
    "detect_oi_structure",
    "classify_market_regime",
    "calc_gravity",
    "print_result",
    "run_live",
    "run_backtest",
    "run_diagnose",
    "PROJECT_ROOT",
    "SPOT_RANGE",
    "OI_MIN",
    "LOCK_MIN",
    "UPDATE_SEC",
    "BASE_IMPACT",
    "__version__",
]
