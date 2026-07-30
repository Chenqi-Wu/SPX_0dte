"""Tunable model parameters and shared paths.

Every constant that changes model behaviour lives here so that a reader can
see the whole configuration surface in one screen.
"""
from pathlib import Path

#: Repository root - runtime artefacts (logs/, snapshots/) are written here,
#: not inside the package directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Sentinel returned by get_bbo_snapshot when the request is past the API data cutoff.
_DATA_UNAVAILABLE = "DATA_UNAVAILABLE"

# ── Configuration ─────────────────────────────────────────
DATASET       = "OPRA.PILLAR"

SPOT_RANGE    = 0.03

OI_MIN        = 100

LOCK_MIN      = 5

UPDATE_SEC    = 60

R             = 0.045

SKEW_BASELINE = 0.05

BASE_IMPACT   = 0.0008

# ── v14: squeeze breakout parameters ──────────────────────
# SQUEEZE_THRESHOLD   : trigger threshold for squeeze_multiplier
#   Meaning: when each unit of quoted depth is hit by N dollars of aggressive flow,
#   Suggested: observe live with 5.0 first, then set to the 3-sigma right tail of the calm-period baseline
# SQUEEZE_FLOW_WINDOW : rolling statistics window (seconds), aligned with UPDATE_SEC
# TRADE_MIN_PREMIUM   : TradeMsg OTM filter threshold ($); below this a print is treated as noise
#   Kept on the same order of magnitude as the mkt < 0.10 filter inside calc_iv
# DATAFEED_QUEUE_SIZE : receive queue capacity, prevents OOM from the pre-close TradeMsg flood
SQUEEZE_THRESHOLD   = 5.0

SQUEEZE_FLOW_WINDOW = 60

TRADE_MIN_PREMIUM   = 0.05

DATAFEED_QUEUE_SIZE = 100_000

# ── v23 squeeze bug fixes (from the 5/20 post-mortem) ─────────────────────
# SQUEEZE_MIN_MAG       : minimum |squeeze_multiplier| required to trigger a breakout
#                         filters the 5/20 12:34/12:36 false signals (sq_mult~=5.5, flow_z~=-2.3 wrongly fired SQUEEZE_UP)
# SQUEEZE_COOLDOWN_MIN  : cooldown period in minutes after a trigger
#                         filters the 5/20 11:17/11:18 aftershock re-triggers of the 11:15 main signal
# SQUEEZE_DISABLE_T_MIN : minutes-to-close below which squeeze detection is disabled
#                         fixes the 5/20 15:50 sq_mult=746 blow-up (vega->0 collapses the denominator)
# SQUEEZE_HIST_CAP      : cap on squeeze_multiplier values entering the rolling history
#                         prevents extreme values from polluting future z-score computation
SQUEEZE_MIN_MAG       = 10.0

SQUEEZE_COOLDOWN_MIN  = 5.0

SQUEEZE_DISABLE_T_MIN = 15.0

SQUEEZE_HIST_CAP      = 100.0
