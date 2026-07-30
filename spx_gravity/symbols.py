"""OPRA raw-symbol parsing."""
import datetime

def _parse_raw_symbol(sym, today):
    s = sym.replace(" ", "")
    try:
        for i, ch in enumerate(s):
            if ch in ("C", "P") and i >= 4:
                yymmdd = s[i-6:i]
                strike = int(s[i+1:]) / 1000.0
                exp    = datetime.date(2000 + int(yymmdd[:2]),
                                       int(yymmdd[2:4]),
                                       int(yymmdd[4:6]))
                return strike, ch, exp
    except Exception:
        pass
    return None
