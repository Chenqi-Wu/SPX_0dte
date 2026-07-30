"""Lazy third-party imports.

``databento`` is only touched inside function bodies, so importing it lazily lets
the package (and its pure-maths test suite) import cleanly in an environment
where the client is not installed, while still failing with a clear message the
moment a data call is actually made.
"""


class _LazyDatabento:
    """Proxy that imports ``databento`` on first attribute access."""

    _mod = None

    def __getattr__(self, name):
        if _LazyDatabento._mod is None:
            try:
                import databento
            except ImportError as exc:  # pragma: no cover - environment guard
                raise ImportError(
                    "The databento client is required for data access. "
                    "Install it with: pip install databento"
                ) from exc
            _LazyDatabento._mod = databento
        return getattr(_LazyDatabento._mod, name)


db = _LazyDatabento()

__all__ = ["db"]
