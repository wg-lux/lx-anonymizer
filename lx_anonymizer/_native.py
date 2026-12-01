"""Typed import site and capability gate for the native extension.

``native`` is the compiled ``lx_anonymizer._lx_anonymizer_native`` module,
statically typed by the generated ``_lx_anonymizer_native.pyi``. The
extension is a required part of the package: a missing or broken build fails
with ``ImportError`` here instead of silently falling back to Python.

endoreg-db calls ``require_native_capabilities`` with the names configured in
``LX_ANONYMIZER_REQUIRED_NATIVE_CAPABILITIES``; keep its signature stable.
"""

from collections.abc import Iterable

from lx_anonymizer import _lx_anonymizer_native as native

__all__ = [
    "available_native_capabilities",
    "native",
    "require_native_capabilities",
]


def available_native_capabilities() -> frozenset[str]:
    """Return every capability contract name the loaded extension satisfies."""
    capabilities: set[str] = set()
    for capability in native.native_capabilities():
        name = capability.strip()
        if not name:
            raise RuntimeError("lx-anonymizer native capability names are malformed")
        capabilities.add(name)
    return frozenset(capabilities)


def require_native_capabilities(required: Iterable[str]) -> None:
    """Raise ``RuntimeError`` naming every required capability that is missing."""
    required_capabilities = frozenset(item.strip() for item in required if item.strip())
    missing = required_capabilities - available_native_capabilities()
    if missing:
        raise RuntimeError(
            "lx-anonymizer native backend is missing required capabilities: "
            + ", ".join(sorted(missing))
        )
