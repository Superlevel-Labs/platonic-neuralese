"""Platonic Neuralese Python package, version 2.0.

`import platonic` imports no third-party package: it loads modules of this package and of the
standard library only, so the SDK classes, `platonic.stats_and_provenance` and the `*_cert` /
`receipt_codec` modules can be used without NumPy, SciPy or PyTorch installed.
`platonic.alignment` (NumPy and SciPy) and `platonic.null_calibration` (NumPy) are imported on
first access; those packages are listed in the `experiments` dependency group of
`pyproject.toml`. `from platonic import *` imports both of these modules, so it needs NumPy and
SciPy.

`import platonic` sets `sys.dont_write_bytecode = True` for the whole process. From then on Python
writes no `.pyc` file for any module it imports. The checks of this repository refuse such files.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

from platonic.sdk import (
    DualShiftFirewallGate,
    HubSpokeRegistration,
    HybridMultiSlotBus,
    OnlineConformalTracker,
    PcrV2KeyringStreamVerifier,
    PcrV2Signer,
    PcrV2StreamVerifier,
    PlatonicHubSwitchboard,
)

sys.dont_write_bytecode = True

__version__ = "2.0.0"

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "alignment",
        "dual_shift_cert",
        "fast_cert",
        "firewall_cert",
        "frontier_hub_cert",
        "mahalanobis_cert",
        "null_calibration",
        "online_hybrid_cert",
        "rational_cert",
        "receipt_codec",
        "sdk",
        "stats_and_provenance",
    }
)

__all__ = [
    "DualShiftFirewallGate",
    "HubSpokeRegistration",
    "HybridMultiSlotBus",
    "OnlineConformalTracker",
    "PcrV2KeyringStreamVerifier",
    "PcrV2Signer",
    "PcrV2StreamVerifier",
    "PlatonicHubSwitchboard",
    "__version__",
    "alignment",
    "dual_shift_cert",
    "fast_cert",
    "firewall_cert",
    "frontier_hub_cert",
    "mahalanobis_cert",
    "null_calibration",
    "online_hybrid_cert",
    "rational_cert",
    "receipt_codec",
    "sdk",
    "stats_and_provenance",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
