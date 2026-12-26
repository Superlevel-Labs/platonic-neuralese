"""Checks that the names the `platonic` package exports exist.

`platonic.__all__` lists classes re-exported from `platonic.sdk` and submodules that are
imported on first use. Every listed submodule must be a file of the package, and every listed
name must resolve, so that `from platonic import *` works.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import platonic

PACKAGE_DIR = Path(platonic.__file__).resolve().parent


def test_every_lazy_submodule_is_a_file_of_the_package() -> None:
    on_disk = {path.stem for path in PACKAGE_DIR.glob("*.py") if path.stem != "__init__"}
    assert set(platonic._LAZY_SUBMODULES) == on_disk


def test_all_lists_each_lazy_submodule_once() -> None:
    assert len(platonic.__all__) == len(set(platonic.__all__))
    assert set(platonic._LAZY_SUBMODULES) <= set(platonic.__all__)


def test_every_exported_name_resolves() -> None:
    # `platonic.alignment` and `platonic.null_calibration` import NumPy and SciPy.
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    for name in platonic.__all__:
        assert getattr(platonic, name) is not None, name


def test_star_import_works() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    namespace: dict[str, object] = {}
    exec("from platonic import *", namespace)
    assert set(platonic.__all__) <= set(namespace)


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError):
        platonic.no_such_submodule
