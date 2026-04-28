# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License version 3 as published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
"""Tests for the optional-h5py support in gemseo.utils.hdf5."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from numpy import array

from gemseo.algos.design_space import DesignSpace
from gemseo.algos.optimization_problem import OptimizationProblem
from gemseo.utils import hdf5 as hdf5_module
from gemseo.utils.hdf5 import H5PY_IS_MISSING
from gemseo.utils.hdf5 import H5PY_MISSING_MSG
from gemseo.utils.hdf5 import _require_h5py
from gemseo.utils.hdf5 import is_hdf5_file

if not H5PY_IS_MISSING:
    import h5py

if TYPE_CHECKING:
    from pathlib import Path

needs_h5py = pytest.mark.skipif(
    H5PY_IS_MISSING, reason="h5py is required for this test"
)


def _simulate_missing_h5py(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate an environment where h5py cannot be imported."""
    monkeypatch.setattr(hdf5_module, "H5PY_IS_MISSING", True)
    monkeypatch.setattr(hdf5_module, "h5py", None)


@needs_h5py
def test_require_h5py_passes_when_installed() -> None:
    """When h5py is installed, ``_require_h5py`` does not raise."""
    _require_h5py()


def test_require_h5py_raises_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When h5py is missing, ``_require_h5py`` raises ImportError."""
    _simulate_missing_h5py(monkeypatch)
    with pytest.raises(ImportError, match="h5py is required"):
        _require_h5py()


def test_h5py_missing_msg_mentions_extras() -> None:
    """The shared message tells the user how to install h5py."""
    assert "pip install gemseo[hdf5]" in H5PY_MISSING_MSG


@needs_h5py
def test_is_hdf5_file_real(tmp_path: Path) -> None:
    """``is_hdf5_file`` returns True for a valid HDF5 file."""
    file_path = tmp_path / "real.h5"
    with h5py.File(file_path, "w") as h5:
        h5.create_dataset("x", data=array([1.0, 2.0]))
    assert is_hdf5_file(file_path) is True


def test_is_hdf5_file_text(tmp_path: Path) -> None:
    """``is_hdf5_file`` returns False for a non-HDF5 file."""
    file_path = tmp_path / "not_hdf5.txt"
    file_path.write_text("hello world")
    assert is_hdf5_file(file_path) is False


def test_is_hdf5_file_missing(tmp_path: Path) -> None:
    """``is_hdf5_file`` returns False for a path that does not exist."""
    assert is_hdf5_file(tmp_path / "does_not_exist.h5") is False


@needs_h5py
def test_is_hdf5_file_magic_byte_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The magic-byte fallback detects HDF5 files even without h5py."""
    real = tmp_path / "real.h5"
    with h5py.File(real, "w") as h5:
        h5.create_dataset("x", data=array([1.0, 2.0]))

    fake = tmp_path / "fake.h5"
    fake.write_text("not actually hdf5")

    _simulate_missing_h5py(monkeypatch)
    assert is_hdf5_file(real) is True
    assert is_hdf5_file(fake) is False
    assert is_hdf5_file(tmp_path / "missing.h5") is False


def test_design_space_to_hdf_without_h5py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``DesignSpace.to_hdf`` raises a clear error when h5py is missing."""
    design_space = DesignSpace()
    design_space.add_variable("x")

    _simulate_missing_h5py(monkeypatch)
    with pytest.raises(ImportError, match="h5py is required"):
        design_space.to_hdf(tmp_path / "ds.h5")


@needs_h5py
def test_design_space_from_hdf_without_h5py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``DesignSpace.from_hdf`` raises a clear error when h5py is missing."""
    real = tmp_path / "real.h5"
    DesignSpace().to_hdf(real)

    _simulate_missing_h5py(monkeypatch)
    with pytest.raises(ImportError, match="h5py is required"):
        DesignSpace.from_hdf(real)


def test_design_space_from_file_csv_without_h5py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``DesignSpace.from_file`` still loads CSV files when h5py is missing."""
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)
    csv_path = tmp_path / "ds.csv"
    design_space.to_csv(csv_path)

    _simulate_missing_h5py(monkeypatch)
    loaded = DesignSpace.from_file(csv_path)
    assert "x" in loaded.variable_names


def test_optimization_problem_to_hdf_without_h5py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``OptimizationProblem.to_hdf`` raises a clear error when h5py is missing."""
    design_space = DesignSpace()
    design_space.add_variable("x")
    problem = OptimizationProblem(design_space)

    _simulate_missing_h5py(monkeypatch)
    with pytest.raises(ImportError, match="h5py is required"):
        problem.to_hdf(tmp_path / "p.h5")


def test_optimization_problem_from_hdf_without_h5py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``OptimizationProblem.from_hdf`` raises a clear error when h5py is missing."""
    _simulate_missing_h5py(monkeypatch)
    with pytest.raises(ImportError, match="h5py is required"):
        OptimizationProblem.from_hdf(tmp_path / "p.h5")
