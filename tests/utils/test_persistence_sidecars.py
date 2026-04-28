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
"""Tests for the JSON / pickle persistence sidecars (no-h5py-friendly)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from gemseo.algos.database import Database
from gemseo.algos.design_space import DesignSpace
from gemseo.utils import hdf5 as hdf5_module

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def design_space() -> DesignSpace:
    ds = DesignSpace(name="example")
    ds.add_variable(
        "x", size=2, lower_bound=-1.0, upper_bound=1.0, value=np.array([0.5, 0.25])
    )
    ds.add_variable("y", size=1, lower_bound=0.0, upper_bound=10.0)
    ds.add_variable("z", size=3, type_="integer", lower_bound=-5, upper_bound=5)
    return ds


def _assert_design_spaces_equivalent(left: DesignSpace, right: DesignSpace) -> None:
    assert left.name == right.name
    assert left.variable_names == right.variable_names
    assert left.dimension == right.dimension
    for name in left.variable_names:
        assert np.array_equal(left.get_lower_bound(name), right.get_lower_bound(name))
        assert np.array_equal(left.get_upper_bound(name), right.get_upper_bound(name))
        assert left.get_type(name) == right.get_type(name)


def test_to_json_round_trip(design_space: DesignSpace, tmp_path: Path) -> None:
    """``to_json``/``from_json`` is a faithful round-trip."""
    file_path = tmp_path / "ds.json"
    design_space.to_json(file_path)
    loaded = DesignSpace.from_json(file_path)
    _assert_design_spaces_equivalent(design_space, loaded)
    assert np.allclose(loaded.get_current_value(["x"]), [0.5, 0.25])


def test_to_json_serializes_no_current_value(tmp_path: Path) -> None:
    """Variables without a current value are serialized without a ``value`` key."""
    ds = DesignSpace()
    ds.add_variable("a", lower_bound=0.0, upper_bound=1.0)
    file_path = tmp_path / "ds.json"
    ds.to_json(file_path)
    payload = json.loads(file_path.read_text())
    assert "value" not in payload["variables"]["a"]


def test_from_file_dispatches_to_json(
    design_space: DesignSpace, tmp_path: Path
) -> None:
    """``DesignSpace.from_file`` recognises the ``.json`` extension."""
    file_path = tmp_path / "ds.json"
    design_space.to_json(file_path)
    loaded = DesignSpace.from_file(file_path)
    _assert_design_spaces_equivalent(design_space, loaded)


def test_to_file_dispatches_to_json(design_space: DesignSpace, tmp_path: Path) -> None:
    """``DesignSpace.to_file`` writes JSON when the suffix is ``.json``."""
    file_path = tmp_path / "ds.json"
    design_space.to_file(file_path)
    payload = json.loads(file_path.read_text())
    assert "variables" in payload
    assert "x" in payload["variables"]


def test_to_json_works_without_h5py(
    design_space: DesignSpace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``to_json``/``from_json`` does not require h5py."""
    monkeypatch.setattr(hdf5_module, "H5PY_IS_MISSING", True)
    monkeypatch.setattr(hdf5_module, "h5py", None)
    file_path = tmp_path / "ds.json"
    design_space.to_json(file_path)
    loaded = DesignSpace.from_json(file_path)
    _assert_design_spaces_equivalent(design_space, loaded)


def test_database_to_pickle_round_trip(
    design_space: DesignSpace, tmp_path: Path
) -> None:
    """``to_pickle``/``from_pickle`` preserves entries, name and input space."""
    db = Database(name="hist", input_space=design_space)
    db.store(np.array([0.1, 0.2, 1.0, 0, 0, 0]), {"f": 0.05, "g": np.array([1.0, 2.0])})
    db.store(np.array([0.3, 0.4, 5.0, 1, 1, 1]), {"f": 0.25, "g": np.array([3.0, 4.0])})

    file_path = tmp_path / "db.pkl"
    db.to_pickle(file_path)
    loaded = Database.from_pickle(file_path)

    assert loaded.name == db.name
    assert len(loaded) == len(db)
    assert loaded.input_space.variable_names == db.input_space.variable_names
    for k_orig, k_new in zip(db.keys(), loaded.keys(), strict=False):
        assert np.array_equal(k_orig.wrapped_array, k_new.wrapped_array)
        outputs_orig = db[k_orig]
        outputs_loaded = loaded[k_new]
        assert outputs_orig["f"] == outputs_loaded["f"]
        assert np.array_equal(outputs_orig["g"], outputs_loaded["g"])


def test_database_to_pickle_works_without_h5py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``to_pickle`` does not require h5py."""
    monkeypatch.setattr(hdf5_module, "H5PY_IS_MISSING", True)
    monkeypatch.setattr(hdf5_module, "h5py", None)

    db = Database()
    db.store(np.array([1.0, 2.0]), {"f": 0.5})

    file_path = tmp_path / "db.pkl"
    db.to_pickle(file_path)
    loaded = Database.from_pickle(file_path)
    assert len(loaded) == 1


def test_database_from_pickle_default_name(tmp_path: Path) -> None:
    """Round-trip preserves the default ``Database`` name."""
    db = Database()
    file_path = tmp_path / "db.pkl"
    db.to_pickle(file_path)
    loaded = Database.from_pickle(file_path)
    assert loaded.name == db.name
