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
"""Tests for HDF5 cache with variable-shape output arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gemseo.algos.design_space import DesignSpace
from gemseo.algos.doe.custom_doe.settings.custom_doe_settings import CustomDOE_Settings
from gemseo.caches.factory import CacheFactory
from gemseo.core.discipline import Discipline

if TYPE_CHECKING:
    from gemseo.typing import StrKeyMapping


class VariableShapeOutputDiscipline(Discipline):
    """A discipline whose output shape depends on the input value."""

    default_grammar_type = Discipline.GrammarType.SIMPLE

    def __init__(self) -> None:
        super().__init__()
        self.io.input_grammar.update_from_names(["x"])
        self.io.output_grammar.update_from_names(["y"])
        self.io.input_grammar.defaults["x"] = np.array([0.5])

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping | None:
        x_val = input_data["x"][0]
        if x_val < 0.5:
            self.io.data["y"] = np.ones([1, 2]) * x_val
        else:
            self.io.data["y"] = np.ones([1, 3]) * x_val


ENTRIES = [
    ({"x": np.array([0.1])}, {"y": np.arange(3, dtype=float) * 0.1}),
    ({"x": np.array([0.7])}, {"y": np.arange(5, dtype=float) * 0.7}),
    ({"x": np.array([0.3])}, {"y": np.arange(3, dtype=float) * 0.3}),
    ({"x": np.array([0.9])}, {"y": np.arange(5, dtype=float) * 0.9}),
]


def _create_cache_with_variable_shape_entries(hdf_file_path="variable_shape.h5"):
    """Create and populate an HDF5 cache with variable-shape outputs."""
    cache = CacheFactory().create(
        "HDF5Cache", hdf_file_path=hdf_file_path, hdf_node_path="test"
    )
    for inp, out in ENTRIES:
        cache.cache_outputs(inp, out)
    return cache


def test_hdf5_cache_roundtrip_variable_shape(tmp_wd) -> None:
    """HDF5 cache stores and retrieves variable-shape arrays per entry."""
    cache = _create_cache_with_variable_shape_entries()
    assert len(cache) == 4

    for cache_entry, (expected_inp, expected_out) in zip(
        cache.get_all_entries(), ENTRIES, strict=True
    ):
        np.testing.assert_array_almost_equal(cache_entry.inputs["x"], expected_inp["x"])
        np.testing.assert_array_almost_equal(
            cache_entry.outputs["y"], expected_out["y"]
        )
        assert cache_entry.outputs["y"].shape == expected_out["y"].shape


def test_discipline_execution_with_hdf5_cache_variable_shape(tmp_wd) -> None:
    """Discipline with HDF5 cache handles variable-shape outputs per entry."""
    disc = VariableShapeOutputDiscipline()
    disc.set_cache(disc.CacheType.HDF5, hdf_file_path="disc_cache.h5")

    for inp, _ in ENTRIES:
        disc.execute(inp)

    assert len(disc.cache) == 4

    for entry in disc.cache.get_all_entries():
        x_val = entry.inputs["x"][0]
        expected_size = [1, 2] if x_val < 0.5 else [1, 3]
        assert entry.outputs["y"].shape == tuple(expected_size)
        np.testing.assert_array_almost_equal(
            entry.outputs["y"], np.ones(expected_size, dtype=float) * x_val
        )


def test_to_dataset_with_variable_shape(tmp_wd) -> None:
    """to_dataset() fails with variable-shape outputs due to vstack."""
    cache = _create_cache_with_variable_shape_entries()
    cache.to_dataset()


def test_doe_scenario_with_variable_shape_hdf5_cache(tmp_wd) -> None:
    """DOE scenario with HDF5-cached discipline whose output changes shape."""
    from gemseo import create_scenario

    disc = VariableShapeOutputDiscipline()
    disc.set_cache(disc.CacheType.HDF5, hdf_file_path="doe_cache.h5")

    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)

    scenario = create_scenario(
        [disc],
        "y",
        design_space,
        formulation_name="DisciplinaryOpt",
    )

    samples = np.array([[0.1], [0.7], [0.3], [0.9]])
    scenario.execute(CustomDOE_Settings(samples=samples))

    assert len(disc.cache) == 4

    # Per-entry readback should work
    for entry in disc.cache.get_all_entries():
        x_val = entry.inputs["x"][0]
        expected_size = [1, 2] if x_val < 0.5 else [1, 3]
        assert entry.outputs["y"].shape == tuple(expected_size)

    # to_dataset() is where the bug manifests
    disc.cache.to_dataset()
