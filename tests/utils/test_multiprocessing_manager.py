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
"""Tests for the Pyodide-aware multiprocessing helpers."""

from __future__ import annotations

import logging
import threading

import pytest

from gemseo.utils.multiprocessing import manager as manager_module
from gemseo.utils.multiprocessing.manager import _FakeManager
from gemseo.utils.multiprocessing.manager import _FakeValue
from gemseo.utils.multiprocessing.manager import get_multi_processing_manager
from gemseo.utils.multiprocessing.manager import make_lock
from gemseo.utils.multiprocessing.manager import make_rlock
from gemseo.utils.multiprocessing.manager import make_value


@pytest.fixture
def pyodide(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the helpers to take the Pyodide branch.

    Resets the cached singleton manager so the next ``get_multi_processing_manager``
    call returns the fake manager rather than a previously cached real one.
    """
    monkeypatch.setattr(manager_module, "IS_PYODIDE", True)
    monkeypatch.setattr(manager_module, "__manager", None, raising=False)


def test_fake_value_exposes_value_and_lock() -> None:
    """``_FakeValue`` mirrors the relevant ``multiprocessing.Value`` API."""
    v = _FakeValue(7)
    assert v.value == 7
    v.value = 42
    assert v.value == 42
    with v.get_lock():
        v.value += 1
    assert v.value == 43


def test_fake_manager_returns_in_process_primitives() -> None:
    """``_FakeManager.dict``/``list``/``Queue`` etc. return stdlib equivalents."""
    fake = _FakeManager()
    d = fake.dict()
    d["k"] = 1
    assert d == {"k": 1}
    assert fake.list((1, 2, 3)) == [1, 2, 3]
    q = fake.Queue()
    q.put("x")
    assert q.get() == "x"
    assert isinstance(fake.Lock(), type(threading.Lock()))
    rlock = fake.RLock()
    with rlock, rlock:  # RLock is reentrant
        pass
    fv = fake.Value("i", 5)
    assert isinstance(fv, _FakeValue)
    assert fv.value == 5


def test_get_multi_processing_manager_pyodide(pyodide: None) -> None:
    """Under Pyodide, the singleton is a ``_FakeManager``."""
    mgr = get_multi_processing_manager()
    assert isinstance(mgr, _FakeManager)


def test_make_value_pyodide(pyodide: None) -> None:
    """``make_value`` returns a ``_FakeValue`` under Pyodide."""
    v = make_value("i", 11)
    assert isinstance(v, _FakeValue)
    assert v.value == 11


def test_make_lock_and_rlock_pyodide(pyodide: None) -> None:
    """``make_lock`` and ``make_rlock`` return threading equivalents under Pyodide."""
    lock = make_lock()
    rlock = make_rlock()
    assert isinstance(lock, type(threading.Lock()))
    with lock, rlock, rlock:
        pass


def test_make_value_desktop_returns_real_value() -> None:
    """On a non-Pyodide platform, ``make_value`` returns a real shared Value."""
    from multiprocessing.sharedctypes import Synchronized

    v = make_value("i", 0)
    assert isinstance(v, Synchronized)


def test_base_full_cache_instantiates_under_pyodide(pyodide: None) -> None:
    """``MemoryFullCache`` (subclass of ``BaseFullCache``) builds with the shim."""
    from gemseo.caches.memory_full_cache import MemoryFullCache

    cache = MemoryFullCache()
    assert cache._max_index.value == 0
    assert cache._last_accessed_index.value == 0


def test_callable_parallel_execution_pyodide_falls_back_to_threading(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """On Pyodide, multiprocessing requests are silently routed to threading."""
    from gemseo.core.parallel_execution import callable_parallel_execution as cpe_mod

    monkeypatch.setattr(cpe_mod, "IS_PYODIDE", True)
    monkeypatch.setattr(cpe_mod, "_PYODIDE_FALLBACK_WARNED", False)

    def worker(x: int) -> int:
        return x * 2

    cpe = cpe_mod.CallableParallelExecution(
        [worker], n_processes=2, use_threading=False
    )
    with caplog.at_level(logging.WARNING, logger=cpe_mod.__name__):
        outputs = cpe.execute([1, 2, 3])

    assert sorted(o for o in outputs if o is not None) == [2, 4, 6]
    assert cpe.use_threading is True
    assert any("falling back" in rec.message for rec in caplog.records)


def test_callable_parallel_execution_pyodide_warns_only_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The Pyodide fallback warning is emitted at most once per process."""
    from gemseo.core.parallel_execution import callable_parallel_execution as cpe_mod

    monkeypatch.setattr(cpe_mod, "IS_PYODIDE", True)
    monkeypatch.setattr(cpe_mod, "_PYODIDE_FALLBACK_WARNED", False)

    def worker(x: int) -> int:
        return x

    with caplog.at_level(logging.WARNING, logger=cpe_mod.__name__):
        cpe_mod.CallableParallelExecution([worker], n_processes=2).execute([1])
        cpe_mod.CallableParallelExecution([worker], n_processes=2).execute([2])

    fallback_records = [rec for rec in caplog.records if "falling back" in rec.message]
    assert len(fallback_records) == 1
