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
# Contributors:
#    INITIAL AUTHORS - API and implementation and/or documentation
#        :author: Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Multiprocessing manager."""

from __future__ import annotations

import queue
import threading
from typing import TYPE_CHECKING
from typing import Any

from gemseo.utils.platform import IS_PYODIDE

if TYPE_CHECKING:
    from multiprocessing.managers import SyncManager

__manager: Any = None


class _FakeValue:
    """Minimal in-process replacement for ``multiprocessing.Value``.

    Exposes the ``.value`` attribute and ``.get_lock()`` method actually used
    by the codebase. No cross-process sharing is provided since Pyodide runs
    in a single OS process.
    """

    def __init__(self, initial: Any = 0) -> None:
        self.value = initial
        self._lock = threading.RLock()

    def get_lock(self) -> threading.RLock:
        return self._lock


class _FakeManager:
    """In-process stand-in for ``multiprocessing.Manager``.

    Exposes the methods (``dict``, ``list``, ``Queue``, ``Lock``, ``RLock``,
    ``Value``) used by gemseo on platforms without working multiprocessing
    primitives (notably Pyodide / WebAssembly).
    """

    def dict(self, *args: Any, **kwargs: Any) -> dict:  # noqa: A003
        return dict(*args, **kwargs)

    def list(self, items: Any = ()) -> list:  # noqa: A003
        return list(items)

    def Queue(self) -> queue.Queue:  # noqa: N802
        return queue.Queue()

    def Lock(self) -> threading.Lock:  # noqa: N802
        return threading.Lock()

    def RLock(self) -> threading.RLock:  # noqa: N802
        return threading.RLock()

    def Value(self, typecode: str, initial: Any = 0) -> _FakeValue:  # noqa: N802, ARG002
        return _FakeValue(initial)


def get_multi_processing_manager() -> SyncManager:
    """Create a unique global multi-processing manager.

    Returns an in-process fake manager when running under Pyodide /
    WebAssembly, where ``multiprocessing.Manager`` would fail to spawn
    its server process.

    Returns:
        The manager.
    """
    global __manager
    if __manager is None:
        if IS_PYODIDE:
            __manager = _FakeManager()
        else:
            from multiprocessing import Manager as _Manager

            __manager = _Manager()

    return __manager


def make_value(typecode: str, initial: Any = 0) -> Any:
    """Return a ``multiprocessing.Value`` (or in-process fallback on Pyodide).

    Args:
        typecode: The ``ctypes`` type code (e.g. ``"i"`` for int, ``"d"``
            for double).
        initial: The initial value.

    Returns:
        An object with a writable ``.value`` attribute and a ``.get_lock()``
        method.
    """
    if IS_PYODIDE:
        return _FakeValue(initial)
    from multiprocessing import Value

    return Value(typecode, initial)


def make_lock() -> Any:
    """Return a ``multiprocessing.Lock`` (or ``threading.Lock`` on Pyodide)."""
    if IS_PYODIDE:
        return threading.Lock()
    from multiprocessing import Lock

    return Lock()


def make_rlock() -> Any:
    """Return a ``multiprocessing.RLock`` (or ``threading.RLock`` on Pyodide)."""
    if IS_PYODIDE:
        return threading.RLock()
    from multiprocessing import RLock

    return RLock()
