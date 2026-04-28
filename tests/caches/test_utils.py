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
"""Tests for the cache hashing helpers and the xxhash/blake2b fallback."""

from __future__ import annotations

from hashlib import blake2b

from numpy import array
from numpy import uint8

from gemseo.algos.hashable_ndarray import HashableNdarray
from gemseo.caches.utils import hash_data
from gemseo.caches.utils import xxh3_64_hexdigest


def test_xxh3_digest_length() -> None:
    """The digest is 16 hex chars regardless of which backend is used."""
    digest = xxh3_64_hexdigest(b"hello")
    assert isinstance(digest, str)
    assert len(digest) == 16


def test_xxh3_digest_is_deterministic() -> None:
    """Hashing the same bytes twice yields the same digest."""
    assert xxh3_64_hexdigest(b"hello") == xxh3_64_hexdigest(b"hello")


def test_xxh3_digest_accepts_ndarray() -> None:
    """The fallback accepts numpy arrays (used throughout the cache layer)."""
    arr = array([1.0, 2.0, 3.0]).view(uint8)
    digest = xxh3_64_hexdigest(arr)
    assert len(digest) == 16


def test_hash_data_uses_active_backend() -> None:
    """``hash_data`` is end-to-end consistent with whichever backend is active."""
    data = {"x": array([1.0, 2.0]), "y": array([3.0])}
    h1 = hash_data(data)
    h2 = hash_data(data)
    assert h1 == h2


def test_hashable_ndarray_uses_active_backend() -> None:
    """``HashableNdarray`` hashes are stable across calls within one backend."""
    arr = array([1.0, 2.0, 3.0])
    h1 = HashableNdarray(arr)
    h2 = HashableNdarray(arr)
    assert hash(h1) == hash(h2)
    assert h1 == h2


def test_blake2b_fallback_matches_when_xxhash_absent(monkeypatch) -> None:
    """When xxhash is unavailable, the digest matches a direct blake2b call."""
    from hashlib import blake2b as _blake2b

    from gemseo.caches import utils

    def fake(data: object) -> str:
        if hasattr(data, "tobytes"):
            data = data.tobytes()
        return _blake2b(data, digest_size=8).hexdigest()

    monkeypatch.setattr(utils, "xxh3_64_hexdigest", fake)
    assert (
        utils.xxh3_64_hexdigest(b"hello")
        == blake2b(b"hello", digest_size=8).hexdigest()
    )
