"""The trusted item store: which items exist, and the identity each is rebuilt from.

Public dataset rows carry only ``item_id`` and the prompt. Everything else an episode needs is rebuilt by the
deterministic generator from the identity kept here, then checked against the digest recorded when the item was
generated, so a changed generator can never grade an item against a world the agent did not see.

World seeds are derived from ``(family, split, salt, index)`` by a hash, so the worlds of two splits are disjoint by
construction rather than by a seed-range convention. The fresh split takes a salt chosen after training freezes.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path
from threading import Lock
from typing import Any

from tread_quant.families import FAMILIES, get_family
from tread_quant.items import CONTRACT_VERSION, DEV, FINAL, FRESH, SPLITS, TRAIN, Item, _digest_id

SEED_BYTES = 7  # 56-bit world seeds: far from any collision at the item counts used, and exact in JSON readers


def world_seed(family: str, split: str, index: int, salt: str = "") -> int:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if split == FRESH and not salt:
        raise ValueError("the fresh split needs a salt chosen after training froze")
    text = "|".join((CONTRACT_VERSION, family, split, salt, str(index)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:SEED_BYTES], "big")


def allowed(family_name: str, split: str) -> bool:
    """A protected family is built for the final and fresh splits only."""
    return split in (FINAL, FRESH) or not get_family(family_name).protected


def build_item(family_name: str, split: str, index: int, variant: str, salt: str = "") -> Item:
    if not allowed(family_name, split):
        raise ValueError(f"{family_name} is held out: it is built for the final and fresh splits only, not {split}")
    family = get_family(family_name)
    return family.build(world_seed(family_name, split, index, salt), variant, split)


class StoreError(ValueError):
    pass


def require_split_identity(record: dict[str, Any], split: str) -> dict[str, Any]:
    """Check the manifest's split, world coordinates and both derived IDs without building the world."""
    if not isinstance(record, dict) or record.get("split") != split:
        raise StoreError(f"expected a {split} manifest record")
    family, variant, seed = record.get("family"), record.get("variant"), record.get("seed")
    if (
        not isinstance(family, str)
        or family not in FAMILIES
        or variant not in FAMILIES[family].variants
        or type(seed) is not int
        or seed < 0
    ):
        raise StoreError(f"invalid family, variant or seed for {split} manifest record {record.get('item_id')!r}")
    item_id = _digest_id("tq", family, split, seed, variant)
    if record.get("item_id") != item_id or record.get("pair_id") != _digest_id("tqp", family, split, seed):
        raise StoreError(f"item or pair ID disagrees with {split} manifest identity for {record.get('item_id')!r}")
    return record


class Manifest:
    """``item_id`` -> manifest record, with the items rebuilt on demand and kept in a small LRU cache."""

    def __init__(self, records: Iterable[dict[str, Any]], cache_size: int = 256):
        self._records: dict[str, dict[str, Any]] = {}
        for record in records:
            item_id = record["item_id"]
            if item_id in self._records:
                raise StoreError(f"duplicate item_id {item_id} in the manifest")
            if record.get("contract") != CONTRACT_VERSION:
                raise StoreError(f"{item_id} was generated under {record.get('contract')!r}, not {CONTRACT_VERSION}")
            self._records[item_id] = record
        self._cache: OrderedDict[str, Item] = OrderedDict()
        self._cache_size = cache_size
        self._lock = Lock()

    @classmethod
    def load(cls, *paths: str | Path, cache_size: int = 256) -> Manifest:
        return cls((record for path in paths for record in read_jsonl(path)), cache_size=cache_size)

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._records

    def records(self) -> Iterator[dict[str, Any]]:
        """Iterate over trusted records without rebuilding their items."""
        return iter(self._records.values())

    def record(self, item_id: str) -> dict[str, Any]:
        try:
            return self._records[item_id]
        except KeyError:
            raise StoreError(f"item {item_id!r} is not in the manifest") from None

    def item(self, item_id: str) -> Item:
        with self._lock:
            cached = self._cache.get(item_id)
            if cached is not None:
                self._cache.move_to_end(item_id)
                return cached
        record = self.record(item_id)
        family = get_family(record["family"])
        item = family.build(int(record["seed"]), record["variant"], record["split"])
        if item.item_id != item_id:
            raise StoreError(f"{item_id} rebuilt under a different identity ({item.item_id})")
        if item.public_digest() != record["public_sha256"]:
            raise StoreError(f"{item_id}: the generator no longer reproduces the public content it was graded on")
        with self._lock:
            self._cache[item_id] = item
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return item


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise StoreError(f"{path}:{number}: {exc}") from None


def read_episodes(
    paths: Iterable[str | Path], *, expected_meta: dict[str, str] | None = None
) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Read Halo trajectory JSONL; supplying expected metadata also enforces one header followed by episode rows."""
    for path in paths:
        meta: dict[str, Any] = {}
        rows = read_jsonl(path)
        if expected_meta is not None:
            meta = next(rows, {})
            if not isinstance(meta, dict) or meta.get("type") != "meta":
                raise StoreError(f"{path}: expected a trajectory meta header")
            for field, expected in expected_meta.items():
                if meta.get(field) != expected:
                    raise StoreError(f"{path}: {field} is {meta.get(field)!r}, not {expected}")
        for record in rows:
            if not isinstance(record, dict):
                raise StoreError(f"{path}: expected episode object")
            if record.get("type") == "episode":
                yield str(path), meta, record
            elif expected_meta is not None:
                raise StoreError(f"{path}: expected episode row, got type {record.get('type')!r}")
            elif record.get("type") == "meta":
                meta = record


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], *, exclusive: bool = False) -> int:
    count = 0
    with open(path, "x" if exclusive else "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count


__all__ = [
    "DEV",
    "FINAL",
    "FRESH",
    "TRAIN",
    "Manifest",
    "StoreError",
    "allowed",
    "build_item",
    "read_jsonl",
    "require_split_identity",
    "world_seed",
    "write_jsonl",
]
