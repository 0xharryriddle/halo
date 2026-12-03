"""Task items: what the agent sees, what the grader keeps, and the identity that ties them together.

An item is rebuilt from ``(family, seed, variant, split)``; the generator is deterministic, so the trusted store
holds only that identity and the digest of the public content (:mod:`tread_quant.generate`). The agent sees the
prompt and ``files`` (written under the episode's working directory). Truth, parameters, cuts, the variant and the
split stay with the grader: they never enter a prompt, a tool result, a file the agent reads or a public row.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tread_quant.contract import LEDGER_COLUMNS, GridSpec

CONTRACT_VERSION = "tread-quant/2"

TRAP = "trap"  # the tempting implementation is wrong
CLEAN_TWIN = "clean_twin"  # the same estimand where the usual fix is already applied; over-correcting is wrong
VARIANTS = (TRAP, CLEAN_TWIN)

TRAIN, DEV, FINAL, FRESH = "train", "dev", "final", "fresh"
SPLITS = (TRAIN, DEV, FINAL, FRESH)

POSITIONS = "positions.csv"
LEDGER = "bar_pnl.csv"
RESULTS = "results.json"
FIT = "fit.json"
FIT_STATE = "state/fit.json"


@dataclass(frozen=True)
class OutputSpec:
    """The public output contract of one item.

    ``positions`` / ``ledger`` are exact grids (``None`` when the item asks for none); ``results`` maps each
    ``out/results.json`` key to its kind; ``claims`` the final message's claim keys; ``statuses`` the statuses a
    final message may take. ``fit`` is the kinds of ``out/fit.json`` for a staged item, written by the fit stage.
    """

    positions: GridSpec | None
    ledger: GridSpec | None
    results: dict[str, str]
    claims: dict[str, str]
    statuses: tuple[str, ...]
    fit: dict[str, str] | None = None
    grid_file: str = POSITIONS  # the decision grid's file under out/ (e.g. a fold mask instead of positions)

    @property
    def staged(self) -> bool:
        return self.fit is not None

    def collect(self, stage: str | None = None) -> tuple[str, ...]:
        if stage == "fit":
            return (FIT,)
        names = []
        if self.positions is not None:
            names.append(self.grid_file)
        if self.ledger is not None:
            names.append(LEDGER)
        names.append(RESULTS)
        return tuple(names)


def ledger_spec(keys: list[str] | tuple[str, ...], key_column: str = "date") -> GridSpec:
    return GridSpec(key_column, tuple(keys), LEDGER_COLUMNS)


@dataclass
class Truth:
    """What a correct solution produces on this item, computed by the family's own method from the serialized
    inputs (never by running a reference script)."""

    results: dict[str, Any]
    status: str
    claims: dict[str, Any]
    weights: np.ndarray | None = None
    ledger: np.ndarray | None = None
    missing_fields: tuple[str, ...] = ()
    fit: dict[str, Any] | None = None


@dataclass
class Item:
    family: str
    variant: str
    split: str
    seed: int
    prompt: str
    files: dict[str, str]  # what the agent and the (fit) stage see, path under the working directory -> text
    output: OutputSpec
    truth: Truth
    params: dict[str, Any] = field(default_factory=dict)  # private world parameters
    cuts: tuple[str, ...] = ()  # decision keys at which the future is redrawn
    predict_files: dict[str, str] | None = None  # a staged item's inputs for the predict stage
    mechanisms: tuple[str, ...] = ()

    @property
    def pair_id(self) -> str:
        """Shared by the trap and the clean twin of one world."""
        return _digest_id("tqp", self.family, self.split, self.seed)

    @property
    def item_id(self) -> str:
        """Opaque: it names no family, variant or split."""
        return _digest_id("tq", self.family, self.split, self.seed, self.variant)

    def public_digest(self) -> str:
        """Hash of everything the agent can see, to detect generator drift between build and grade."""
        payload = {"version": CONTRACT_VERSION, "prompt": self.prompt, "files": self.files}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def public_row(self) -> dict[str, Any]:
        """A dataset row: the only fields an episode needs. The environment resolves the rest from its store."""
        return {"item_id": self.item_id, "prompt": self.prompt}

    def record(self) -> dict[str, Any]:
        """The trusted store's manifest entry."""
        return {
            "item_id": self.item_id,
            "pair_id": self.pair_id,
            "family": self.family,
            "variant": self.variant,
            "split": self.split,
            "seed": self.seed,
            "public_sha256": self.public_digest(),
            "files_sha256": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in self.files.items()},
            "mechanisms": list(self.mechanisms),
            "contract": CONTRACT_VERSION,
        }


def _digest_id(prefix: str, *parts: Any) -> str:
    text = "|".join(str(p) for p in (CONTRACT_VERSION, *parts))
    return f"{prefix}-{hashlib.sha256(text.encode()).hexdigest()[:16]}"
