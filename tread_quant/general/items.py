"""Load frozen items and verify their release and replay exclusions."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA = Path(__file__).with_name("data")
REPLAY = DATA.parent.parent / "replay_sources.json"
SELECTION_SEED = 81283
DEFAULT_SEED = 1729
PANEL_SIZES = {"dev": 24, "locked": 48}
STRATA = ("python", "instruction", "math_knowledge", "tools")
COMPONENTS = ("math", "knowledge")
EVAL_SETTINGS = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 8192}
MAX_TURNS = 10
SCORER_FILES = ("items.py", "environment.py", "graders.py", "tools.py", "summary.py")
VERDICT_KEY = "tread_general_verdict"

# Renamed OASST1 exports that do not retain the OASST1 name. The dynamic source-name guard covers named mirrors.
KNOWN_REPLAY_DERIVATIVES = (
    "OpenAssistant/guanaco",
    "timdettmers/openassistant-guanaco",
    "OpenAssistant/oasst_top1_2023-08-25",
)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def replay_sources() -> list[str]:
    return [source["hub_id"] for source in json.loads(REPLAY.read_bytes())["sources"]]


def reject_replay_source(hub_id: str) -> None:
    """Refuse replay IDs, known aliases, and derivative repo names containing an excluded basename."""
    name = _slug(hub_id.split("/")[-1])
    for source in (*replay_sources(), *KNOWN_REPLAY_DERIVATIVES):
        if _slug(source.split("/")[-1]) in name:
            raise ValueError(f"{hub_id!r} overlaps the replay source or derivative {source!r}")


@dataclass(frozen=True)
class Item:
    item_id: str
    stratum: str
    component: str | None
    prompt: str
    grade: dict[str, Any]


def _manifest() -> dict:
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    if manifest["schema"] != "tread-general-panel/1":
        raise ValueError("unsupported general panel manifest")
    if manifest["replay_check"]["source_manifest_sha256"] != digest(REPLAY.read_bytes()):
        raise ValueError("replay sources changed: re-audit panel decontamination before use")
    if manifest["scoring_sha256"] != {name: digest((DATA.parent / name).read_bytes()) for name in SCORER_FILES}:
        raise ValueError("general panel scorer drift: verify and rebuild the release")
    return manifest


def panel_digest() -> str:
    return digest((DATA / "manifest.json").read_bytes())


def _load_rows(name: str, entry: dict) -> list[dict]:
    raw = (DATA / name).read_bytes()
    if digest(raw) != entry["sha256"]:
        raise ValueError(f"general panel checksum mismatch: {name}")
    rows = [json.loads(line) for line in raw.splitlines()]
    if [row["item_id"] for row in rows] != entry["item_ids"]:
        raise ValueError(f"general panel item order or IDs differ from the manifest: {name}")
    return rows


def load_panel(panel_set: str) -> dict[str, Item]:
    """Load and verify one split and its exact prompt-only view in evaluation order."""
    size = PANEL_SIZES[panel_set]
    files = _manifest()["files"]
    name = f"{panel_set}.jsonl"
    other = "dev.jsonl" if panel_set == "locked" else "locked.jsonl"
    if set(files[name]["item_ids"]) & set(files[other]["item_ids"]):
        raise ValueError("general panel IDs overlap across splits")
    rows = []
    for source_file in files[name]["source_files"]:
        entry = files[source_file]
        if entry["hub_id"] is not None:
            reject_replay_source(entry["hub_id"])
        rows.extend(Item(**row) for row in _load_rows(source_file, entry))
    items = {row.item_id: row for row in rows}
    prompts = [{"item_id": row.item_id, "prompt": row.prompt} for row in rows]
    if len(items) != len(rows) or len({row.prompt for row in rows}) != len(rows):
        raise ValueError(f"duplicate IDs or prompts in {panel_set}")
    if Counter(row.stratum for row in rows) != dict.fromkeys(STRATA, size):
        raise ValueError(f"wrong general panel stratum counts in {panel_set}")
    if Counter((row.stratum, row.component) for row in rows if row.component) != {
        ("math_knowledge", component): size // 2 for component in COMPONENTS
    }:
        raise ValueError(f"wrong general panel component counts in {panel_set}")
    if prompts != _load_rows(name, files[name]):
        raise ValueError(f"{name} does not match the panel's prompt-only view")
    return items
