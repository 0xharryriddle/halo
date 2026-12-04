"""Source identity of the executable oracle and its trusted inputs."""

import hashlib
from pathlib import Path

ORACLE_SOURCES = (
    "../halo/environments/sandbox/modal_sandbox.py",
    "../halo/environments/sandbox/program_runner.py",
    "../halo/environments/sandbox/runner_messages.py",
    "../halo/environments/sandbox/runner_session.py",
    "accounting.py",
    "contract.py",
    "controls.py",
    "families",
    "halo_env.py",
    "items.py",
    "oracle_provenance.py",
    "oracles.py",
    "runner.py",
    "sandbox.py",
    "selfcheck.py",
    "stages.py",
)


def oracle_digest() -> str:
    """Hash the grader, admission, controls and family sources in a stable order."""
    root = Path(__file__).parent
    paths = sorted(
        path
        for name in ORACLE_SOURCES
        for path in ((root / name).rglob("*.py") if (root / name).is_dir() else [root / name])
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()
