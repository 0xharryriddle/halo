"""Lint the Halo competition manifest and its local release branch without fetching."""

import argparse
import json
import math
import re
import subprocess
from pathlib import Path

import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

HARDWARE = {"H100", "H200", "B200", "B300", "RTX 6000 PRO"}
MODELS = "gpt-oss|gemma|mistral|inkling|meta|nemotron|hf"
BRANCH_LINE = r"^[ \t]*-[ \t]*Branch of the public fork that holds the final code:[ \t]*([^\r\n]*)"
COMMON_REQUIRED = (
    "track",
    "title",
    "description",
    "base_commit",
    "run.command",
    "run.gpus",
    "run.hardware",
    "run.minutes",
    "result.metric",
    "result.unit",
    "result.baseline",
    "result.value",
    "result.repeats",
    "result.seed",
    "result.conditions",
    "artifacts",
    "agents",
    "extra.model",
)


def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _check_shape(value, template, required, errors, path="") -> None:
    if path == "extra":
        if not isinstance(value, dict):
            errors.append("extra: expected a mapping of quoted strings")
    elif isinstance(template, dict):
        if not isinstance(value, dict):
            errors.append(f"{path or 'manifest'}: expected a mapping")
            return
        for key in value.keys() - template.keys():
            errors.append(f"{path + '.' if path else ''}{key}: unexpected key")
        for key in template:
            name = f"{path}.{key}" if path else key
            if key not in value:
                errors.append(f"{name}: missing template key")
            else:
                _check_shape(value[key], template[key], required, errors, name)
    elif path == "result.points" and isinstance(value, list):
        for i, point in enumerate(value):
            _check_shape(point, {"label": "", "baseline": None, "value": None}, required, errors, f"{path}[{i}]")
    elif path in required and _blank(value) and not isinstance(template, list):
        return
    elif template is None:
        if value is not None and (
            type(value) not in (int, float) or (type(value) is float and not math.isfinite(value))
        ):
            errors.append(f"{path}: expected an unquoted finite number")
    elif type(value) is not type(template):
        errors.append(f"{path}: expected {type(template).__name__} (numbers are unquoted)")


def _check_mapping_keys(node, errors, path="", active=frozenset()) -> None:
    if node in active:
        errors.append(f"{path}: recursive YAML alias")
        return
    if isinstance(node, SequenceNode):
        for i, entry in enumerate(node.value):
            _check_mapping_keys(entry, errors, f"{path}[{i}]", active | {node})
        return
    if not isinstance(node, MappingNode):
        return
    seen = set()
    for key, value in node.value:
        if not isinstance(key, ScalarNode) or key.tag != "tag:yaml.org,2002:str":
            errors.append(f"{path or 'manifest'}: mapping keys must be strings")
            continue
        name = f"{path}.{key.value}" if path else key.value
        if key.value in seen:
            errors.append(f"{name}: duplicate key")
            continue
        seen.add(key.value)
        if path == "extra":
            if not isinstance(value, ScalarNode) or value.tag != key.tag or value.style not in {"'", '"'}:
                errors.append(f"{name}: expected a quoted string")
        else:
            _check_mapping_keys(value, errors, name, active | {node})


def _field(data, path):
    for key in path.split("."):
        data = data.get(key) if isinstance(data, dict) else None
    return data


def _is_ancestor(repo, ancestor, descendant):
    return (
        subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", ancestor, descendant],
            capture_output=True,
        ).returncode
        == 0
    )


def lint(repo: Path, template_path: Path) -> dict:
    folder = repo / "competition"
    errors, incomplete = [], []
    branch = None
    try:
        source = (folder / "submission.yaml").read_text(encoding="utf-8")
        _check_mapping_keys(yaml.compose(source, Loader=yaml.SafeLoader), errors)
        manifest = yaml.safe_load(source)
        template = yaml.safe_load(template_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(template, dict) or "schema" not in template:
            raise ValueError("manifest and upstream template must be YAML mappings with a schema")
        track = manifest.get("track")
        required = set(COMMON_REQUIRED)
        if isinstance(track, str) and track.startswith("ft-"):
            required.update(f"finetune.{key}" for key in template["finetune"] if key not in ("post", "generated_with"))
        if isinstance(track, str) and track.startswith("opt-"):
            required.add("optimization.category")
        if manifest.get("partner_tracks"):
            required.update(f"partner.{key}" for key in template["partner"])
        if manifest.get("final_review") is True:
            required.add("writeup")
            if isinstance(track, str) and track.startswith("ft-"):
                required.add("finetune.post")
        _check_shape(manifest, template, required, errors)
        incomplete.extend(name for name in required if _blank(_field(manifest, name)) or _field(manifest, name) == [])
        if manifest.get("schema") != template["schema"]:
            errors.append("schema: must equal the upstream template version")
        if isinstance(track, str) and track.strip() and not re.fullmatch(rf"(?:ft|opt)-(?:{MODELS})", track):
            errors.append("track: unknown competition track")
        hardware = _field(manifest, "run.hardware")
        if isinstance(hardware, str) and hardware.strip() and hardware not in HARDWARE:
            errors.append("run.hardware: expected " + ", ".join(sorted(HARDWARE)))
        base = manifest.get("base_commit")
        if not _blank(base):
            if not isinstance(base, str) or not re.fullmatch(r"[0-9a-f]{40}", base):
                errors.append("base_commit: expected 40 lowercase hexadecimal characters")
            elif not _is_ancestor(repo, base, "HEAD"):
                errors.append("base_commit: must name a local commit that is an ancestor of HEAD")
        description = re.sub(r"<!--.*?-->", "", (folder / "SUBMISSION.md").read_text(encoding="utf-8"), flags=re.S)
        branches = re.findall(BRANCH_LINE, description, flags=re.M)
        if len(branches) > 1:
            errors.append("SUBMISSION.md: expected one public-fork branch declaration")
        else:
            branch = branches[0].strip() if branches else ""
            if branch.startswith("`") and branch.endswith("`"):
                branch = branch[1:-1]
            if "`" in branch:
                errors.append("SUBMISSION.md: invalid branch quoting")
            if not branch:
                incomplete.append("SUBMISSION.md public-fork branch")
            else:
                ref = f"refs/heads/{branch}"
                if subprocess.run(["git", "check-ref-format", ref], capture_output=True).returncode:
                    errors.append("SUBMISSION.md: invalid branch name")
                elif not _is_ancestor(repo, "HEAD", ref):
                    errors.append(f"SUBMISSION.md: local branch {branch!r} must point to HEAD or a descendant")
    except yaml.YAMLError:
        errors.append("submission or upstream template is not valid YAML")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(str(exc))
    return {
        "verdict": "block" if errors else "incomplete" if incomplete else "pass",
        "branch": branch or None,
        "errors": sorted(errors),
        "incomplete": sorted(incomplete),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True, help="Local upstream competition/submission.yaml")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Checkout whose HEAD and local refs are checked")
    args = parser.parse_args(argv)
    report = lint(args.repo, args.template)
    print(json.dumps(report, indent=2))  # noqa: T201 - CLI receipt
    return {"pass": 0, "incomplete": 1, "block": 2}[report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
