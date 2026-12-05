import json
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.tread.manifest_lint import main

ROOT = Path(__file__).resolve().parents[3]


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def template(tmp_path):
    path = tmp_path / "upstream.yaml"
    path.write_text(_git(ROOT, "show", "halo/competition:competition/submission.yaml"))
    return path


@pytest.fixture
def submission(tmp_path, template):
    repo = tmp_path / "repo"
    folder = repo / "competition"
    folder.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "work")
    for message in ("Base", "Final"):
        _git(
            repo,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.test",
            "commit",
            "-qm",
            message,
            "--allow-empty",
        )
    base = _git(repo, "rev-parse", "HEAD^")
    _git(repo, "checkout", "-q", "--detach", base)
    manifest = yaml.safe_load(template.read_text())
    manifest.update(
        track="ft-hf",
        title="Title",
        description="Description",
        base_commit=base,
        artifacts=["measurements.json"],
        agents=[{"name": "Fixture", "model": "Fixture model"}],
    )
    manifest["run"].update(command="python reproduce.py", hardware="B200", minutes=3.5)
    manifest["result"].update(
        metric="Accuracy", unit="fraction", baseline=0.3, value=0.5, repeats=3, seed=0, conditions="Three repeats"
    )
    for key in manifest["finetune"].keys() - {"post", "generated_with"}:
        manifest["finetune"][key] = "Recorded fixture value"
    path = folder / "submission.yaml"
    path.write_text(yaml.safe_dump(manifest).replace("extra: {}", 'extra: {model: "Qwen/example"}'))
    (folder / "SUBMISSION.md").write_text("- Branch of the public fork that holds the final code: `work`\n")
    return repo, path


def _run(repo, template, capsys):
    code = main(["--repo", str(repo), "--template", str(template)])
    return code, json.loads(capsys.readouterr().out)


def test_complete_manifest_with_descendant_branch(submission, template, capsys):
    result = _run(submission[0], template, capsys)
    assert result[0] == 0
    assert result[1]["verdict"] == "pass"


def test_blank_required_values_are_incomplete(submission, template, capsys):
    repo, path = submission
    path.write_text(path.read_text().replace("minutes: 3.5", "minutes:").replace("title: Title", 'title: ""'))
    code, result = _run(repo, template, capsys)
    assert code == 1 and result["verdict"] == "incomplete"
    assert {"title", "run.minutes"} <= set(result["incomplete"])


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        ('model: "Qwen/example"', "model: Qwen/example", "extra.model"),
        ("baseline: 0.3", 'baseline: "0.3"', "result.baseline"),
        ("baseline: 0.3", "baseline: []", "result.baseline"),
        ("points: []", 'points: [{label: fixture, baseline: 0.2, value: "0.3"}]', "result.points[0].value"),
        ("builds_on: []", "builds_on: &cycle [*cycle]", "recursive YAML alias"),
        ("builds_on: []", "builds_on: none", "builds_on"),
        ("hardware: B200", "hardware: A100", "run.hardware"),
        ("schema: 1", "schema: 1\nschema: 1", "schema"),
        ("schema: 1", "schema: 1\nunsupported: true", "unsupported"),
        ("schema: 1", "schema: 2", "schema"),
    ],
)
def test_blocks_malformed_or_drifted_contract(submission, template, capsys, old, new, field):
    repo, path = submission
    path.write_text(path.read_text().replace(old, new))
    code, result = _run(repo, template, capsys)
    assert code == 2 and result["verdict"] == "block"
    assert any(field in reason for reason in result["errors"])


def test_rejects_unrelated_base_and_stale_branch(submission, template, capsys):
    repo, path = submission
    base = _git(repo, "rev-parse", "HEAD")
    future = _git(repo, "rev-parse", "work")
    path.write_text(path.read_text().replace(base, future))
    descr = path.with_name("SUBMISSION.md")
    descr.write_text(descr.read_text().replace("`work`", "`stale`"))
    _git(repo, "branch", "stale")
    _git(repo, "checkout", "-q", "work")
    path.write_text(path.read_text().replace(future, "f" * 40))
    code, result = _run(repo, template, capsys)
    assert code == 2
    assert any("base_commit" in reason for reason in result["errors"])
    assert any("stale" in reason and "HEAD" in reason for reason in result["errors"])


def test_lints_real_checkout_with_offline_template(template, capsys):
    code, result = _run(ROOT, template, capsys)
    assert code in (1, 2)
    missing = set(result["incomplete"])
    assert {"run.command", "run.minutes", "result.baseline", "result.value", "finetune.checkpoint"} <= missing
    assert missing.isdisjoint({"finetune.recipe", "finetune.command", "finetune.dataset_code", "finetune.eval_command"})
    assert result["branch"] == "work"
    assert all("HEAD" in reason for reason in result["errors"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
