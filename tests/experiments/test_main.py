"""Tests for SRToolkit.experiments.__main__ (the ``python -m SRToolkit.experiments`` CLI)."""

import contextlib
import os
import signal
import subprocess
import sys

import pytest
from strategies import ScriptedApproach, command_seeds, held_lock, isolate_cache, make_dataset, make_grid

from SRToolkit.evaluation.results import Results


def test_cli_adapt_force_requires_single_pair():
    """--force without --dataset/--approach is rejected before the grid is loaded."""
    import argparse

    from SRToolkit.experiments.__main__ import _cmd_adapt

    args = argparse.Namespace(grid="ignored.json", dataset=None, approach=None, force=True)
    with pytest.raises(SystemExit, match="force requires"):
        _cmd_adapt(args)


# --------------------------------------------------------------------------- #
# End-to-end: CLI run_job reconstructs the job from grid.json alone
# --------------------------------------------------------------------------- #
def test_cli_run_job_end_to_end(tmp_path):
    import sys

    run = tmp_path / "run"
    grid = make_grid(str(run), datasets=[make_dataset(max_evaluations=200)])
    grid.save()
    grid_json = run / "grid.json"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "SRToolkit.experiments",
            "run_job",
            "--grid",
            str(grid_json),
            "--dataset",
            "ds1",
            "--approach",
            "ProGED",
            "--seed",
            "7",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (run / "ds1" / "ProGED" / "exp_7.json").exists()


def test_cli_adapt_requires_both_dataset_and_approach(tmp_path):
    import sys

    run = tmp_path / "run"
    make_grid(str(run)).save()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "SRToolkit.experiments",
            "adapt",
            "--grid",
            str(run / "grid.json"),
            "--dataset",
            "ds1",
        ],  # --approach omitted
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "must be given together" in (result.stderr + result.stdout)


def test_cli_progress(tmp_path):
    import sys

    run = tmp_path / "run"
    grid = make_grid(str(run), num_experiments=2)
    grid.save()
    # Fabricate one completed result so the table shows 1/2.
    res = run / "ds1" / "ProGED" / "exp_7.json"
    res.parent.mkdir(parents=True)
    res.write_text("{}")

    result = subprocess.run(
        [sys.executable, "-m", "SRToolkit.experiments", "progress", "--grid", str(run / "grid.json")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert (lines[0].split(), lines[2].split()) == (["Dataset", "ProGED"], ["ds1", "1/2"])
    assert lines[3:] == []  # nothing running, interrupted or crashed: no summary


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["sigint", "sigterm"])
def test_cli_run_job_interrupted_exits_130(tmp_path, monkeypatch, capsys, sig):
    from SRToolkit.experiments.__main__ import main

    isolate_cache(monkeypatch, tmp_path / "cache")
    run = tmp_path / "run"
    grid = make_grid(str(run), approaches=[ScriptedApproach(kill_seed=7, sig=int(sig))], num_experiments=1)
    grid.save()
    argv = ["srtk", "run_job", "--grid", str(run / "grid.json"), "--dataset", "ds1", "--approach", "scripted"]
    monkeypatch.setattr(sys, "argv", argv + ["--seed", "7"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    checkpoint = run / "ds1" / "scripted" / "exp_7.sqlite"
    assert exit_info.value.code == 130
    assert str(checkpoint) in capsys.readouterr().out
    assert checkpoint.exists()


def _cli(monkeypatch, *argv):
    """Run the CLI with ``argv`` in-process and return its exit code."""
    from SRToolkit.experiments.__main__ import main

    monkeypatch.setattr(sys, "argv", ["srtk", *argv])
    try:
        main()
    except SystemExit as exit_info:
        return exit_info.code or 0
    return 0


def _cli_run_job(monkeypatch, run, *extra):
    """Run ``run_job`` for seed 7 of the grid at ``run`` in-process and return its exit code."""
    grid = ["--grid", str(run / "grid.json"), "--dataset", "ds1", "--approach", "scripted", "--seed", "7"]
    return _cli(monkeypatch, "run_job", *grid, *extra)


def _cli_grid(tmp_path, monkeypatch, result):
    """A checkpointed one-job grid; ``result`` (if not None) is written as the job's result."""
    isolate_cache(monkeypatch, tmp_path / "cache")
    run = tmp_path / "run"
    make_grid(str(run), approaches=[ScriptedApproach()], num_experiments=1).save()
    (run / "ds1" / "scripted").mkdir(parents=True)
    if result is not None:
        (run / "ds1" / "scripted" / "exp_7.json").write_text(result)
    return run


# Reason: clause (run_job: a job running elsewhere prints one line and exits 1; a done job, even
# with its lock held, prints "Already done" and exits 0; both on stdout, leaving the result as is).
@pytest.mark.parametrize(
    "result, locked, code, message",
    [(None, True, 1, "another process"), ("{}", False, 0, "Already done"), ("{}", True, 0, "Already done")],
    ids=["running", "done", "done-locked"],
)
def test_cli_run_job_running_or_done(tmp_path, monkeypatch, capsys, result, locked, code, message):
    run = _cli_grid(tmp_path, monkeypatch, result)
    job_dir = run / "ds1" / "scripted"
    with held_lock(job_dir / "exp_7.lock") if locked else contextlib.nullcontext():
        assert _cli_run_job(monkeypatch, run) == code
    out, err = capsys.readouterr()
    assert (len(out.splitlines()), message in out, err) == (1, True, "")
    assert sorted(set(os.listdir(job_dir)) - {"exp_7.lock"}) == (["exp_7.json"] if result else [])
    assert result is None or (job_dir / "exp_7.json").read_text() == result


# Reason: clause (run_job --rerun runs a done job again).
def test_cli_run_job_rerun(tmp_path, monkeypatch, capsys):
    run = _cli_grid(tmp_path, monkeypatch, "{}")  # a placeholder result: the job counts as done
    assert _cli_run_job(monkeypatch, run, "--rerun") == 0
    assert "Already done" not in capsys.readouterr().out
    assert len(Results.load(str(run / "ds1" / "scripted" / "exp_7.json"))) == 1


# Reason: clause (commands skips done jobs; --all lists them with --rerun; --python sets the executable).
@pytest.mark.parametrize("flags, seeds", [([], []), (["--all"], ["7 --rerun"])], ids=["default", "all"])
def test_cli_commands_all_reruns_done_jobs(tmp_path, monkeypatch, flags, seeds):
    run = _cli_grid(tmp_path, monkeypatch, "{}")
    commands = tmp_path / "commands.sh"
    argv = ["commands", "--grid", str(run / "grid.json"), "--out", str(commands), "--python", "py3", *flags]
    assert _cli(monkeypatch, *argv) == 0
    assert command_seeds(commands) == seeds
    assert all(line.startswith("py3 -m ") for line in commands.read_text().splitlines()[1:])
