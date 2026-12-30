"""Tests for SRToolkit.experiments.__main__ (the ``python -m SRToolkit.experiments`` CLI)."""

import contextlib
import os
import shlex
import signal
import subprocess
import sys

import pytest
from strategies import (
    EventLog,
    OnceApproach,
    ScriptedApproach,
    SignalAfter,
    SteppedApproach,
    command_seeds,
    held_lock,
    isolate_cache,
    make_dataset,
    make_grid,
)

from SRToolkit.dataset import data_cache
from SRToolkit.evaluation.results import Results
from SRToolkit.experiments import AdaptedState, ExperimentGrid


def _cli(monkeypatch, *argv):
    """Run the CLI with ``argv`` in-process and return its exit code."""
    from SRToolkit.experiments.__main__ import main

    monkeypatch.setattr(sys, "argv", ["srtk", *argv])
    try:
        main()
    except SystemExit as exit_info:
        return exit_info.code or 0
    return 0


def _cli_run_job(monkeypatch, run, *extra, approach="scripted", seed=7):
    """Run ``run_job`` for ``seed`` of the grid at ``run`` in-process and return its exit code."""
    grid = ["--grid", str(run / "grid.json"), "--dataset", "ds1", "--approach", approach, "--seed", str(seed)]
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


def _once_grid(tmp_path, monkeypatch, approach, datasets=("ds1",), **kwargs):
    """A saved one-seed grid of ``approach`` whose pairs have state files ``<dataset>.state``."""
    isolate_cache(monkeypatch, tmp_path / "cache")
    run = tmp_path / "run"
    states = [AdaptedState(str(tmp_path / f"{name}.state"), dataset=name) for name in datasets]
    grid = make_grid(
        str(run),
        datasets=[make_dataset(name) for name in datasets],
        approaches=[approach],
        num_experiments=1,
        adapted_states=states,
        **kwargs,
    )
    grid.save()
    return run


def _command_lines(path):
    """The command lines (comments left out) of the file ``path``, split as a shell would; [] if missing."""
    text = path.read_text() if path.exists() else ""
    return [shlex.split(line) for line in text.splitlines() if not line.startswith("#")]


class _InterruptedAdapt(OnceApproach):
    """A "once" approach stopped by Ctrl-C while adapting, before its search starts."""

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        raise KeyboardInterrupt


class TestEntryPoint:
    @pytest.mark.slow
    def test_python_m_runs_job(self, tmp_path):
        """``python -m`` run_job runs one job and saves its result. (clause)"""
        run = tmp_path / "run"
        make_grid(str(run), datasets=[make_dataset(budget=200)]).save()
        argv = ["run_job", "--grid", str(run / "grid.json"), "--dataset", "ds1", "--approach", "ProGED"]
        result = subprocess.run(
            [sys.executable, "-m", "SRToolkit.experiments", *argv, "--seed", "7"], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
        assert len(Results.load(str(run / "ds1" / "ProGED" / "exp_7.json"))) == 1

    @pytest.mark.parametrize(
        "argv, names",
        [
            ([], "required"),
            (["frobnicate"], "frobnicate"),
            (["run_job", "--grid", "G", "--dataset", "ds1", "--approach", "ProGED"], "--seed"),
            (["run_job", "--grid", "G", "--dataset", "ds1", "--approach", "ProGED", "--seed", "seven"], "seven"),
            (
                ["run_job", "--grid", "G", "--dataset", "ds1", "--approach", "ProGED", "--seed", "7", "--noise", "abc"],
                "abc",
            ),
            (["run_job", "--dataset", "ds1", "--approach", "ProGED", "--seed", "7"], "--grid"),
            (["run_job", "--grid", "G", "--approach", "ProGED", "--seed", "7"], "--dataset"),
            (["run_job", "--grid", "G", "--dataset", "ds1", "--seed", "7"], "--approach"),
            (["adapt"], "--grid"),
            (["commands", "--out", "C"], "--grid"),
            (["commands", "--grid", "G"], "--out"),
            (["progress"], "--grid"),
            (["progress", "--grid", "G", "--state", "finished"], "--state"),
            (["progress", "--grid", "G", "--by", "seed"], "--by"),
        ],
        ids=[
            "no-subcommand",
            "unknown-subcommand",
            "missing-seed",
            "seed-not-int",
            "noise-not-number",
            "run_job-missing-grid",
            "run_job-missing-dataset",
            "run_job-missing-approach",
            "adapt-missing-grid",
            "commands-missing-grid",
            "commands-missing-out",
            "progress-missing-grid",
            "progress-unknown-state",
            "progress-unknown-by",
        ],
    )
    def test_invalid_command_line_exits_2(self, tmp_path, monkeypatch, capsys, argv, names):
        """argparse rejects a bad command line with status 2. (implied)"""
        monkeypatch.chdir(tmp_path)  # "G" does not exist: the grid is never read
        code = _cli(monkeypatch, *argv)
        err = capsys.readouterr().err
        assert (code, names in err) == (2, True), err


class TestRunJob:
    # The resumed run drops the interrupting callback, so the evaluator warns that callbacks differ.
    @pytest.mark.filterwarnings("ignore:.*callbacks differ:UserWarning")
    def test_run_job_resumes_interrupted_job(self, tmp_path, monkeypatch, capsys):
        """Running an interrupted job again resumes and finishes it. (clause)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        run = tmp_path / "run"
        dataset = make_dataset(budget=6)
        stepped = dict(datasets=[dataset], approaches=[SteppedApproach()], num_experiments=1)
        make_grid(str(run), callbacks=[SignalAfter(4)], **stepped).save()
        assert _cli_run_job(monkeypatch, run, approach="stepped") == 130
        make_grid(str(run), callbacks=[EventLog()], **stepped).save()  # the same job, no interrupt
        EventLog.events.clear()
        assert _cli_run_job(monkeypatch, run, approach="stepped") == 0
        job_dir = run / "ds1" / "stepped"
        assert "Already done" not in capsys.readouterr().out
        assert (len(Results.load(str(job_dir / "exp_7.json"))), (job_dir / "exp_7.sqlite").exists()) == (1, False)
        assert 0 < len(EventLog.events) < 6  # resumed: fewer evaluations than a fresh run (budget 6)

    # Reason: clause (run_job: a job running elsewhere prints one line and exits 1; a done job, even
    # with its lock held, prints "Already done" and exits 0; both on stdout, leaving the result as is).
    @pytest.mark.parametrize(
        "result, locked, code, message",
        [(None, True, 1, "another process"), ("{}", False, 0, "Already done"), ("{}", True, 0, "Already done")],
        ids=["running", "done", "done-locked"],
    )
    def test_run_job_running_or_done(self, tmp_path, monkeypatch, capsys, result, locked, code, message):
        """Running elsewhere exits 1; done prints "Already done", 0. (clause)"""
        run = _cli_grid(tmp_path, monkeypatch, result)
        job_dir = run / "ds1" / "scripted"
        with held_lock(job_dir / "exp_7.lock") if locked else contextlib.nullcontext():
            assert _cli_run_job(monkeypatch, run) == code
        out, err = capsys.readouterr()
        assert (len(out.splitlines()), message in out, err) == (1, True, "")
        assert sorted(set(os.listdir(job_dir)) - {"exp_7.lock"}) == (["exp_7.json"] if result else [])
        assert result is None or (job_dir / "exp_7.json").read_text() == result

    def test_run_job_rerun(self, tmp_path, monkeypatch, capsys):
        """--rerun runs a done job afresh. (clause)"""
        run = _cli_grid(tmp_path, monkeypatch, "{}")  # a placeholder result: the job counts as done
        assert _cli_run_job(monkeypatch, run, "--rerun") == 0
        assert "Already done" not in capsys.readouterr().out
        assert len(Results.load(str(run / "ds1" / "scripted" / "exp_7.json"))) == 1

    @pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["sigint", "sigterm"])
    def test_run_job_interrupted_exits_130(self, tmp_path, monkeypatch, capsys, sig):
        """Ctrl-C or SIGTERM prints the checkpoint path, exits 130. (clause)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        run = tmp_path / "run"
        make_grid(str(run), approaches=[ScriptedApproach(kill_seed=7, sig=int(sig))], num_experiments=1).save()
        checkpoint = run / "ds1" / "scripted" / "exp_7.sqlite"
        assert _cli_run_job(monkeypatch, run) == 130
        assert str(checkpoint) in capsys.readouterr().out
        assert checkpoint.exists()

    def test_run_job_crash_propagates_and_keeps_checkpoint(self, tmp_path, monkeypatch):
        """A crashing search propagates and keeps its checkpoint. (clause)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        run = tmp_path / "run"
        make_grid(str(run), approaches=[ScriptedApproach(raise_seed=7)], num_experiments=1).save()
        with pytest.raises(RuntimeError, match="boom"):
            _cli_run_job(monkeypatch, run)
        job_dir = run / "ds1" / "scripted"
        assert ((job_dir / "exp_7.sqlite").exists(), (job_dir / "exp_7.json").exists()) == (True, False)

    @pytest.mark.parametrize(
        "argv, grid_text, error, match",
        [
            (["run_job", "--dataset", "nope", "--approach", "scripted", "--seed", "7"], None, KeyError, "nope"),
            (["run_job", "--dataset", "ds1", "--approach", "nope", "--seed", "7"], None, KeyError, "nope"),
            (["run_job", "--dataset", "ds1", "--approach", "scripted", "--seed", "99"], None, ValueError, "seed"),
            (["progress"], "{}", ValueError, "recipe"),
            (["adapt", "--dataset", "nope", "--approach", "scripted"], None, KeyError, "nope"),
            (
                ["run_job", "--dataset", "ds1", "--approach", "scripted", "--seed", "7", "--noise", "0.5"],
                None,
                ValueError,
                "noise",
            ),
        ],
        ids=[
            "unknown-dataset",
            "unknown-approach",
            "seed-outside-grid",
            "invalid-grid-json",
            "adapt-unknown-pair",
            "noise-outside-grid",
        ],
    )
    def test_other_errors_propagate(self, tmp_path, monkeypatch, argv, grid_text, error, match):
        """Unknown names, seeds or an invalid grid raise, writing nothing. (clause)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        run = tmp_path / "run"
        make_grid(str(run), approaches=[ScriptedApproach()], num_experiments=1).save()
        grid_json = run / "grid.json"
        grid_json.write_text(grid_text or grid_json.read_text())  # None: keep the valid grid
        with pytest.raises(error, match=match):
            _cli(monkeypatch, argv[0], "--grid", str(run / "grid.json"), *argv[1:])
        assert os.listdir(run) == ["grid.json"]

    @pytest.mark.slow
    def test_uncaught_error_exits_1_with_traceback(self, tmp_path):
        """An uncaught error ends in a traceback and status 1. (clause)"""
        run = tmp_path / "run"
        make_grid(str(run)).save()
        argv = ["run_job", "--grid", str(run / "grid.json"), "--dataset", "nope", "--approach", "ProGED"]
        result = subprocess.run(
            [sys.executable, "-m", "SRToolkit.experiments", *argv, "--seed", "7"], capture_output=True, text=True
        )
        assert (result.returncode, "Traceback" in result.stderr, "KeyError" in result.stderr) == (1, True, True)

    def test_run_job_interrupted_before_search_exits_130(self, tmp_path, monkeypatch, capsys):
        """Ctrl-C before the search: exits 130, no checkpoint named. (detail)"""
        # Decided: exit 130 and print that nothing was saved, without a checkpoint path.
        isolate_cache(monkeypatch, tmp_path / "cache")
        run = tmp_path / "run"
        make_grid(str(run), approaches=[_InterruptedAdapt(name="early")], num_experiments=1).save()
        assert _cli_run_job(monkeypatch, run, approach="early") == 130
        out = capsys.readouterr().out
        assert "Interrupted before the search started; nothing was saved." in out
        assert (".sqlite" in out, (run / "ds1" / "early" / "exp_7.sqlite").exists()) == (False, False)


class TestAdapt:
    def test_adapt_all_missing_pairs(self, tmp_path, monkeypatch):
        """Without a pair, adapt fills every missing state only. (clause)"""
        run = _once_grid(tmp_path, monkeypatch, OnceApproach(name="OnceAp"), datasets=("ds1", "ds2"))
        (tmp_path / "ds1.state").write_text("old")
        assert _cli(monkeypatch, "adapt", "--grid", str(run / "grid.json")) == 0
        assert ((tmp_path / "ds1.state").read_text(), (tmp_path / "ds2.state").read_text()) == ("old", "{}")

    @pytest.mark.parametrize("force, expected", [([], "old"), (["--force"], "{}")], ids=["plain", "force"])
    def test_adapt_one_pair(self, tmp_path, monkeypatch, force, expected):
        """A pair adapts alone; only --force overwrites its state. (clause)"""
        run = _once_grid(tmp_path, monkeypatch, OnceApproach(name="OnceAp"), datasets=("ds1", "ds2"))
        (tmp_path / "ds1.state").write_text("old")
        pair = ["--dataset", "ds1", "--approach", "OnceAp"]
        assert _cli(monkeypatch, "adapt", "--grid", str(run / "grid.json"), *pair, *force) == 0
        assert ((tmp_path / "ds1.state").read_text(), (tmp_path / "ds2.state").exists()) == (expected, False)

    def test_adapt_one_seed(self, tmp_path, monkeypatch):
        """--seed adapts only the state of that seed. (clause)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        states = [AdaptedState(str(tmp_path / f"s_{seed}.state"), seed=seed) for seed in (7, 8)]
        make_grid(str(tmp_path / "run"), approaches=[OnceApproach(name="OnceAp")], adapted_states=states).save()
        argv = ["--grid", str(tmp_path / "run" / "grid.json"), "--dataset", "ds1", "--approach", "OnceAp"]
        assert _cli(monkeypatch, "adapt", *argv, "--seed", "8") == 0
        assert [path.name for path in tmp_path.glob("*.state")] == ["s_8.state"]

    def test_adapt_skips_pair_not_adapting_once(self, tmp_path, monkeypatch):
        """A pair whose approach does not adapt once is skipped. (clause)"""
        run = _once_grid(tmp_path, monkeypatch, ScriptedApproach())
        pair = ["--dataset", "ds1", "--approach", "scripted"]
        assert _cli(monkeypatch, "adapt", "--grid", str(run / "grid.json"), *pair) == 0
        assert not (tmp_path / "ds1.state").exists()

    @pytest.mark.parametrize(
        "argv, message",
        [
            (["--force"], "force requires"),
            (["--seed", "7"], "seed requires"),
            (["--dataset", "ds1"], "must be given together"),
            (["--approach", "OnceAp"], "must be given together"),
        ],
        ids=["force-without-pair", "seed-without-pair", "dataset-only", "approach-only"],
    )
    def test_adapt_usage_errors(self, tmp_path, capsys, monkeypatch, argv, message):
        """Bad adapt option combinations exit 2 before loading. (implied)"""
        code = _cli(monkeypatch, "adapt", "--grid", str(tmp_path / "missing.json"), *argv)
        assert (code, message in capsys.readouterr().err) == (2, True)


class TestCommands:
    @pytest.mark.parametrize(
        "flags, seeds",
        [
            ([], ["9"]),
            (["--state", "all"], ["7", "8", "9"]),
            (["--state", "done", "running", "--rerun"], ["7 --rerun", "8"]),
            (["--state", "not-started", "--seed", "8", "9"], ["9"]),
        ],
        ids=["default", "all", "rerun-done", "filters"],
    )
    def test_commands_lists_selected_jobs(self, tmp_path, monkeypatch, flags, seeds):
        """One line per selected job (default: not done or running); --rerun marks done ones. (clause)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        run = tmp_path / "run"
        make_grid(str(run), approaches=[ScriptedApproach()], num_experiments=3).save()
        job_dir = run / "ds1" / "scripted"
        job_dir.mkdir(parents=True)
        (job_dir / "exp_7.json").write_text("{}")
        commands = tmp_path / "commands.sh"
        argv = ["commands", "--grid", str(run / "grid.json"), "--out", str(commands), "--python", "py3", *flags]
        with held_lock(job_dir / "exp_8.lock"):
            assert _cli(monkeypatch, *argv) == 0
        prefix = ["py3", "-m", "SRToolkit.experiments", "run_job", "--grid", str(run / "grid.json")]
        assert command_seeds(commands) == seeds
        assert [line[:6] for line in _command_lines(commands)] == [prefix] * len(seeds)

    def test_commands_line_runs_its_job(self, tmp_path, monkeypatch):
        """Each written line is a run_job call that runs its job. (implied)"""
        run = _cli_grid(tmp_path, monkeypatch, None)
        commands = tmp_path / "commands.sh"
        assert _cli(monkeypatch, "commands", "--grid", str(run / "grid.json"), "--out", str(commands)) == 0
        (line,) = _command_lines(commands)
        assert _cli(monkeypatch, *line[3:]) == 0
        assert len(Results.load(str(run / "ds1" / "scripted" / "exp_7.json"))) == 1

    def test_commands_line_runs_noisy_job(self, tmp_path, monkeypatch):
        """A noisy job's line carries --noise/--noise-kind and runs that job. (clause)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        run = tmp_path / "run"
        make_grid(str(run), approaches=[ScriptedApproach()], num_experiments=1, noise_levels=[0.01],
                  noise_kinds=["laplace"]).save()  # fmt: skip
        commands = tmp_path / "commands.sh"
        assert _cli(monkeypatch, "commands", "--grid", str(run / "grid.json"), "--out", str(commands)) == 0
        (line,) = _command_lines(commands)
        assert line[-4:] == ["--noise", "0.01", "--noise-kind", "laplace"]
        assert _cli(monkeypatch, *line[3:]) == 0
        (result,) = Results.load(str(run / "ds1_laplace0.01" / "scripted" / "exp_7.json"))
        assert result.metadata["dataset_metadata"]["noise"]["kind"] == "laplace"

    @pytest.mark.parametrize("state_present", [False, True], ids=["state-missing", "state-present"])
    def test_commands_writes_prepare_file(self, tmp_path, monkeypatch, capsys, state_present):
        """A missing state adds prepare_<out> and a message naming it. (clause)"""
        run = _once_grid(tmp_path, monkeypatch, OnceApproach(name="OnceAp"))
        state = tmp_path / ("ds1.state" if state_present else "unused.state")
        state.write_text("{}")
        commands, prepare = tmp_path / "commands.sh", tmp_path / "prepare_commands.sh"
        assert _cli(monkeypatch, "commands", "--grid", str(run / "grid.json"), "--out", str(commands)) == 0
        printed = str(prepare) in capsys.readouterr().out
        adapt = ["python", "-m", "SRToolkit.experiments", "adapt", "--grid", str(run / "grid.json")]
        lines = [] if state_present else [adapt + ["--dataset", "ds1", "--approach", "OnceAp", "--seed", "7"]]
        assert (_command_lines(prepare), printed) == (lines, not state_present)

    def test_commands_fetches_datasets_into_cache(self, tmp_path, monkeypatch):
        """commands fetches every dataset into the cache first. (clause)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        run = tmp_path / "run"
        make_grid(str(run), datasets=[make_dataset("ds1"), make_dataset("ds2")]).save()
        paths = [data_cache.dataset_path("unit_test", "1.0.0", name) for name in ("ds1", "ds2")]
        before = [path.exists() for path in paths]
        commands = tmp_path / "commands.sh"
        assert _cli(monkeypatch, "commands", "--grid", str(run / "grid.json"), "--out", str(commands)) == 0
        assert (before, [path.exists() for path in paths]) == ([False, False], [True, True])


class TestProgress:
    @pytest.mark.parametrize(
        "flags, kwargs",
        [
            ([], {}),
            (["--state", "all", "--seed", "7", "8", "--by", "dataset"], {"state": None, "seed": [7, 8], "by": "dataset"}),
            (["--by", "none"], {"by": None}),
        ],
        ids=["default", "filters", "by-none"],
    )  # fmt: skip
    def test_progress_prints_grid_progress(self, tmp_path, monkeypatch, capsys, flags, kwargs):
        """progress prints what grid.progress prints, with the same filters. (clause)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        run = tmp_path / "run"
        approach = ScriptedApproach(kill_seed=8, raise_seed=9)
        make_grid(str(run), approaches=[approach], num_experiments=3).save()
        assert _cli_run_job(monkeypatch, run, seed=7) == 0
        assert _cli_run_job(monkeypatch, run, seed=8) == 130
        with pytest.raises(RuntimeError, match="boom"):
            _cli_run_job(monkeypatch, run, seed=9)
        capsys.readouterr()
        ExperimentGrid.from_dict(str(run / "grid.json")).progress(**kwargs)
        expected = capsys.readouterr().out
        assert _cli(monkeypatch, "progress", "--grid", str(run / "grid.json"), *flags) == 0
        assert capsys.readouterr().out == expected


class TestFilters:
    @pytest.mark.parametrize(
        "flag, value, match",
        [
            ("--dataset", "zz", "dataset"),
            ("--approach", "zz", "approach"),
            ("--seed", "99", "seed"),
            ("--noise", "0.5", "noise"),
            ("--noise-kind", "laplace", "noise_kind"),
        ],
        ids=["dataset", "approach", "seed", "noise", "noise-kind"],
    )
    @pytest.mark.parametrize(
        "subcommand", [["commands", "--out", "commands.sh"], ["progress"]], ids=["commands", "progress"]
    )
    def test_filters_reach_the_grid(self, tmp_path, monkeypatch, subcommand, flag, value, match):
        """Each filter option is handed on to the grid's job selection. (implied)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        monkeypatch.chdir(tmp_path)
        make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()], noise_levels=[0, 0.01]).save()
        with pytest.raises(ValueError, match=match):
            _cli(monkeypatch, *subcommand, "--grid", str(tmp_path / "run" / "grid.json"), flag, value)
