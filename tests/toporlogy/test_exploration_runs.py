"""Run cache, config evaluator and the ``explore`` command: records C1-C3 and C5 of
``docs/olcumler/kesif_onkayit.md``.

C3 drives the half MBB beam of ``examples/mbb2d.yaml`` on a 30 x 10 grid with 30 iterations (preliminary-design
setting: the runs are not converged and the report says so).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from toporlogy.configuration.registry import ConfigError
from toporlogy.configuration.resolve import apply_overrides, resolve
from toporlogy.execution import exploration_runs as X
from toporlogy.execution.cli import main

ROOT = Path(__file__).resolve().parents[2]
MBB = ROOT / "examples" / "mbb2d.yaml"


def raw() -> dict:
    return yaml.safe_load(MBB.read_text(encoding="utf-8"))


class FakeRunner:
    """Stands in for run_setup: writes a summary.json and counts calls."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, setup, folder, source=None, overrides=()):
        self.calls += 1
        s = {"objective": 100.0 + self.calls, "constraints": [{"name": "volume", "value": 0.5}], "iterations": 3,
             "seconds": 0.1, "grey_fraction": 0.2, "max_violation": 0.0, "status": "ok"}
        (Path(folder) / "summary.json").write_text(json.dumps(s), encoding="utf-8")
        return s


# ------------------------------------------------------------------------------------------------------- C1
def test_c1_cache_key_and_hit(tmp_path) -> None:
    a = resolve(apply_overrides(raw(), ["chain.0.rmin=1.5", "constraints.0.upper=0.4"]))
    b = resolve(apply_overrides(raw(), ["constraints.0.upper=0.4", "chain.0.rmin=1.5", "name=other"]))
    c = resolve(apply_overrides(raw(), ["constraints.0.upper=0.41", "chain.0.rmin=1.5"]))
    assert X.config_hash(a) == X.config_hash(b)
    assert X.config_hash(a) != X.config_hash(c)
    fake = FakeRunner()
    ev = X.ConfigEvaluator(raw(), X.RunCache(tmp_path / "cache", code="A"), runner=fake)
    p = {"constraints.0.upper": 0.4}
    first, second = ev([p], "high")[0], ev([p], "high")[0]
    assert fake.calls == 1
    assert (first["source"], second["source"]) == ("run", "cache")
    assert first["outputs"] == second["outputs"]
    assert ev.stats["runs"] == 1 and ev.stats["cache"] == 1


# ------------------------------------------------------------------------------------------------------- C2
def test_c2_code_fingerprint(tmp_path) -> None:
    p = {"constraints.0.upper": 0.4}
    fake = FakeRunner()
    X.ConfigEvaluator(raw(), X.RunCache(tmp_path, code="A" * 64), runner=fake)([p], "high")
    same = X.ConfigEvaluator(raw(), X.RunCache(tmp_path, code="B" * 64), runner=fake)
    assert same([p], "high")[0]["source"] == "run" and fake.calls == 2
    fake2 = FakeRunner()
    anyc = X.ConfigEvaluator(raw(), X.RunCache(tmp_path, reuse="any-code", code="C" * 64), runner=fake2)
    row = anyc([p], "high")[0]
    assert fake2.calls == 0
    assert row["source"] == "cache (other code)"
    assert anyc.stats["other_code"] == 1


# ------------------------------------------------------------------------------------------------------- C3
def test_c3_explore_command_end_to_end_and_cached_repeat(tmp_path, capsys) -> None:
    args = ["explore", str(MBB), "--set", "domain.shape=[30,10]", "--set", "run.max_iter=30",
            "--var", "constraints.0.upper=0.3:0.6", "--var", "chain.0.rmin=1.2:3.0", "--minimize", "objective",
            "--budget", "10", "--candidates", "2", "--cache", str(tmp_path / "cache")]
    code = main([*args, "--out", str(tmp_path / "a")])
    first = capsys.readouterr().out
    assert code in (0, 1)
    assert (tmp_path / "a" / "exploration.json").is_file()
    assert (tmp_path / "a" / "samples.csv").is_file()
    assert "RUNS" in first
    code2 = main([*args, "--out", str(tmp_path / "b")])
    second = capsys.readouterr().out
    assert code2 == code
    assert "RUNS          0 new, 10 from the cache" in second


# ------------------------------------------------------------------------------------------------------- C5
@pytest.mark.parametrize(("extra", "message"), [
    (["--var", "chain.9.rmin=1:2", "--minimize", "objective"], ""),
    (["--var", "constraints.0.upper=0.6:0.3", "--minimize", "objective"], "lower < upper"),
    (["--var", "constraints.0.upper=0.3:0.6", "--minimize", "objective", "--budget", "4"], "budget too small"),
    (["--var", "constraints.0.upper=0.3:0.6", "--minimize", "complience"], 'unknown output "complience"'),
])
def test_c5_refusals_before_any_run(tmp_path, capsys, extra, message) -> None:
    argv = ["explore", str(MBB), "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "x")]
    if "--budget" not in extra:
        argv += ["--budget", "12"]
    code = main([*argv, *extra])
    err = capsys.readouterr().err
    assert code == 2
    assert message in err
    assert not (tmp_path / "cache").exists()


def test_parsers() -> None:
    v = X.parse_variable(" chain.0.rmin = 1 : 3 : log ")
    assert (v.name, v.lower, v.upper, v.kind, v.log) == ("chain.0.rmin", 1.0, 3.0, "continuous", True)
    assert X.parse_variable("a=2:8:int").kind == "integer"
    r = X.parse_requirement("objective <= 120 ~ 5")
    assert (r.output, r.upper, r.lower, r.discrepancy) == ("objective", 120.0, None, 5.0)
    assert X.parse_requirement("volume=0.3:0.4").lower == 0.3
    with pytest.raises(ConfigError):
        X.parse_requirement("objective < 3")
    with pytest.raises(ConfigError):
        X.parse_variable("a=1:2:cubic")


# ------------------------------------------------------------------- L2t, L3t of kesif_saglamlik_onkayit.md
BASE = ["explore", str(MBB), "--set", "domain.shape=[30,10]", "--set", "run.max_iter=30",
        "--var", "constraints.0.upper=0.3:0.6", "--minimize", "objective"]


def test_l2t_cli_keeps_the_record_when_too_few_runs_succeed(tmp_path, capsys, monkeypatch) -> None:
    import toporlogy.execution.runner as R

    def broken(setup, folder, source=None, overrides=()):
        raise RuntimeError("solver crashed")

    monkeypatch.setattr(R, "run_setup", broken)
    code = main([*BASE, "--budget", "8", "--candidates", "1", "--cache", str(tmp_path / "c"), "--out",
                 str(tmp_path / "a")])
    out = capsys.readouterr().out
    assert code == 1
    rec = json.loads((tmp_path / "a" / "exploration.json").read_text(encoding="utf-8"))
    assert "0 successful analyses of 7" in rec["final"]["stopped"]
    assert len(rec["evaluations"]) == 7 and (tmp_path / "a" / "samples.csv").is_file()
    assert "RESULT        exploration stopped: 0 successful analyses of 7" in out
    assert "7 failed" in out and "NEXT" in out


def test_l3t_cli_keeps_the_record_when_the_bridge_fails(tmp_path, capsys, monkeypatch) -> None:
    import toporlogy.execution.runner as R
    fake = FakeRunner()

    def cheap_only(setup, folder, source=None, overrides=()):
        if "run.max_iter=31" in overrides:
            raise RuntimeError("expensive solver crashed")
        return fake(setup, folder, source, overrides)

    monkeypatch.setattr(R, "run_setup", cheap_only)
    code = main([*BASE, "--budget", "8", "--candidates", "1", "--high-budget", "5", "--high", "run.max_iter=31",
                 "--cache", str(tmp_path / "c"), "--out", str(tmp_path / "a")])
    out = capsys.readouterr().out
    assert code == 1
    rec = json.loads((tmp_path / "a" / "exploration.json").read_text(encoding="utf-8"))
    assert "co-Kriging needs 4" in rec["final"]["stopped"]
    assert [e["fidelity"] for e in rec["evaluations"]].count("high") == 4
    assert "exploration stopped" in out


# ------------------------------------------------------------------- K1 additions (POST HOC: added after the first
# coverage measurement, kesif_saglamlik_kapsama_ilk.txt, found these paths unexercised)
def test_run_outputs_leave_out_missing_and_non_numeric_values() -> None:
    s = {"objective": 3, "iterations": True, "seconds": None, "grey_fraction": "n/a", "max_violation": 0.0,
         "constraints": [{"name": "volume", "value": 0.4}, {"name": "stress", "value": None}]}
    assert X.run_outputs(s) == {"objective": 3.0, "max_violation": 0.0, "volume": 0.4}


def test_cache_refuses_an_unknown_policy_and_skips_incomplete_entries(tmp_path) -> None:
    with pytest.raises(ValueError, match="reuse"):
        X.RunCache(tmp_path, reuse="always")
    resolved = resolve(raw())
    other = X.RunCache(tmp_path, code="A" * 64)
    f = other.prepare(resolved)                               # a run that never finished: no cache_entry.json
    (f / "summary.json").write_text("{}", encoding="utf-8")
    assert X.RunCache(tmp_path, reuse="any-code", code="B" * 64).lookup(resolved) is None
    (f / "leftover.txt").write_text("x", encoding="utf-8")
    again = other.prepare(resolved)                           # an incomplete earlier attempt is removed
    assert again == f and list(f.iterdir()) == []


def test_evaluator_records_config_errors_and_runner_failures_without_a_callback(tmp_path) -> None:
    import toporlogy.execution.runner as R

    def crash(setup, folder, source=None, overrides=()):
        raise RuntimeError("solver crashed")

    default = X.ConfigEvaluator(raw(), X.RunCache(tmp_path, code="A" * 64))
    assert default.runner is R.run_setup
    ev = X.ConfigEvaluator(raw(), X.RunCache(tmp_path, code="A" * 64), runner=crash)
    bad, failed = ev([{"run.max_iter": -5}, {"constraints.0.upper": 0.4}], "high")
    assert bad["status"] == "failed" and bad["note"].startswith("config error: ") and "max_iter" in bad["note"]
    assert failed["status"] == "failed" and failed["note"] == "RuntimeError: solver crashed"
    assert ev.stats["failed"] == 2 and ev.stats["runs"] == 0


def test_parser_refusals() -> None:
    assert X.parse_requirement("stress >= 2").lower == 2.0
    for text, flag in (("chain.0.rmin", "--var"), ("a<=1~x", "--require"), ("a<=one", "--require")):
        call = X.parse_variable if flag == "--var" else X.parse_requirement
        with pytest.raises(ConfigError, match=flag):
            call(text)
