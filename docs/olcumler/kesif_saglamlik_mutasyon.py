"""M1 of docs/olcumler/kesif_saglamlik_onkayit.md: hand-made mutation testing of the exploration slice.

usage: python docs/olcumler/kesif_saglamlik_mutasyon.py [--workers N] [--only 3,7] [--without-xfail] [--out STEM]

Each of the 24 mutants of the pre-registration (section 5) is a text replacement in one source file. For every mutant
the source tree ``src`` is copied to a temporary folder, the replacement is applied (it must match exactly the
stated number of times, else the harness stops: a mutant that no longer applies is not counted as killed), and the
slice tests run against the copy (``pytest -o pythonpath=<copy>``, ``-x``: stop at the first failure). A mutant is
killed when pytest exits with failures (code 1); the first failing test is recorded. Before the mutants the same
command runs on an unmutated copy and must pass (code 0), so that a kill is due to the mutant.

A strict xfail that passes under a mutant (XPASS(strict)) also fails the run; such a kill is marked in the record
(``first_failure_kind``), because the test caught a change, not a wrong value. ``--without-xfail`` (POST HOC, added
after the first run showed such kills) deselects the strict xfails of the ledger docs/vv_kutugu.json, so that every
kill comes from a check that passes on the unmutated code.

Writes <STEM>.json (every mutant: file, replacement, exit code, first failing test, time) and <STEM>.txt (one line
per mutant); STEM defaults to docs/olcumler/kesif_saglamlik_mutasyon. Exit code 0 when every mutant is killed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("kesif_saglamlik_mutasyon")
TESTS = [f"tests/toporlogy/{n}" for n in (
    "test_design_space.py", "test_history_matching.py", "test_acquisition.py", "test_surrogate.py",
    "test_exploration.py", "test_exploration_runs.py")]
S, A, H, D, E, R = (f"toporlogy/{p}" for p in (
    "optimization/surrogate.py", "optimization/acquisition.py", "optimization/history_matching.py",
    "optimization/design_space.py", "optimization/exploration.py", "execution/exploration_runs.py"))

# number, meaning (pre-registration section 5), file, old text, new text, expected number of occurrences
MUTANTS: list[tuple[int, str, str, str, str, int]] = [
    (1, "Matérn 5/2: r² coefficient 5/3 -> 5/4", S, "(5.0 / 3.0) * r2", "(5.0 / 4.0) * r2", 2),
    (2, "squared exponential exp(-r²/2) -> exp(-r²)", S, "exp(-0.5 * r2)", "exp(-1.0 * r2)", 2),
    (3, "REML log σ² term (n - p) -> n", S, "-0.5 * ((n - p) * torch.log(s2)", "-0.5 * (n * torch.log(s2)", 1),
    (4, "LOO residual (Qy)_i / Q_ii -> (Qy)_i", S, "res_s = (Q @ self.ys) / qd", "res_s = (Q @ self.ys)", 1),
    (5, "LOO variance σ² / Q_ii -> σ² · Q_ii", S, "np.sqrt(self.sigma2 / qd)", "np.sqrt(self.sigma2 * qd)", 1),
    (6, "prediction variance without the trend term", S,
     ' + np.einsum("ij,ji->i", u, Ai_u)', "", 1),
    (7, "co-Kriging variance ρ² s²_lo -> ρ s²_lo", S, "self.rho**2 * s_lo**2", "self.rho * s_lo**2", 1),
    (8, "ρ̂ without the scale change (β1 in standardised coordinates)", S,
     "float(self.high.beta[1] * self.high.y_std / self.lo_scale[1])", "float(self.high.beta[1])", 1),
    (9, "log_h middle branch 0.5·z·erfcx -> z·erfcx", A, "INV_SQRT_2PI + 0.5 * zb * erfcx", "INV_SQRT_2PI + zb * erfcx",
     1),
    (10, "log_h asymptotic branch -3/z² -> +3/z²", A, "np.log1p(-3.0 * w + 15.0 * w * w)",
     "np.log1p(3.0 * w + 15.0 * w * w)", 1),
    (11, "probability of feasibility (u - μ)/s -> (μ - u)/s", A, "(u - m) / np.where(s > 0, s, 1.0)",
     "(m - u) / np.where(s > 0, s, 1.0)", 1),
    (12, "hypervolume improvement width max(lo, y1) -> lo", A, "np.maximum(lo[None, :], Y[:, :1])", "lo[None, :]", 1),
    (13, "implausibility denominator without δ (shared total-sd helper)", H,
     "return m, np.sqrt(s * s + r.discrepancy**2)", "return m, s", 1),
    (14, "implausibility lower excess (lower - μ) -> (μ - lower)", H, "out.append((-1.0, -self.lower))",
     "out.append((1.0, self.lower))", 1),
    (15, "misclassification probability min(p, 1 - p) -> p (now: Φ(-|z|) -> Φ(-z))", H,
     "rows += [np.abs(bound - m) / s for bound", "rows += [(bound - m) / s for bound", 1),
    (16, "integer variable floor -> round", D, "np.floor(self.lower + uc * cells)", "np.round(self.lower + uc * cells)",
     1),
    (17, "continuous grid step range/RESOLUTION -> range/(RESOLUTION + 1)", D,
     "step = (self.upper - self.lower) / RESOLUTION", "step = (self.upper - self.lower) / (RESOLUTION + 1)", 1),
    (18, "select_diverse argmax -> argmin", D, "j = int(np.argmax(dist))", "j = int(np.argmin(dist))", 1),
    (19, "Kriging believer conditions on mean + sd instead of the mean", E,
     "            mean, _ = m.predict(u[None, :])\n            models[k] = m.condition(u[None, :], mean)",
     "            mean, sd_ = m.predict(u[None, :])\n            models[k] = m.condition(u[None, :], mean + sd_)", 1),
    (20, "configuration summary keeps the 'name' field", R, '_IGNORED_KEYS = ("name", "output")',
     '_IGNORED_KEYS = ("output",)', 1),
    (21, "NROY cut I <= cutoff -> I <= cutoff/3", E, "imp <= self.cutoff", "imp <= self.cutoff / 3", 1),
    (22, "near-optimal tolerance max(|best|, std) -> |best|", E,
     "max(abs(best), float(obs.std()) if len(obs) > 1 else 0.0, 1e-12)", "max(abs(best), 1e-12)", 1),
    (23, "range-edge margin lo <= margin -> lo < 0", H, "if lo[j] <= margin:", "if lo[j] < 0:", 1),
    (24, "hidden-constraint threshold log 0.5 -> log 0.05", E,
     "return np.asarray(S.log_success(U) >= math.log(LIKELY))", "return np.asarray(S.log_success(U) >= math.log(0.05))",
     1),
]
ENV = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "PYTHONHASHSEED": "0"}


def run(number: int, work: Path, mutant: tuple | None, extra: list[str]) -> dict:
    src = work / f"m{number:02d}" / "src"
    shutil.copytree(ROOT / "src", src, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    rec: dict = {"number": number}
    if mutant is not None:
        _, meaning, rel, old, new, count = mutant
        path = src / rel
        text = path.read_text(encoding="utf-8")
        found = text.count(old)
        if found != count:
            raise SystemExit(f"mutant {number}: {found} occurrence(s) of the old text in {rel}, expected {count}")
        path.write_text(text.replace(old, new), encoding="utf-8")
        rec.update(meaning=meaning, file=f"src/{rel}", old=old, new=new, occurrences=count)
    cmd = [sys.executable, "-m", "pytest", *TESTS, "-q", "-x", "-m", "not slow", "-p", "no:cacheprovider",
           "-o", f"pythonpath={src.as_posix()}", "-rf", *extra]  # posix: the ini value is shlex-split
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT,  # noqa: S603 -- the fixed pytest command
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env={**os.environ, **ENV}, check=False)
    lines = re.findall(r"^FAILED (\S+)(.*)$", proc.stdout, re.MULTILINE)
    failed = [n for n, _ in lines]
    summary = [ln for ln in proc.stdout.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    kind = None if not lines else "xpass-strict" if "XPASS(strict)" in lines[0][1] else "failure"
    rec.update(exit_code=proc.returncode, first_failure=failed[0] if failed else None, first_failure_kind=kind,
               summary=summary[-1].strip("= ") if summary else proc.stdout[-300:],
               seconds=round(time.perf_counter() - t0, 1))
    if mutant is not None:
        rec["killed"] = proc.returncode == 1 and bool(failed)
    shutil.rmtree(src.parent, ignore_errors=True)
    print(f"{'base' if mutant is None else f'M{number:02d}'}: exit {proc.returncode}, {rec['summary']}, "
          f"{rec['first_failure']}", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--without-xfail", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    chosen = [m for m in MUTANTS if not a.only or str(m[0]) in a.only.split(",")]
    extra: list[str] = []
    if a.without_xfail:
        ledger = json.loads((ROOT / "docs" / "vv_kutugu.json").read_text(encoding="utf-8"))
        extra = [f"--deselect={e['nodeid']}" for e in ledger["xfail"] if e["nodeid"].split("::")[0] in TESTS]
    with tempfile.TemporaryDirectory(prefix="kesif_mut_") as tmp:
        work = Path(tmp)
        base = run(0, work, None, extra)
        if base["exit_code"] != 0:
            print("the unmutated copy does not pass: no mutant is judged")
            return 2
        with ThreadPoolExecutor(a.workers) as pool:
            results = list(pool.map(lambda m: run(m[0], work, m, extra), chosen))
    killed = sum(r["killed"] for r in results)
    rec = {"when": time.strftime("%Y-%m-%d %H:%M:%S %z"), "command": "pytest " + " ".join(TESTS)
           + " -q -x -m 'not slow' -o pythonpath=<mutated copy>/src", "deselected": [x.split("=", 1)[1] for x in extra],
           "env": ENV, "baseline": base,
           "killed": killed, "total": len(results), "mutants": results}
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    variant = f", {len(extra)} strict xfails deselected" if extra else ""
    lines = [f"M1 mutation testing, {rec['when']}: {killed}/{len(results)} killed{variant}",
             f"baseline (unmutated copy): exit {base['exit_code']}, {base['summary']}, {base['seconds']} s"]
    for r in results:
        lines.append(f"M{r['number']:02d} {'KILLED  ' if r['killed'] else 'SURVIVED'} {r['meaning']}; "
                     f"exit {r['exit_code']}; first failure {r['first_failure']} ({r['first_failure_kind']}); "
                     f"{r['seconds']} s")
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[0])
    return 0 if killed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
