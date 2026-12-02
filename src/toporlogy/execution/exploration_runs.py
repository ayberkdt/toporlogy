"""Running configs for a design exploration: a content-addressed run cache and the evaluator that turns design
points into ``--set`` overrides, runs and outputs (:func:`toporlogy.optimization.exploration.explore`).

Run cache
---------
A run is stored under ``<root>/<config hash[:20]>/<code hash[:12]>/``: the SHA-256 of the **resolved** config
(defaults filled, so two spellings of the same problem share an entry; the keys ``name`` and ``output`` are left out
because they do not change the result) and the SHA-256 of the toporlogy source tree (every ``.py`` file under the
package, path and bytes). ``reuse="same-code"`` (default) reuses only a run made by the same code;
``reuse="any-code"`` also reuses runs of other code versions, and every such reuse is counted (``other_code``). An
entry is complete when ``summary.json`` and ``cache_entry.json`` exist; an interrupted run (no summary) is removed and
run again. Failed runs are not cached (a failure may be transient; it is run again next time).

Outputs of a run (names usable as objectives and requirements): ``objective``, every constraint by its name,
``iterations``, ``seconds``, ``grey_fraction``, ``max_violation``.

Parallel runs
-------------
``ConfigEvaluator(..., workers=k)`` with k > 1 runs the cache misses of one batch in k worker processes (spawn
start method, each with the parent's number of torch threads, so a run computes what it computes serially). The
lookups, the cache commits, the rows and the ``on_run`` calls stay in the main process and in the order of the
points; a configuration that appears twice in a batch is run once and the repeat is a cache hit, as in a serial
batch. Only the default runner can be sent to a worker (a custom ``runner`` needs ``workers=1``). Pre-registered
checks: ``docs/olcumler/kullanilabilirlik_onkayit.md`` (KU4).

Verification: ``tests/toporlogy/test_exploration_runs.py`` (records C1-C3, C5 of ``docs/olcumler/kesif_onkayit.md``).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from toporlogy.configuration.build import build
from toporlogy.configuration.registry import ConfigError
from toporlogy.configuration.resolve import apply_overrides, resolve
from toporlogy.optimization.design_space import DesignVariable
from toporlogy.optimization.exploration import Objective
from toporlogy.optimization.history_matching import Requirement

__all__ = ["RunCache", "ConfigEvaluator", "config_hash", "source_fingerprint", "parse_variable", "parse_requirement",
           "run_outputs", "objectives_from", "REUSE_POLICIES", "STANDARD_OUTPUTS"]

REUSE_POLICIES = ("same-code", "any-code")
STANDARD_OUTPUTS = ("objective", "iterations", "seconds", "grey_fraction", "max_violation")
_IGNORED_KEYS = ("name", "output")


def config_hash(resolved: Mapping[str, Any]) -> str:
    """SHA-256 of the resolved config without ``name`` and ``output`` (canonical JSON, sorted keys)."""
    body = {k: v for k, v in resolved.items() if k not in _IGNORED_KEYS}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=repr).encode()).hexdigest()


@lru_cache(maxsize=1)
def source_fingerprint() -> str:
    """SHA-256 over every ``.py`` file of the toporlogy package (relative path and content, sorted by path)."""
    import toporlogy                      # the package itself, to find its folder (imported already by the caller)
    root = Path(toporlogy.__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


def run_outputs(summary: Mapping[str, Any]) -> dict[str, float]:
    """Output values of a run summary (module notes); None values are left out."""
    out: dict[str, float] = {}
    for k in STANDARD_OUTPUTS:
        v = summary.get(k)
        if isinstance(v, int | float) and not isinstance(v, bool):
            out[k] = float(v)
    for c in summary.get("constraints", []):
        if c.get("value") is not None:
            out[str(c["name"])] = float(c["value"])
    return out


class RunCache:
    """Content-addressed store of finished runs (module notes)."""

    def __init__(self, root: str | Path, reuse: str = "same-code", code: str | None = None) -> None:
        """Cache under ``root``; ``reuse`` one of REUSE_POLICIES; ``code`` defaults to :func:`source_fingerprint`."""
        if reuse not in REUSE_POLICIES:
            raise ValueError(f"reuse: one of {REUSE_POLICIES}")
        self.root = Path(root)
        self.reuse = reuse
        self.code = code or source_fingerprint()

    def folder(self, resolved: Mapping[str, Any]) -> Path:
        """Folder of the entry for this resolved configuration made by this code."""
        return self.root / config_hash(resolved)[:20] / self.code[:12]

    def lookup(self, resolved: Mapping[str, Any]) -> tuple[dict[str, Any], Path, bool] | None:
        """(summary, folder, made by this code) of a complete entry, or None."""
        base = self.root / config_hash(resolved)[:20]
        own = base / self.code[:12]
        if _complete(own):
            return _read_summary(own), own, True
        if self.reuse == "any-code" and base.is_dir():
            for sub in sorted(base.iterdir()):
                if sub != own and _complete(sub):
                    return _read_summary(sub), sub, False
        return None

    def prepare(self, resolved: Mapping[str, Any]) -> Path:
        """An empty folder for a new run (an incomplete earlier attempt is removed)."""
        f = self.folder(resolved)
        if f.exists():
            shutil.rmtree(f)
        f.mkdir(parents=True)
        return f

    def commit(self, resolved: Mapping[str, Any], folder: Path, overrides: Sequence[str]) -> None:
        """Mark a finished run complete: ``cache_entry.json`` is written last, by an atomic rename."""
        entry = {"config_sha256": config_hash(resolved), "code_sha256": self.code, "overrides": list(overrides),
                 "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        tmp = folder / "cache_entry.json.tmp"
        tmp.write_text(json.dumps(entry, indent=1) + "\n", encoding="utf-8")
        tmp.replace(folder / "cache_entry.json")

    def entries(self) -> int:
        """Number of complete entries (any code)."""
        if not self.root.is_dir():
            return 0
        return sum(1 for p in self.root.glob("*/*") if _complete(p))


def _complete(folder: Path) -> bool:
    return (folder / "summary.json").is_file() and (folder / "cache_entry.json").is_file()


def _read_summary(folder: Path) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return out


# ================================================================================================ parsing
def parse_variable(text: str) -> DesignVariable:
    """``KEY=LO:HI`` with optional ``:int`` and / or ``:log`` (spaces ignored)."""
    s = "".join(text.split())
    if "=" not in s:
        raise ConfigError(f'"{text}": expected KEY=LOW:HIGH[:int][:log]', "--var")
    key, rng = s.split("=", 1)
    parts = rng.split(":")
    flags = {p.lower() for p in parts[2:]}
    if len(parts) < 2 or not key or flags - {"int", "log"}:
        raise ConfigError(f'"{text}": expected KEY=LOW:HIGH[:int][:log]', "--var")
    try:
        lo, hi = float(parts[0]), float(parts[1])
        return DesignVariable(key, lo, hi, "integer" if "int" in flags else "continuous", "log" in flags)
    except ValueError as e:
        raise ConfigError(f'"{text}": {e}', "--var") from None


def parse_requirement(text: str) -> Requirement:
    """``NAME<=V``, ``NAME>=V`` or ``NAME=LO:HI``, optionally followed by ``~SD`` (model discrepancy)."""
    s = "".join(text.split())
    disc = 0.0
    if "~" in s:
        s, d = s.split("~", 1)
        try:
            disc = float(d)
        except ValueError:
            raise ConfigError(f'"{text}": the discrepancy after ~ must be a number', "--require") from None
    try:
        if "<=" in s:
            name, v = s.split("<=", 1)
            return Requirement(name, upper=float(v), discrepancy=disc)
        if ">=" in s:
            name, v = s.split(">=", 1)
            return Requirement(name, lower=float(v), discrepancy=disc)
        if "=" in s and ":" in s:
            name, band = s.split("=", 1)
            lo, hi = band.split(":", 1)
            return Requirement(name, lower=float(lo), upper=float(hi), discrepancy=disc)
    except ValueError as e:
        raise ConfigError(f'"{text}": {e}', "--require") from None
    raise ConfigError(f'"{text}": expected NAME<=V, NAME>=V or NAME=LOW:HIGH (optionally ~SD)', "--require")


# ================================================================================================ evaluator
class ConfigEvaluator:
    """``evaluate(points, fidelity)`` for :func:`~toporlogy.optimization.exploration.explore`: each point becomes
    the overrides ``base_overrides + fidelity overrides + design values`` of the raw config, is looked up in the
    cache and run when missing."""

    def __init__(self, raw: Mapping[str, Any], cache: RunCache, *, base_overrides: Sequence[str] = (),
                 fidelity_overrides: Mapping[str, Sequence[str]] | None = None, source: str | None = None,
                 on_run: Callable[[dict[str, Any]], None] | None = None,
                 runner: Callable[..., dict[str, Any]] | None = None, workers: int = 1) -> None:
        """``raw``: the configuration before overrides; ``on_run``: called with each row; ``runner``: defaults to
        :func:`~toporlogy.execution.runner.run_setup`; ``workers``: processes for the runs of a batch (module
        notes)."""
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError(f"workers: an integer >= 1, got {workers!r}")
        if workers > 1 and runner is not None:
            raise ValueError("workers > 1 runs the default runner in worker processes; a custom runner needs workers=1")
        self.workers = workers
        self.raw, self.cache = dict(raw), cache
        self.base_overrides = list(base_overrides)
        self.fidelity_overrides = {k: list(v) for k, v in (fidelity_overrides or {}).items()}
        self.source, self.on_run = source, on_run
        if runner is None:
            from toporlogy.execution.runner import run_setup   # the solver stack loads only when a run is needed
            runner = run_setup
        self.runner = runner
        self.stats = {"runs": 0, "cache": 0, "other_code": 0, "failed": 0, "not_ok_status": 0}

    def overrides(self, point: Mapping[str, Any], fidelity: str) -> list[str]:
        """Base, then fidelity, then design-value overrides (later ones win)."""
        return [*self.base_overrides, *self.fidelity_overrides.get(fidelity, []),
                *(f"{k}={json.dumps(v)}" for k, v in point.items())]

    def resolved(self, point: Mapping[str, Any], fidelity: str) -> dict[str, Any]:
        """The resolved configuration of one point at one fidelity."""
        return resolve(apply_overrides(self.raw, self.overrides(point, fidelity)))

    def __call__(self, points: list[dict[str, float]], fidelity: str) -> list[dict[str, Any]]:
        """One result row per point (:meth:`one`; the runs of the batch in parallel with ``workers`` > 1)."""
        if self.workers == 1 or len(points) < 2:
            return [self.one(p, fidelity) for p in points]
        return self._parallel(points, fidelity)

    def _parallel(self, points: list[dict[str, float]], fidelity: str) -> list[dict[str, Any]]:
        import multiprocessing

        import torch
        plan: list[tuple[str, Mapping[str, Any], Any, float]] = []
        jobs: dict[str, tuple[dict[str, Any], Path, list[str]]] = {}
        for p in points:
            t0 = time.perf_counter()
            try:
                resolved = self.resolved(p, fidelity)
            except ConfigError:
                plan.append(("one", p, None, t0))
                continue
            key = config_hash(resolved)
            if self.cache.lookup(resolved) is not None or key in jobs:
                plan.append(("one", p, None, t0))       # a cache hit (a repeat: after the first run is committed)
                continue
            jobs[key] = (resolved, self.cache.prepare(resolved), self.overrides(p, fidelity))
            plan.append(("run", p, key, t0))
        done: dict[str, tuple[str, Any, float]] = {}
        if jobs:
            ctx = multiprocessing.get_context("spawn")
            threads = torch.get_num_threads()
            with ProcessPoolExecutor(max_workers=min(self.workers, len(jobs)), mp_context=ctx) as ex:
                futs = {k: ex.submit(_run_in_worker, r, str(f), self.source, ov, threads)
                        for k, (r, f, ov) in jobs.items()}
                for k, fut in futs.items():
                    done[k] = fut.result()
        rows = []
        for kind, pt, key, t0 in plan:
            if kind == "one":
                rows.append(self.one(pt, fidelity))
                continue
            resolved, folder, ov = jobs[key]
            status, value, seconds = done[key]
            if status == "error":
                shutil.rmtree(folder, ignore_errors=True)
                rows.append(self._failed(pt, fidelity, value, t0))
                continue
            self.cache.commit(resolved, folder, ov)
            self.stats["runs"] += 1
            rows.append(self._done(pt, fidelity, value, folder, "run", seconds))
        return rows

    def one(self, point: Mapping[str, Any], fidelity: str) -> dict[str, Any]:
        """Result row of one point: from the cache when a complete entry exists, from a new run otherwise."""
        ov = self.overrides(point, fidelity)
        t0 = time.perf_counter()
        try:
            resolved = self.resolved(point, fidelity)
        except ConfigError as e:
            return self._failed(point, fidelity, f"config error: {e}", t0)
        hit = self.cache.lookup(resolved)
        if hit is not None:
            summary, folder, same = hit
            self.stats["cache"] += 1
            if not same:
                self.stats["other_code"] += 1
            return self._done(point, fidelity, summary, folder, "cache" if same else "cache (other code)", 0.0)
        folder = self.cache.prepare(resolved)
        try:
            setup = build(resolved)
            summary = self.runner(setup, folder, source=self.source, overrides=ov)
        except Exception as e:  # noqa: BLE001 - a failed analysis is a record, not the end of the exploration
            shutil.rmtree(folder, ignore_errors=True)
            return self._failed(point, fidelity, f"{type(e).__name__}: {e}", t0)
        self.cache.commit(resolved, folder, ov)
        self.stats["runs"] += 1
        return self._done(point, fidelity, summary, folder, "run", time.perf_counter() - t0)

    def _done(self, point: Mapping[str, Any], fidelity: str, summary: Mapping[str, Any], folder: Path, source: str,
              seconds: float) -> dict[str, Any]:
        outs = run_outputs(summary)
        status = str(summary.get("status", "ok"))
        if status != "ok":
            self.stats["not_ok_status"] += 1
        bad = [k for k, v in outs.items() if not math.isfinite(v)]
        row = {"outputs": outs, "status": "failed" if bad else "ok", "source": source, "seconds": seconds,
               "note": f"{folder.as_posix()} | run status: {status}", "run_status": status}
        if self.on_run is not None:
            self.on_run({"point": dict(point), "fidelity": fidelity, **row})
        return row

    def _failed(self, point: Mapping[str, Any], fidelity: str, note: str, t0: float) -> dict[str, Any]:
        self.stats["failed"] += 1
        row = {"outputs": {}, "status": "failed", "source": "run", "seconds": time.perf_counter() - t0, "note": note,
               "run_status": "failed"}
        if self.on_run is not None:
            self.on_run({"point": dict(point), "fidelity": fidelity, **row})
        return row


def _run_in_worker(resolved: dict[str, Any], folder: str, source: str | None, overrides: list[str],
                   threads: int) -> tuple[str, Any, float]:
    """One run in a worker process: ("ok", summary, seconds) or ("error", "<type>: <message>", seconds)."""
    import torch

    from toporlogy.execution.runner import run_setup
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    try:
        summary = run_setup(build(resolved), Path(folder), source=source, overrides=overrides)
    except Exception as e:  # noqa: BLE001 - a failed analysis is a record, not the end of the exploration
        return "error", f"{type(e).__name__}: {e}", time.perf_counter() - t0
    return "ok", summary, time.perf_counter() - t0


def objectives_from(minimize: Sequence[str], maximize: Sequence[str]) -> tuple[Objective, ...]:
    """Objectives from the CLI lists: the minimised outputs first, then the maximised ones."""
    return tuple([Objective(n, "min") for n in minimize] + [Objective(n, "max") for n in maximize])
