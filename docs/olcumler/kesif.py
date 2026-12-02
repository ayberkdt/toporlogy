"""Measured values of the exploration slice (pre-registration: docs/olcumler/kesif_onkayit.md).

usage: PYTHONPATH=src python docs/olcumler/kesif.py [out.json]
Writes docs/olcumler/kesif.json; every number in kesif.md comes from that file. Part 1 recomputes the values behind
the registered checks (same functions, sizes and seeds as the tests). Part 2 is a demonstration outside the
pre-registration: the half MBB beam (examples/mbb2d.yaml, 60 x 20) explored with two fidelities, the cheap analysis
stopped after 25 iterations, the expensive one run to the default 300 iterations / tol 0.01.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import qmc

from toporlogy.execution.exploration_runs import ConfigEvaluator, RunCache
from toporlogy.optimization import acquisition as acq
from toporlogy.optimization import design_space as DS
from toporlogy.optimization import exploration as E
from toporlogy.optimization import history_matching as HM
from toporlogy.optimization.surrogate import CoKriging, GaussianProcess

ROOT = Path(__file__).resolve().parents[2]
BR = np.array([[-5.0, 10.0], [0.0, 15.0]])
BH = np.array([[0.05, 0.15], [100, 50000], [63070, 115600], [990, 1110], [63.1, 116], [700, 820], [1120, 1680],
               [9855, 12045]], float)


def branin(X: np.ndarray) -> np.ndarray:
    x1, x2 = X[:, 0], X[:, 1]
    return (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


def borehole(X: np.ndarray) -> np.ndarray:
    rw, r, Tu, Hu, Tl, Hl, L, Kw = X.T
    lr = np.log(r / rw)
    return 2 * np.pi * Tu * (Hu - Hl) / (lr * (1 + 2 * L * Tu / (lr * rw**2 * Kw) + Tu / Tl))


def space_of(b: np.ndarray) -> DS.DesignSpace:
    return DS.DesignSpace(tuple(DS.DesignVariable(f"x{j}", float(lo), float(hi)) for j, (lo, hi) in enumerate(b)))


def held_out(b: np.ndarray, n: int = 1000) -> np.ndarray:
    return qmc.scale(qmc.Sobol(len(b), scramble=True, seed=5).random(1024)[:n], b[:, 0], b[:, 1])


def accuracy(f, b: np.ndarray, n: int, seed: int) -> dict:
    sp = space_of(b)
    X = sp.values(sp.maximin_lhs(n, seed))
    t0 = time.perf_counter()
    gp = GaussianProcess.fit(X, f(X), b)
    fit_s = time.perf_counter() - t0
    Xt = held_out(b)
    m, s = gp.predict(Xt)
    y = f(Xt)
    rmse = float(np.sqrt(np.mean((y - m) ** 2)))
    d = gp.diagnostics()
    return {"n": n, "q2_test": float(1 - ((y - m) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "coverage95_test": float(np.mean(np.abs((y - m) / s) <= 1.96)), "rmse_test": rmse,
            "q2_loo": d.q2, "rmse_loo": d.rmse, "loo_over_test": d.rmse / rmse, "fit_seconds": fit_s}


def part1() -> dict:
    out: dict = {"S4a_S5_S7_branin": accuracy(branin, BR, 30, 1), "S4b_S7_borehole": accuracy(borehole, BH, 80, 2)}
    rng = np.random.default_rng(6)
    X = rng.random((100, 2))
    f = np.sin(2 * np.pi * X[:, 0]) + X[:, 1] ** 2
    sn = 0.05 * float(f.std())
    gp = GaussianProcess.fit(X, f + sn * rng.standard_normal(100), [[0, 1], [0, 1]])
    out["S6_noise_ratio"] = gp.noise_variance / sn**2
    fo = lambda x: (6 * x - 2) ** 2 * np.sin(12 * x - 4)                     # noqa: E731
    xl, xh = np.linspace(0, 1, 11).reshape(-1, 1), np.array([[0.0], [0.4], [0.6], [1.0]])
    ck = CoKriging.fit(xl, (0.5 * fo(xl) + 10 * (xl - 0.5) - 5).ravel(), xh, fo(xh).ravel(), [[0, 1]])
    gh = GaussianProcess.fit(xh, fo(xh).ravel(), [[0, 1]])
    xt = np.linspace(0, 1, 201).reshape(-1, 1)
    r = lambda m: float(np.sqrt(np.mean((m - fo(xt).ravel()) ** 2)))        # noqa: E731
    out["S8_forrester"] = {"rho": ck.rho, "rmse_cokriging": r(ck.predict(xt)[0]),
                           "rmse_high_only": r(gh.predict(xt)[0])}

    sp = space_of(BR)

    def ev(points, fidelity):
        return [{"outputs": {"f": float(branin(np.array([[p["x0"], p["x1"]]]))[0]), "g": p["x0"] + p["x1"]}}
                for p in points]

    ego, lhs = [], []
    for s in range(5):
        res = E.explore(sp, ev, budget=30, objectives=[E.Objective("f")], n_initial=10, batch=1, candidates=0,
                        seed=s, sensitivity=False)
        ego.append(min(e.outputs["f"] for e in res.evaluations) - 0.397887)
        lhs.append(float(branin(sp.values(sp.maximin_lhs(30, s))).min()) - 0.397887)
    out["A3_gap"] = {"ego": ego, "lhs": lhs, "ego_median": float(np.median(ego)), "lhs_median": float(np.median(lhs))}
    res = E.explore(sp, ev, budget=35, objectives=[E.Objective("f")], requirements=[HM.Requirement("g", lower=10.0)],
                    n_initial=10, batch=1, candidates=0, sensitivity=False)
    best = min(e.outputs["f"] for e in res.evaluations if e.outputs["g"] >= 10.0)
    g1, g2 = np.meshgrid(np.linspace(-5, 10, 400), np.linspace(0, 15, 400))
    fg = branin(np.column_stack([g1.ravel(), g2.ravel()])).reshape(g1.shape)
    gmin = float(fg[g1 + g2 >= 10].min())
    out["A4"] = {"best_feasible": best, "grid_min": gmin, "gap_over_range": (best - gmin) / float(np.ptp(fg))}
    front = np.array([[0.1, 0.9], [0.3, 0.5], [0.6, 0.3], [0.9, 0.05], [0.5, 0.6]])
    q = acq.expected_hypervolume_improvement([[0.35, 0.35]], [[0.15, 0.2]], front, [1, 1], n=4096)[0]
    Y = np.array([0.35, 0.35]) + np.array([0.15, 0.2]) * np.random.default_rng(11).standard_normal((200_000, 2))
    v = acq.hypervolume_improvement_2d(Y, front, [1, 1])
    out["A6c"] = {"qmc": float(q), "mc": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v)))}
    req = HM.Requirement("f", upper=20.0)
    res = E.explore(sp, ev, budget=40, requirements=[req], candidates=0, sensitivity=False)
    V = sp.values(qmc.Sobol(2, scramble=True, seed=123).random(2**15)[:20000])
    acc = branin(V) <= 20.0
    keep = res.implausibility(V) <= 3.0
    out["N1"] = {"true_fraction": float(acc.mean()), "nroy_fraction": float(keep.mean()),
                 "retained": float(keep[acc].mean()), "waves": [w["nroy_fraction"] for w in res.waves]}
    sp5 = DS.DesignSpace(tuple(DS.DesignVariable(f"x{j}", 0.0, 1.0) for j in range(1, 6)))
    res = E.explore(sp5, lambda pts, f: [{"outputs": {"y": float(np.sin(2 * np.pi * p["x1"]) + p["x2"] ** 2)}}
                                         for p in pts], budget=60, n_initial=60, objectives=[E.Objective("y")],
                    candidates=0)
    out["N3_total"] = res.final["sensitivity"]["indices"]["y"]["total"]
    return out


def part2(cache_root: Path) -> dict:
    raw = yaml.safe_load((ROOT / "examples" / "mbb2d.yaml").read_text(encoding="utf-8"))
    space = DS.DesignSpace((DS.DesignVariable("constraints.0.upper", 0.25, 0.6),
                           DS.DesignVariable("chain.0.rmin", 1.2, 3.5)))
    ev = ConfigEvaluator(raw, RunCache(cache_root), fidelity_overrides={"low": ["run.max_iter=25"], "high": []},
                         source="examples/mbb2d.yaml")
    t0 = time.perf_counter()
    res = E.explore(space, ev, budget=30, high_budget=10, objectives=[E.Objective("volume")],
                    requirements=[HM.Requirement("objective", upper=300.0)], candidates=3, batch=4, seed=0)
    wall = time.perf_counter() - t0
    rows = []
    for e in res.evaluations:
        rows.append({"fidelity": e.fidelity, "role": e.role, "wave": e.wave, **e.values, **e.outputs,
                     "status": e.status, "run_status": e.note.split("run status: ")[-1]})
    fin = res.final
    return {"wall_seconds": wall, "stats": ev.stats, "waves": [{k: w[k] for k in ("wave", "nroy_fraction", "nroy_box")}
                                                               for w in res.waves],
            "region": fin["region"], "bridge": fin["bridge"], "candidates": fin["candidates"],
            "best_verified": fin.get("best_verified"), "sensitivity": fin.get("sensitivity"), "evaluations": rows}


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("kesif.json")
    rec = {"created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "part1_registered": part1()}
    with tempfile.TemporaryDirectory() as tmp:
        rec["part2_mbb_demonstration"] = part2(Path(tmp) / "cache")
    out_path.write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else repr(o))
                        + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
