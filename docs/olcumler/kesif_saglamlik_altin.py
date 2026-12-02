"""Golden outputs of the exploration slice, to show that a refactoring changes no number.

usage: PYTHONPATH=src python golden.py out.json
Runs deterministic cases (fixed seeds) through the public API and writes every number. Import paths are looked up
in both the old and the new layout, so the same script runs before and after the move.
"""
import importlib
import json
import sys

import numpy as np


def find(name):
    for mod in ("toporlogy.optimization.design_space", "toporlogy.optimization.history_matching",
                "toporlogy.optimization.exploration"):
        try:
            m = importlib.import_module(mod)
        except ImportError:
            continue
        if hasattr(m, name) and getattr(m, name).__module__ == mod:
            return getattr(m, name)
    raise LookupError(name)


from toporlogy.optimization import acquisition as acq  # noqa: E402
from toporlogy.optimization.surrogate import CoKriging, GaussianProcess  # noqa: E402

DesignVariable, DesignSpace = find("DesignVariable"), find("DesignSpace")
Requirement, Objective, explore = find("Requirement"), find("Objective"), find("explore")
implausibility, select_diverse = find("implausibility"), find("select_diverse")


def branin(x1, x2):
    return (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


SP = DesignSpace((DesignVariable("x1", -5, 10), DesignVariable("x2", 0, 15)))


def ev(points, fidelity):
    shift = 0.0 if fidelity == "high" else 3.0
    return [{"outputs": {"f": float(branin(p["x1"], p["x2"])) + shift, "g": p["x1"] + p["x2"]}} for p in points]


def failing(points, fidelity):
    out = []
    for p in points:
        if p["x1"] > 6:
            out.append({"status": "failed", "note": "diverged"})
        else:
            out.append({"outputs": {"f": float(branin(p["x1"], p["x2"]))}})
    return out


def two_obj(points, fidelity):
    return [{"outputs": {"a": (p["x1"] + 5) / 15, "b": 1 - ((p["x1"] + 5) / 15) ** 0.5 + 0.1 * p["x2"] / 15}}
            for p in points]


def summarise(res):
    return {"evaluations": [[e.fidelity, e.role, e.wave, e.status, *e.unit.tolist(),
                             *[e.outputs[k] for k in sorted(e.outputs)]] for e in res.evaluations],
            "waves": res.waves, "final": res.final}


def main():
    rec = {}
    X = SP.values(SP.maximin_lhs(20, 4))
    y = branin(X[:, 0], X[:, 1])
    gp = GaussianProcess.fit(X, y, [[-5, 10], [0, 15]], seed=1)
    Xt = SP.values(SP.pool(64, 3))
    m, s = gp.predict(Xt)
    rec["gp"] = {"ell": gp.ell.tolist(), "nugget": gp.nugget, "sigma2": gp.sigma2, "mean": m.tolist(),
                 "sd": s.tolist(), "loo": gp.diagnostics().as_dict()}
    gpl = GaussianProcess.fit(X, y, [[-5, 10], [0, 15]], trend="linear", kernel="squared_exponential", seed=2)
    rec["gp_linear_se"] = {"ell": gpl.ell.tolist(), "mean": gpl.predict(Xt)[0].tolist()}
    xl = np.linspace(0, 1, 11).reshape(-1, 1)
    xh = np.array([[0.0], [0.4], [0.6], [1.0]])
    fo = lambda x: (6 * x - 2) ** 2 * np.sin(12 * x - 4)  # noqa: E731
    ck = CoKriging.fit(xl, (0.5 * fo(xl) + 10 * (xl - 0.5) - 5).ravel(), xh, fo(xh).ravel(), [[0, 1]])
    rec["ck"] = {"rho": ck.rho, "pred": [a.tolist() for a in ck.predict(np.linspace(0, 1, 21).reshape(-1, 1))]}
    rec["acq"] = {"logei": acq.log_expected_improvement(np.linspace(-50, 5, 23), 1.3, 0.2).tolist(),
                  "ehvi": acq.expected_hypervolume_improvement([[0.3, 0.4], [0.7, 0.2]], [[0.1, 0.2], [0.05, 0.1]],
                                                               [[0.1, 0.9], [0.5, 0.5], [0.9, 0.1]], [1, 1],
                                                               n=256).tolist()}
    U = SP.pool(256, 9)
    rec["diverse"] = select_diverse(U, 7, 3)
    rec["single"] = summarise(explore(SP, ev, budget=22, objectives=[Objective("f")],
                                      requirements=[Requirement("g", lower=10.0)], candidates=2, seed=5))
    rec["two_fidelity"] = summarise(explore(SP, ev, budget=20, high_budget=7, objectives=[Objective("f")],
                                            requirements=[Requirement("g", lower=8.0, discrepancy=0.5)],
                                            candidates=2, seed=6))
    rec["failing"] = summarise(explore(SP, failing, budget=24, objectives=[Objective("f")], candidates=2, seed=7,
                                       sensitivity=False))
    rec["two_objectives"] = summarise(explore(SP, two_obj, budget=20, objectives=[Objective("a"), Objective("b")],
                                              candidates=3, seed=8, sensitivity=False))
    rec["band"] = summarise(explore(SP, ev, budget=20, requirements=[Requirement("f", lower=5.0, upper=40.0)],
                                    candidates=0, seed=9, sensitivity=False))
    json.dump(rec, open(sys.argv[1], "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else repr(o),
              indent=0)
    print("wrote", sys.argv[1])


main()
