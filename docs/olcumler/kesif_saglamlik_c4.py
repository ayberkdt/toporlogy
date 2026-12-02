"""The C4 scenario of the exploration tests, written out row by row, to compare two versions of the source.

usage: PYTHONPATH=<src> python docs/olcumler/kesif_saglamlik_c4.py out.json

Branin with the cheap version of tests/toporlogy/test_exploration.py (``branin_low`` is read from that file), the
requirement g = x1 + x2 >= 10, budget 30, high_budget 10, 3 candidates, batch 3. Writes every evaluation (fidelity,
role, wave, unit point, f), the bridge rho and the best verified candidate. Run once with the working tree and once
with ``git archive ff61a48 src`` extracted elsewhere; kesif_saglamlik_c4.txt holds the comparison.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from toporlogy.optimization import exploration as E

try:                                       # the working tree
    from toporlogy.optimization.design_space import DesignSpace, DesignVariable
    from toporlogy.optimization.history_matching import Requirement
except ImportError:                        # ff61a48: the three classes lived in exploration
    DesignSpace, DesignVariable, Requirement = E.DesignSpace, E.DesignVariable, E.Requirement  # type: ignore[attr-defined,misc]

ROOT = Path(__file__).resolve().parents[2]


def branin(x1: float, x2: float) -> float:
    return float((x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2
                 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10)


def main() -> int:
    src = (ROOT / "tests" / "toporlogy" / "test_exploration.py").read_text(encoding="utf-8")
    start = src.index("def branin_low")
    scope: dict = {"np": np, "branin": branin}
    exec(src[start:src.index("\n\n\n", start)], scope)  # noqa: S102 -- the test file's own function, verbatim
    space = DesignSpace((DesignVariable("x1", -5, 10), DesignVariable("x2", 0, 15)))

    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        f = branin if fidelity == "high" else scope["branin_low"]
        return [{"outputs": {"f": float(f(p["x1"], p["x2"])), "g": p["x1"] + p["x2"]}} for p in points]

    r = E.explore(space, ev, budget=30, high_budget=10, objectives=[E.Objective("f")],
                  requirements=[Requirement("g", lower=10.0)], candidates=3, batch=3, sensitivity=False)
    rows = [[e.fidelity, e.role, e.wave, *e.unit.tolist(), e.outputs.get("f")] for e in r.evaluations]
    out = {"rows": rows, "best": r.final.get("best_verified"), "bridge": r.final.get("bridge", {}).get("rho")}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=0) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
