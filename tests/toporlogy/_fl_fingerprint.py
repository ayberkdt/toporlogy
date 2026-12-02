"""Fingerprint of the non-linear solid without follower loads, written with the code BEFORE fem.follower was wired
into NonlinearElasticity (docs/olcumler/takipci_yuk_onkayit.md, FL0).

    python tests/toporlogy/_fl_fingerprint.py <git short sha>     # writes baseline/fl_fingerprint_<sha>.json

Run from a checkout of that revision (the script puts its own checkout's ``src`` first on the path).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]

from test_model_epoch import CFG as NONLINEAR_CFG  # noqa: E402

from toporlogy.configuration.build import build_setup  # noqa: E402
from toporlogy.core.domain import Domain  # noqa: E402
from toporlogy.fem.nonlinear import NonlinearElasticity  # noqa: E402


def study_print() -> dict:
    st = build_setup(copy.deepcopy(NONLINEAR_CFG)).study
    x = 0.2 + 0.7 * np.random.default_rng(2).random(st.n_var)
    ev = st.evaluate(x)
    return {"f0": float(ev.f0), "df0": [float(v) for v in ev.df0]}


def physics_print(dim: int, material: str) -> dict:
    shape = (10, 4) if dim == 2 else (5, 2, 2)
    d = Domain(shape, h=1.0)
    X = d.node_coords()
    left = np.flatnonzero(np.isclose(X[:, 0], 0.0))
    fixed = (dim * left[:, None] + np.arange(dim)).ravel()
    ph = NonlinearElasticity(d, fixed, nu=0.3, material=material, load_steps=4)
    tip = np.flatnonzero(np.isclose(X[:, 0], X[:, 0].max()))
    F = np.zeros(d.ndof)
    F[dim * tip + 1] = -0.02 / len(tip)
    rng = np.random.default_rng(5)
    E = 0.5 + 0.5 * rng.random(ph.n_elements)
    U = ph.solve_numpy(E, F)
    G = rng.standard_normal((d.ndof, 1))
    dE = ph.adjoint_gradient(E, U, G)
    return {"U": [float(v) for v in U[:, 0]], "dE": [float(v) for v in dE]}


def main() -> int:
    sha = sys.argv[1]
    out = {"sha": sha, "study": study_print(), "svk2d": physics_print(2, "svk"),
           "neo3d": physics_print(3, "neo_hooke")}
    p = HERE / "baseline" / f"fl_fingerprint_{sha}.json"
    p.write_text(json.dumps(out, indent=0) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
