"""Fingerprint of the transient Study responses and of a direct GridSPD solve, written BEFORE the checkpointed march
and the save_for_backward change of fem.grid_spd (docs/olcumler/gecici_checkpoint_onkayit.md, CK0).

    python tests/toporlogy/_ck_fingerprint.py <git short sha>     # writes baseline/ck_fingerprint_<sha>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]

from test_transient_study import dyn_cfg, heat_cfg  # noqa: E402

from toporlogy.configuration.build import build_setup  # noqa: E402
from toporlogy.core.domain import Domain  # noqa: E402
from toporlogy.fem.grid_spd import GridSPD  # noqa: E402
from toporlogy.fem.heat import conduction_matrix, element_nodes  # noqa: E402


def study_print(cfg: dict) -> dict:
    st = build_setup(cfg).study
    x = 0.2 + 0.7 * np.random.default_rng(2).random(st.n_var)
    ev = st.evaluate(x)
    return {"f0": float(ev.f0), "df0": [float(v) for v in ev.df0]}


def grid_spd_print() -> dict:
    d = Domain((8, 5), h=1.0)
    en = element_nodes(d, d.active_elements)
    m = GridSPD(d, conduction_matrix(2), en, d.nn, [0, 1, 2], [0.5, 0.0, -0.25])
    rng = np.random.default_rng(3)
    c = torch.as_tensor(0.5 + rng.random(len(en)), dtype=torch.float64).requires_grad_(True)
    r = torch.as_tensor(rng.standard_normal(d.nn), dtype=torch.float64).requires_grad_(True)
    w = torch.as_tensor(rng.standard_normal(d.nn), dtype=torch.float64)
    J = (m.solve(c, r) * w).sum()
    J.backward()
    return {"J": float(J), "dc": [float(v) for v in c.grad], "dr": [float(v) for v in r.grad]}


def main() -> int:
    sha = sys.argv[1]
    out = {"sha": sha, "heat2d": study_print(heat_cfg(2)), "heat3d": study_print(heat_cfg(3)),
           "dyn2d": study_print(dyn_cfg(2)), "grid_spd": grid_spd_print()}
    p = HERE / "baseline" / f"ck_fingerprint_{sha}.json"
    p.write_text(json.dumps(out, indent=0) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
