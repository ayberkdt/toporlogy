"""Fingerprint of the 2-D fibre-angle design, written with the code BEFORE the 3-D orientation block
(docs/olcumler/aci3d_onkayit.md, FA0).

    python tests/toporlogy/_fa_fingerprint.py <git short sha>     # writes baseline/fa_fingerprint_<sha>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE)]

from toporlogy.configuration.build import build_setup  # noqa: E402

EXAMPLES = ("fiber_angle_cantilever2d.yaml", "fiber_matrix_angle_cantilever2d.yaml")


def study_print(name: str) -> dict:
    cfg = yaml.safe_load((ROOT / "examples" / "research" / name).read_text(encoding="utf-8"))
    cfg["domain"]["shape"] = [12, 6]
    st = build_setup(cfg).study
    x = 0.2 + 0.6 * np.random.default_rng(4).random(st.n_var)
    ev = st.evaluate(x)
    return {"f0": float(ev.f0), "df0": [float(v) for v in ev.df0],
            "g": [float(v) for v in np.atleast_1d(ev.g)], "dg": np.asarray(ev.dg, float).ravel().tolist()}


def main() -> int:
    sha = sys.argv[1]
    out = {"sha": sha, **{name: study_print(name) for name in EXAMPLES}}
    p = HERE / "baseline" / f"fa_fingerprint_{sha}.json"
    p.write_text(json.dumps(out, indent=0) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
