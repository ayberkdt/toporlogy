"""Fingerprint of the STL / PLY / OBJ export, written with the code BEFORE the STEP writer
(docs/olcumler/step_cikti_onkayit.md, ST0).

    python tests/toporlogy/_st_fingerprint.py <git short sha>     # writes baseline/st_fingerprint_<sha>.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE)]

from toporlogy import Domain  # noqa: E402
from toporlogy.post import CylinderPrimitive, Cut, element_fraction, export_result, finalize  # noqa: E402


def parts() -> dict:
    """Two finished parts: a sphere (16³, R 5.5) and a tube with an exact coaxial hole (14 × 14 × 10)."""
    d = Domain((16, 16, 16), h=1.0)
    c, R = np.array([8.0, 8.0, 8.0]), 5.5
    sphere = finalize(d, element_fraction(d, lambda X: np.linalg.norm(X - c, axis=1) - R))
    d2 = Domain((14, 14, 10), h=1.0)
    c2 = np.array([7.0, 7.0, 5.0])
    outer, inner = CylinderPrimitive(c2, (0, 0, 1), 5.5), CylinderPrimitive(c2, (0, 0, 1), 2.5)
    solid = lambda X: np.maximum(np.maximum(outer.sdf(X), -inner.sdf(X)), np.abs(X[:, 2] - 5.0) - 3.0)  # noqa: E731
    tube = finalize(d2, element_fraction(d2, solid), preserve=[Cut(inner, name="hole")])
    return {"sphere": sphere, "tube": tube}


def export_print(res, formats=("stl", "ply", "obj")) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = export_result(res, tmp, "part", formats, print_stock=False)
        return {f: hashlib.sha256(Path(out[f]).read_bytes()).hexdigest() for f in formats}


def main(sha: str) -> None:
    data = {name: export_print(res) for name, res in parts().items()}
    path = HERE / "baseline" / f"st_fingerprint_{sha}.json"
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(path, json.dumps(data, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
