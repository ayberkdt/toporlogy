"""STEP output as a faceted B-rep (docs/olcumler/step_cikti_onkayit.md, ST0-ST9).

ST4, ST5 and the OpenCASCADE half of ST9 read the files with gmsh in a separate interpreter: set
``TOPORLOGY_STEP_READER`` to a Python that imports gmsh (they are skipped without it).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from toporlogy.configuration.registry import BuildContext
from toporlogy.post import export_result, write_step
from toporlogy.post.export import voxel_surface
from toporlogy.post.mesh import area, enclosed_volume

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
READER = os.environ.get("TOPORLOGY_STEP_READER")
needs_reader = pytest.mark.skipif(not READER, reason="TOPORLOGY_STEP_READER (a Python with gmsh) not set")


# ---------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def finished() -> dict:
    import _st_fingerprint as fp
    return fp.parts()


def _holed_block() -> tuple[np.ndarray, np.ndarray]:
    m = np.ones((5, 5, 2), bool)
    m[2, 2, :] = False
    return voxel_surface(m, h=1.0)


def _two_cubes() -> tuple[np.ndarray, np.ndarray]:
    m = np.zeros((5, 2, 2), bool)
    m[0:2] = True
    m[3:5] = True
    return voxel_surface(m, h=1.0)


def _merged(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Vu, inv = np.unique(V, axis=0, return_inverse=True)
    return Vu, inv.ravel()[F]


# ---------------------------------------------------------------------------------------------- own parser
_LINE = re.compile(r"^#(\d+)=(.*);$")


def parse(path: str | Path) -> dict:
    """Entities of a STEP file written by write_step: {id: (type, body)}, with structural checks (ST1)."""
    text = Path(path).read_text(encoding="ascii")
    assert text.startswith("ISO-10303-21;\nHEADER;\n") and text.endswith("ENDSEC;\nEND-ISO-10303-21;\n")
    data = text.split("\nDATA;\n", 1)[1].rsplit("ENDSEC;\n", 1)[0].splitlines()
    ent: dict[int, tuple[str, str]] = {}
    for ln in data:
        m = _LINE.match(ln)
        assert m, ln
        i = int(m.group(1))
        assert i not in ent
        body = m.group(2)
        ent[i] = (body.split("(", 1)[0] if not body.startswith("(") else "COMPLEX", body)
    assert sorted(ent) == list(range(1, len(ent) + 1))
    for _, body in ent.values():
        for r in re.findall(r"#(\d+)", body):
            assert int(r) in ent
    return ent


def _refs(body: str) -> list[int]:
    return [int(r) for r in re.findall(r"#(\d+)", body)]


def _reals(body: str) -> list[float]:
    tup = re.search(r"\(([^()]*)\)\)$", body)
    assert tup is not None, body
    return [float(v) for v in tup.group(1).split(",")]


def geometry(ent: dict) -> dict:
    """Points, and per brep its faces as (plane point, plane normal, [loops of point ids], [is outer])."""
    pts = {i: np.array(_reals(b)) for i, (t, b) in ent.items() if t == "CARTESIAN_POINT"}
    dirs = {i: np.array(_reals(b)) for i, (t, b) in ent.items() if t == "DIRECTION"}
    breps = []
    for i, (t, b) in ent.items():
        if t != "FACETED_BREP":
            continue
        (sh,) = _refs(b)
        faces = []
        for f in _refs(ent[sh][1]):
            tf, bf = ent[f]
            assert tf == "FACE_SURFACE" and bf.endswith(",.T.)")
            *bounds, pl = _refs(bf)
            (ax,) = _refs(ent[pl][1])
            p0, d0 = _refs(ent[ax][1])
            loops, outer = [], []
            for bd in bounds:
                tb, bb = ent[bd]
                assert bb.endswith(",.T.)")
                (lp,) = _refs(bb)
                loops.append(_refs(ent[lp][1]))
                outer.append(tb == "FACE_OUTER_BOUND")
            faces.append((pts[p0], dirs[d0], loops, outer))
        breps.append(faces)
    return {"points": pts, "breps": breps}


def _signed_area(P: np.ndarray, n: np.ndarray) -> float:
    return float(0.5 * n @ np.cross(P, np.roll(P, -1, axis=0)).sum(0))


def check_written(path: str | Path, V: np.ndarray, F: np.ndarray) -> dict:
    """ST1-ST3 for one file against the surface (V, F) it was written from; returns counts."""
    Vu, Fu = _merged(V, F)
    g = geometry(parse(path))
    ids = sorted(g["points"])
    coords = np.array([g["points"][i] for i in ids])
    # ST2 a: the written points are the merged vertices, bit for bit (plus the placement origin)
    origin = coords[0]
    assert np.array_equal(origin, [0.0, 0.0, 0.0])
    assert np.array_equal(np.unique(coords[1:], axis=0), Vu)
    diag = float(np.linalg.norm(Vu.max(0) - Vu.min(0)))
    total_area, vol, faces, holes, plane_err = 0.0, 0.0, 0, 0, 0.0
    directed: dict[tuple[int, int], int] = {}
    for faces_b in g["breps"]:
        for p0, n, loops, outer in faces_b:
            faces += 1
            assert outer[0] and not any(outer[1:])
            holes += len(loops) - 1
            assert abs(np.linalg.norm(n) - 1.0) <= 1e-15 * 4
            a_face = 0.0
            for k, lp in enumerate(loops):
                Q = np.array([g["points"][i] for i in lp])
                plane_err = max(plane_err, float(np.abs((Q - p0) @ n).max()))
                a = _signed_area(Q, n)
                assert (a > 0) == (k == 0)
                a_face += a
                for x, y in zip(lp, lp[1:] + lp[:1], strict=True):
                    directed[(x, y)] = directed.get((x, y), 0) + 1
            total_area += a_face
            vol += float(n @ p0) * a_face / 3.0
    # ST3: every loop edge once in each direction
    assert all(c == 1 for c in directed.values())
    assert all((y, x) in directed for (x, y) in directed)
    # ST2 b, c, d
    a_ref, v_ref = area(Vu, Fu), enclosed_volume(Vu, Fu)
    assert abs(total_area / a_ref - 1.0) <= 1e-10, (total_area, a_ref)
    assert abs(vol / v_ref - 1.0) <= 1e-10, (vol, v_ref)
    assert plane_err <= 1e-9 * diag, plane_err
    return {"faces": faces, "holes": holes, "breps": len(g["breps"]), "triangles": len(Fu),
            "area_rel": total_area / a_ref - 1.0, "volume_rel": vol / v_ref - 1.0, "plane_err": plane_err}


def occ(*paths: str | Path) -> list[dict]:
    out = subprocess.run([str(READER), str(HERE / "_step_occ_reader.py"), *map(str, paths)], capture_output=True,
                         text=True, timeout=600, check=True)
    return [json.loads(ln) for ln in out.stdout.splitlines() if ln.startswith("{")]


# ---------------------------------------------------------------------------------------------- ST0
def test_st0_stl_ply_obj_export_unchanged(finished: dict, tmp_path: Path) -> None:
    import _st_fingerprint as fp
    ref = json.loads((HERE / "baseline" / "st_fingerprint_1c10ea2.json").read_text(encoding="utf-8"))
    got = {name: fp.export_print(res) for name, res in finished.items()}
    assert got == ref


# ---------------------------------------------------------------------------------------------- ST1-ST3
@pytest.mark.parametrize("case", ["sphere", "tube", "holed_block", "two_cubes"])
def test_st1_st3_structure_round_trip_and_closure(case: str, finished: dict, tmp_path: Path) -> None:
    V, F = (finished[case].V, finished[case].F) if case in finished else (_holed_block() if case == "holed_block"
                                                                          else _two_cubes())
    p = write_step(tmp_path / f"{case}.step", V, F, "mm")
    rep = check_written(p, V, F)
    print(case, rep)


# ---------------------------------------------------------------------------------------------- ST4
@needs_reader
@pytest.mark.parametrize("case", ["sphere", "tube", "holed_block", "two_cubes"])
def test_st4_opencascade_reads_the_solid(case: str, finished: dict, tmp_path: Path) -> None:
    V, F = (finished[case].V, finished[case].F) if case in finished else (_holed_block() if case == "holed_block"
                                                                          else _two_cubes())
    p = write_step(tmp_path / f"{case}.step", V, F, "mm")
    rep = check_written(p, V, F)
    Vu, Fu = _merged(V, F)
    (r,) = occ(p)
    print(case, rep, r)
    n_body = 2 if case == "two_cubes" else 1
    assert len(r["volumes"]) == n_body
    assert r["surfaces"] == rep["faces"]
    assert sum(v["faces"] for v in r["volumes"]) == rep["faces"]
    v_occ = sum(v["mass"] for v in r["volumes"])
    assert abs(v_occ / enclosed_volume(Vu, Fu) - 1.0) <= 1e-9
    diag = float(np.linalg.norm(Vu.max(0) - Vu.min(0)))
    bb = np.array(r["bbox"])
    assert np.abs(bb - np.concatenate([Vu.min(0), Vu.max(0)])).max() <= 1e-5 * diag


# ---------------------------------------------------------------------------------------------- ST5
@needs_reader
def test_st5_length_unit(tmp_path: Path) -> None:
    V, F = _holed_block()
    paths = [write_step(tmp_path / f"b_{u}.step", V, F, u) for u in ("mm", "cm", "m")]
    mm, cm, m = (r["volumes"][0]["mass"] for r in occ(*paths))
    print({"mm": mm, "cm": cm, "m": m})
    assert abs(cm / mm / 1e3 - 1.0) <= 1e-9
    assert abs(m / mm / 1e9 - 1.0) <= 1e-9


# ---------------------------------------------------------------------------------------------- ST6
def test_st6_coplanar_triangles_merge(tmp_path: Path) -> None:
    V, F = _holed_block()
    rep = check_written(write_step(tmp_path / "b.step", V, F), V, F)
    assert (rep["faces"], rep["holes"], rep["breps"]) == (10, 2, 1)
    ent = parse(tmp_path / "b.step")
    with_hole = [b for t, b in ent.values() if t == "FACE_SURFACE" and len(_refs(b)) == 3]
    assert len(with_hole) == 2
    V2, F2 = _two_cubes()
    rep2 = check_written(write_step(tmp_path / "c.step", V2, F2), V2, F2)
    assert (rep2["faces"], rep2["holes"], rep2["breps"]) == (12, 0, 2)


# ---------------------------------------------------------------------------------------------- ST7
def test_st7_observation_face_counts(finished: dict, tmp_path: Path) -> None:
    """Not a gate: faces vs triangles and file size for the finished parts (recorded in the record)."""
    for name, res in finished.items():
        p = write_step(tmp_path / f"{name}.step", res.V, res.F)
        rep = check_written(p, res.V, res.F)
        print(name, rep["faces"], rep["triangles"], Path(p).stat().st_size)


# ---------------------------------------------------------------------------------------------- ST8
def test_st8_refusals(tmp_path: Path) -> None:
    from toporlogy.configuration.post_steps import export_step
    V, F = _holed_block()
    with pytest.raises(ValueError, match="closed manifold"):
        write_step(tmp_path / "open.step", V, F[1:])
    m = np.zeros((2, 2, 1), bool)
    m[0, 0, 0] = m[1, 1, 0] = True
    Vn, Fn = voxel_surface(m)
    with pytest.raises(ValueError, match="closed manifold"):
        write_step(tmp_path / "nm.step", Vn, Fn)
    c = np.ones((3, 3, 3), bool)
    c[1, 1, 1] = False
    Vc, Fc = voxel_surface(c)
    with pytest.raises(ValueError, match="volume"):
        write_step(tmp_path / "cavity.step", Vc, Fc)
    with pytest.raises(ValueError, match="volume"):
        write_step(tmp_path / "inward.step", V, F[:, ::-1])
    with pytest.raises(ValueError, match="length_unit"):
        write_step(tmp_path / "in.step", V, F, "in")
    Vbad = V.copy()
    Vbad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        write_step(tmp_path / "nan.step", Vbad, F)

    class _Res:
        pass
    r = _Res()
    r.V, r.F, r.roles, r.report = V, F, [], {}
    with pytest.raises(ValueError, match="length_unit"):
        export_result(r, tmp_path, formats=("step",))
    with pytest.raises(ValueError, match="iges"):
        export_result(r, tmp_path, formats=("iges",))
    with pytest.raises(ValueError, match="length unit"):
        export_step(BuildContext(config={}), formats=("stl", "step"))
    with pytest.raises(ValueError, match="iges"):
        export_step(BuildContext(config={}), formats=("iges",))
    with pytest.raises(ValueError, match="length_unit"):
        export_step(BuildContext(config={"units": {"length": "in"}}), formats=("step",))


# ---------------------------------------------------------------------------------------------- ST9
def _export_via_step(ctx: BuildContext, res, folder: Path, **kw) -> dict:
    from toporlogy.configuration.helpers import _post_state
    from toporlogy.configuration.post_steps import export_step
    step = export_step(ctx, **kw)
    _post_state(ctx)["result"] = res
    return step(None, None, folder)


def test_st9_export_step_writes_step(finished: dict, tmp_path: Path) -> None:
    res = finished["tube"]
    out = _export_via_step(BuildContext(config={"units": {"length": "mm", "force": "N"}}), res, tmp_path / "a",
                           formats=("stl", "step"), print_stock=False)
    assert set(out["files"]) == {"stl", "step", "report"}
    check_written(tmp_path / "a" / out["files"]["step"], res.V, res.F)
    out2 = _export_via_step(BuildContext(config={}), res, tmp_path / "b", formats=("step",), length_unit="m",
                            print_stock=False)
    check_written(tmp_path / "b" / out2["files"]["step"], res.V, res.F)
    if READER:
        a, b = occ(tmp_path / "a" / out["files"]["step"], tmp_path / "b" / out2["files"]["step"])
        Vu, Fu = _merged(res.V, res.F)
        v = enclosed_volume(Vu, Fu)
        print(a["volumes"], b["volumes"])
        assert abs(a["volumes"][0]["mass"] / v - 1.0) <= 1e-9
        assert abs(b["volumes"][0]["mass"] / (1e9 * v) - 1.0) <= 1e-9
