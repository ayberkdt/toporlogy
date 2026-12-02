"""Independent STEP read with OpenCASCADE through gmsh, in its own interpreter (docs/olcumler/step_cikti_onkayit.md,
ST4-ST5). Imports only gmsh and json, so it runs in a separate environment that has gmsh:

    <python with gmsh> tests/toporlogy/_step_occ_reader.py file.step [file2.step ...]

Prints one JSON object per file: {"path", "volumes": [{"tag", "mass", "faces"}], "surfaces", "bbox"}. OpenCASCADE
converts the file's length unit to millimetres on import (its default target unit).
"""
from __future__ import annotations

import json
import sys


def read(path: str) -> dict:
    import gmsh
    gmsh.initialize(["-noenv"], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("step")
        gmsh.model.occ.importShapes(path)
        gmsh.model.occ.synchronize()
        vols = []
        for _, tag in gmsh.model.getEntities(3):
            faces = gmsh.model.getBoundary([(3, tag)], oriented=False)
            vols.append({"tag": int(tag), "mass": float(gmsh.model.occ.getMass(3, tag)), "faces": len(faces)})
        return {"path": path, "volumes": vols, "surfaces": len(gmsh.model.getEntities(2)),
                "bbox": [float(v) for v in gmsh.model.getBoundingBox(-1, -1)]}
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(read(p)))
