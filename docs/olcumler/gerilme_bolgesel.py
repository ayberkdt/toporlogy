"""Experiment E of gerilme_bolgesel_onkayit.md: the stress L-bracket with regional and robust stress constraints.

    python docs/olcumler/gerilme_bolgesel.py          # from the repository root; writes gerilme_bolgesel.json

Four variants of examples/research/stress_lbracket2d.yaml, nothing else changed: A (unchanged), B (regions 4,
stress_level), C (realisations eroded, intermediate, dilated), D (B + C). Measured by the helpers of the slow stress
tests (tests/toporlogy/_lbracket_stress.py, ``measure``), so the definitions are those of the baseline record: the
returned x̄ and its threshold at 0.5, raw solid von Mises over sigma_lim at the element centroid, x̄ > 0.5, outside
the exclusion box. The pre-registered criterion: binary raw peak <= 1.00 and the one-body gate PASS.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "tests" / "toporlogy")]

import _lbracket_stress as B  # noqa: E402

VARIANTS = {"A": {}, "B": {"regions": 4, "clustering": "stress_level"},
            "C": {"realisations": ["eroded", "intermediate", "dilated"]},
            "D": {"regions": 4, "clustering": "stress_level", "realisations": ["eroded", "intermediate", "dilated"]}}


def main() -> int:
    base = yaml.safe_load((REPO / "examples" / "research" / "stress_lbracket2d.yaml").read_text(encoding="utf-8"))
    out = {}
    for name, change in VARIANTS.items():
        raw = copy.deepcopy(base)
        raw["constraints"][0]["response"].update(change)
        t0 = time.perf_counter()
        r = B.measure(raw, f"stress_lbracket2d {name}")
        seconds = time.perf_counter() - t0
        gate = B.gate("aggregated", r["arrays"]["x_grey"])
        binary = r["binary"]["raw_solid_max"]["ratio"]
        out[name] = {
            "change": change, "seconds": round(seconds, 1), "iterations": r["iterations"],
            "state_solves": r["state_solves"], "termination": r["termination"], "feasible_flag": r["feasible_flag"],
            "objective_volume": r["objective"], "optimizer_constraint_values": r["optimizer_constraint_values"],
            "gate": gate["verdict"], "gate_reasons": gate.get("reasons"),
            "grey": {"volume": r["grey"]["volume"], "raw_solid_max": r["grey"]["raw_solid_max"],
                     "compliance_over_solid": r["grey"]["load_path"]["compliance"] / B.solid_compliance("aggregated")},
            "binary": {"volume": r["binary"]["volume"], "raw_solid_max": r["binary"]["raw_solid_max"],
                       "compliance_over_solid":
                           r["binary"]["load_path"]["compliance"] / B.solid_compliance("aggregated"),
                       "integration_point_max": r["binary"]["output_types"]["integration_point_max"]["ratio"]},
            "criterion_met": bool(binary <= 1.00 and gate["verdict"] == "PASS")}
        print(f"{name}: binary peak {binary:.4f}, grey {r['grey']['raw_solid_max']['ratio']:.4f}, volume "
              f"{r['binary']['volume']:.4f}, gate {gate['verdict']}, met {out[name]['criterion_met']}, "
              f"{r['iterations']} it, {seconds:.0f} s", flush=True)
    (REPO / "docs" / "olcumler" / "gerilme_bolgesel.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
