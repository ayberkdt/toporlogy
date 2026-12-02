"""R0 of kesif_saglamlik_onkayit.md: compare two golden-output files of kesif_saglamlik_altin.py.

usage: python kesif_saglamlik_karsilastir.py before.json after.json [report.txt]

Discrete values (strings, booleans, None, integers that are not floats in either file, keys, list lengths) must be
equal; floats within relative 1e-9 plus absolute 1e-12 (|a - b| <= 1e-12 + 1e-9 |a|). Non-finite floats must be
equal. Writes every difference and the largest relative difference; exit code 1 when a difference breaks R0.
"""
import json
import math
import sys
from pathlib import Path

REL, ABS = 1e-9, 1e-12


def walk(a, b, path, out, stats):
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            out.append(f"{path}: keys {sorted(set(a) ^ set(b))} differ")
        for k in a:
            if k in b:
                walk(a[k], b[k], f"{path}.{k}", out, stats)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b, strict=False)):  # a length difference is reported above
            walk(x, y, f"{path}[{i}]", out, stats)
        return
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int,
                                                                                                             float)):
            out.append(f"{path}: {a!r} != {b!r}")
            return
        a, b = float(a), float(b)
        stats["numbers"] += 1
        if not (math.isfinite(a) and math.isfinite(b)):
            if a != b and not (math.isnan(a) and math.isnan(b)):
                out.append(f"{path}: {a!r} != {b!r}")
            return
        d = abs(a - b)
        rel = d / abs(a) if a != 0 else (0.0 if d == 0 else math.inf)
        if d > 0:
            stats["changed"] += 1
            if rel > stats["max_rel"][0]:
                stats["max_rel"] = (rel, path, a, b)
        if d > ABS + REL * abs(a):
            out.append(f"{path}: {a!r} != {b!r} (relative {rel:.3g})")
        return
    stats["discrete"] += 1
    if a != b or type(a) is not type(b):
        out.append(f"{path}: {a!r} != {b!r}")


def main():
    before, after = (json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:3])
    out, stats = [], {"numbers": 0, "changed": 0, "discrete": 0, "max_rel": (0.0, "", None, None)}
    walk(before, after, "$", out, stats)
    rel, path, a, b = stats["max_rel"]
    lines = [f"R0 golden equivalence: {sys.argv[1]} -> {sys.argv[2]}",
             f"tolerance: |a - b| <= {ABS:g} + {REL:g} |a| for floats; discrete values equal",
             f"compared: {stats['numbers']} floats ({stats['changed']} not bit-identical), "
             f"{stats['discrete']} discrete",
             f"largest relative difference: {rel:.3g}" + (f" at {path} ({a!r} -> {b!r})" if path else ""),
             f"differences breaking R0: {len(out)}", *out[:200],
             "R0: " + ("PASS" if not out else "FAIL")]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(text, encoding="utf-8")
    sys.exit(1 if out else 0)


main()
