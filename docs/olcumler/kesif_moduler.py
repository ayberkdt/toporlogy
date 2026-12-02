"""Modularity measures of the exploration slice, at the base commit and in the working tree.

usage: python docs/olcumler/kesif_moduler.py [BASE]          (BASE defaults to ff61a48)

For every slice module:
* lines, functions (incl. methods) and the public names of ``__all__``;
* cyclomatic complexity of every function [McCabe1976], as reported by ruff's C901 rule with the limit set to 0,
  so that every function is reported;
* function length in lines (``end_lineno - lineno + 1`` of the AST node, decorators excluded);
* imports between slice modules, and whether that graph has a cycle.

Writes kesif_moduler.json and kesif_moduler.txt next to this file. Exit code 1 when a working-tree function has a
complexity above LIMIT or the import graph has a cycle. LIMIT = 10 is the bound usually attributed to McCabe
(1976); kesif_kaynakca.md marks that attribution [H], the paper was not read for this script.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("kesif_moduler")
LIMIT = 10
MODULES = ["optimization/design_space.py", "optimization/history_matching.py", "optimization/surrogate.py",
           "optimization/acquisition.py", "optimization/exploration.py", "execution/exploration_runs.py"]
C901 = re.compile(r":(\d+):\d+: C901 `([^`]+)` is too complex \((\d+) > 0\)")


def complexity(path: Path) -> dict[tuple[int, str], int]:
    proc = subprocess.run([sys.executable, "-m", "ruff", "check", "--isolated", "--select", "C901",  # noqa: S603
                           "--config", "lint.mccabe.max-complexity = 0", "--output-format", "concise", str(path)],
                          capture_output=True, text=True, check=False)
    return {(int(m.group(1)), m.group(2)): int(m.group(3)) for m in C901.finditer(proc.stdout)}


def measure(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    cc = complexity(path)
    funcs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            funcs.append({"name": node.name, "line": node.lineno, "length": node.end_lineno - node.lineno + 1,
                          "complexity": cc.get((node.lineno, node.name), 1)})
    public = next((len(ast.literal_eval(n.value)) for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets)), 0)
    imports = sorted({n.module.split(".")[-1] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
                      and n.module.startswith("toporlogy.")}
                     | {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
                        in ("toporlogy.optimization", "toporlogy.execution") for a in n.names})
    lengths = [f["length"] for f in funcs] or [0]
    ccs = [f["complexity"] for f in funcs] or [0]
    return {"lines": len(text.splitlines()), "functions": len(funcs), "public": public,
            "length_max": max(lengths), "length_median": median(lengths), "complexity_max": max(ccs),
            "complexity_median": median(ccs), "above_limit": sorted((f["name"], f["complexity"]) for f in funcs
                                                                     if f["complexity"] > LIMIT),
            "imports": imports, "functions_detail": funcs}


def has_cycle(graph: dict[str, list[str]]) -> bool:
    state: dict[str, int] = {}

    def visit(n: str) -> bool:
        state[n] = 1
        for m in graph.get(n, []):
            if state.get(m) == 1 or (m not in state and visit(m)):
                return True
        state[n] = 2
        return False

    return any(n not in state and visit(n) for n in graph)


def snapshot(src: Path) -> dict:
    out = {Path(m).stem: measure(src / m) for m in MODULES if (src / m).is_file()}
    names = set(out)
    graph = {k: [i for i in v["imports"] if i in names] for k, v in out.items()}
    return {"modules": out, "graph": graph, "cycle": has_cycle(graph)}


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "ff61a48"
    with tempfile.TemporaryDirectory() as tmp:
        for m in MODULES:
            shown = subprocess.run(["git", "show", f"{base}:src/toporlogy/{m}"], cwd=ROOT,  # noqa: S603,S607
                                   capture_output=True, check=False)
            if shown.returncode == 0:
                (Path(tmp) / m).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / m).write_bytes(shown.stdout)
        before = snapshot(Path(tmp))
    now = snapshot(ROOT / "src" / "toporlogy")
    rec = {"base": base, "limit": LIMIT, "before": before, "now": now}
    OUT.with_suffix(".json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [f"Modularity of the exploration slice: {base} -> working tree (McCabe limit {LIMIT})", ""]
    for label, snap in (("before", before), ("now", now)):
        lines.append(f"{label}: import cycle among slice modules: {'yes' if snap['cycle'] else 'no'}")
        for k, v in snap["modules"].items():
            lines.append(f"  {k:18s} {v['lines']:5d} lines {v['functions']:3d} functions {v['public']:3d} public  "
                         f"length max {v['length_max']:3d} median {v['length_median']:5.1f}  complexity max "
                         f"{v['complexity_max']:2d} median {v['complexity_median']:4.1f}  above {LIMIT}: "
                         f"{v['above_limit'] or '-'}  imports {snap['graph'][k]}")
    OUT.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    bad = now["cycle"] or any(v["above_limit"] for v in now["modules"].values())
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
