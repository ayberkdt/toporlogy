"""Show that a lint clean-up of scripts changed layout only: the syntax tree of each file before and after is the same.

usage: python docs/olcumler/ast_esdegerlik.py REV FILE [FILE ...] [--out record.txt]

For every FILE, the version at git revision REV is compared with the working tree after normalising two spellings
that mean the same thing in Python:
* ``import a, b`` and ``import a`` + ``import b`` (one Import node per name);
* ``zip(x, y)`` and ``zip(x, y, strict=False)`` (False is the default);
* ``with open(...) as fh: <one statement using fh once>`` and that statement with ``open(...)`` in place of ``fh``
  (same reads and writes; the ``with`` form closes the file at once instead of when it is collected);
* module docstrings that differ only in where their lines break (whitespace runs compared as one space).
Comments and line breaks are not in the tree, so ``# noqa`` comments and split lines compare equal. Every other
difference is printed: each differing top-level statement, before and after. Exit code 1 when a file differs.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class _Replace(ast.NodeTransformer):
    def __init__(self, name: str, by: ast.expr) -> None:
        self.name, self.by = name, by

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return self.by if node.id == self.name else node


class _Normalise(ast.NodeTransformer):
    def visit_With(self, node: ast.With) -> ast.AST:
        self.generic_visit(node)
        if len(node.items) == 1 and len(node.body) == 1:
            item = node.items[0]
            call, var = item.context_expr, item.optional_vars
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "open"
                    and isinstance(var, ast.Name)
                    and sum(isinstance(n, ast.Name) and n.id == var.id for n in ast.walk(node.body[0])) == 1):
                return _Replace(var.id, call).visit(node.body[0])
        return node

    def visit_Import(self, node: ast.Import) -> list[ast.Import]:
        return [ast.Import(names=[a]) for a in node.names]

    def visit_Call(self, node: ast.Call) -> ast.Call:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "zip":
            node.keywords = [k for k in node.keywords if not (
                k.arg == "strict" and isinstance(k.value, ast.Constant) and k.value.value is False)]
        return node


def tree(text: str) -> list[str]:
    t = _Normalise().visit(ast.parse(text))
    doc = t.body[0] if t.body else None
    if isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant) and isinstance(doc.value.value, str):
        doc.value.value = " ".join(doc.value.value.split())
    return [ast.dump(s) for s in t.body]


def main() -> int:
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out, args = args[i + 1], args[:i] + args[i + 2:]
    rev, files = args[0], args[1:]
    head = (f"syntax-tree equivalence, {rev} -> working tree (normalised: one import per name, zip strict=False, "
            "single-use with open, module docstring whitespace)")
    lines, bad = [head], 0
    for f in files:
        old = subprocess.run(["git", "show", f"{rev}:{Path(f).as_posix()}"], cwd=ROOT,  # noqa: S603,S607
                             capture_output=True, text=True, encoding="utf-8", check=True).stdout
        new = (ROOT / f).read_text(encoding="utf-8")
        a, b = tree(old), tree(new)
        if a == b:
            lines.append(f"SAME     {f}  ({len(a)} top-level statements)")
            continue
        bad += 1
        if len(a) != len(b):
            lines.append(f"DIFFERS  {f}  {len(a)} -> {len(b)} top-level statements")
            continue
        diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        lines.append(f"DIFFERS  {f}  in {len(diff)} of {len(a)} top-level statements:")
        for k in diff:
            lines.append(f"  statement {k + 1} before: {a[k][:240]}")
            lines.append(f"  statement {k + 1} after:  {b[k][:240]}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if out:
        Path(out).write_text(text, encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
