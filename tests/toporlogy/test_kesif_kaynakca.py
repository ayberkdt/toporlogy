"""D1 of docs/olcumler/kesif_saglamlik_onkayit.md: the bibliography of the exploration slice is complete.

* every ``[Key]`` cited in the docstrings of the six slice modules has an entry ``**[Key]**`` in
  ``docs/olcumler/kesif_kaynakca.md``;
* every DOI and arXiv identifier written in that bibliography is in ``docs/olcumler/kesif_kaynaklar.json`` with a
  record whose title matched (the record file is written by ``docs/olcumler/kesif_kaynaklar.py`` from Crossref and
  arXiv; this test reads it and does not go online);
* every entry carries a level tag [Ö], [K] or [H].
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULES = [ROOT / "src" / "toporlogy" / p for p in (
    "optimization/design_space.py", "optimization/history_matching.py", "optimization/surrogate.py",
    "optimization/acquisition.py", "optimization/exploration.py", "execution/exploration_runs.py")]
BIBLIOGRAPHY = ROOT / "docs" / "olcumler" / "kesif_kaynakca.md"
RECORDS = ROOT / "docs" / "olcumler" / "kesif_kaynaklar.json"
KEY = re.compile(r"\[([A-Z][A-Za-z]+\d{4})\]")
ENTRY = re.compile(r"^- \*\*\[([A-Za-z]+\d{0,4})\]\*\*", re.MULTILINE)
DOI = re.compile(r"https://doi\.org/(\S+)")
ARXIV = re.compile(r"https://arxiv\.org/abs/(\S+)")


def docstrings(path: Path) -> str:
    """Module, class and function docstrings: citations live there, not in comments or strings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef | ast.FunctionDef))]
    return "\n".join(ast.get_docstring(n) or "" for n in nodes)


def entries() -> dict[str, str]:
    """Bibliography entry text by key: from its ``- **[Key]**`` line up to the next entry or heading."""
    text = BIBLIOGRAPHY.read_text(encoding="utf-8")
    marks = [(m.group(1), m.start()) for m in ENTRY.finditer(text)]
    ends = [m.start() for m in re.finditer(r"^(- \*\*\[|## )", text, re.MULTILINE)] + [len(text)]
    out = {}
    for key, start in marks:
        out[key] = text[start:min(e for e in ends if e > start)]
    return out


def cited() -> set[str]:
    return {k for p in MODULES for k in KEY.findall(docstrings(p))}


def test_d1_the_slice_cites_sources() -> None:
    assert len(cited()) >= 20                                        # a guard against a broken pattern


@pytest.mark.parametrize("key", sorted(cited()))
def test_d1_every_cited_key_has_an_entry(key: str) -> None:
    assert key in entries(), f"[{key}] is cited in a slice docstring but missing from {BIBLIOGRAPHY.name}"


def test_d1_every_entry_has_a_level() -> None:
    for key, text in entries().items():
        assert re.search(r"\[(Ö|K|H)\]", text), f"[{key}] has no level tag"


def test_d1_every_doi_and_arxiv_identifier_has_a_matching_record() -> None:
    rec = json.loads(RECORDS.read_text(encoding="utf-8"))
    dois = {r["doi"].lower(): r for r in rec["records"].values()}
    arxiv = {r["arxiv"]: r for r in rec["arxiv"].values()}
    text = BIBLIOGRAPHY.read_text(encoding="utf-8")
    found_doi = [d.rstrip(".,;)").lower() for d in DOI.findall(text)]
    found_arxiv = [a.rstrip(".,;)") for a in ARXIV.findall(text)]
    assert len(found_doi) >= 19 and len(found_arxiv) == 3
    for d in found_doi:
        assert d in dois, f"DOI {d} has no record in {RECORDS.name}"
        assert dois[d]["title_matches"], f"DOI {d}: title did not match"
    for a in found_arxiv:
        assert a in arxiv, f"arXiv {a} has no record in {RECORDS.name}"
        assert arxiv[a]["title_matches"], f"arXiv {a}: title did not match"


def test_d1_every_record_with_a_key_in_the_bibliography_is_the_same_source() -> None:
    """A key and its DOI must belong together: the record stored under a key carries the DOI written in its entry."""
    rec = json.loads(RECORDS.read_text(encoding="utf-8"))
    by_key = {**{k: ("doi", r["doi"].lower()) for k, r in rec["records"].items()},
              **{k: ("arxiv", r["arxiv"]) for k, r in rec["arxiv"].items()}}
    for key, text in entries().items():
        if key not in by_key:
            continue
        kind, ident = by_key[key]
        written = [d.rstrip(".,;)").lower() for d in DOI.findall(text)] if kind == "doi" else \
            [a.rstrip(".,;)") for a in ARXIV.findall(text)]
        assert ident in written, f"[{key}]: the record's {kind} {ident} is not the one in the entry {written}"
