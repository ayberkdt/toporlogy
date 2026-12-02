"""Bibliographic check of the sources cited by the exploration slice (docs/olcumler/kesif_kaynakca.md).

usage: python docs/olcumler/kesif_kaynaklar.py [out.json]
For every DOI the Crossref record (https://api.crossref.org/works/<doi>) is fetched and its title, authors,
container, volume, issue, pages and year are written to kesif_kaynaklar.json with the fetch time; for every arXiv
identifier the citation_* tags of https://arxiv.org/abs/<id> give title, authors and dates. A
record that does not exist or whose title does not contain the expected words is reported as a mismatch (exit code
1). Only the record is checked here, not what the paper says. Both URLs are fixed https addresses (noqa S310).
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# key: (doi, words that must appear in the title, lower case)
SOURCES = {
    "Jones1998": ("10.1023/A:1008306431147", ["efficient global optimization"]),
    "Schonlau1998": ("10.1214/lnms/1215456182", ["global versus local search"]),
    "Dubrule1983": ("10.1007/BF01033232", ["cross validation", "kriging"]),
    "Harville1977": ("10.1080/01621459.1977.10480998", ["maximum likelihood", "variance component"]),
    "Roustant2012": ("10.18637/jss.v051.i01", ["dicekriging"]),
    "KennedyOHagan2000": ("10.1093/biomet/87.1.1", ["complex computer code", "fast approximations"]),
    "LeGratietGarnier2014": ("10.1615/Int.J.UncertaintyQuantification.2014006914", ["recursive co-kriging"]),
    "Loeppky2009": ("10.1198/TECH.2009.08040", ["sample size", "computer experiment"]),
    "Pukelsheim1994": ("10.1080/00031305.1994.10476030", ["three sigma rule"]),
    "Vernon2010": ("10.1214/10-BA524", ["galaxy formation"]),
    "Emmerich2006": ("10.1109/TEVC.2005.859463", ["gaussian random field metamodels"]),
    "Ginsbourger2010": ("10.1007/978-3-642-10701-6_6", ["kriging is well-suited to parallelize optimization"]),
    "MorrisMitchell1995": ("10.1016/0378-3758(94)00035-T", ["exploratory designs"]),
    "Saltelli2010": ("10.1016/j.cpc.2009.09.018", ["variance based sensitivity analysis"]),
    "ZitzlerThiele1999": ("10.1109/4235.797969", ["multiobjective evolutionary algorithms"]),
    "Forrester2008": ("10.1002/9780470770801", ["engineering design via surrogate modelling"]),
    "Morris1993": ("10.1080/00401706.1993.10485320", ["bayesian design and analysis of computer experiments"]),
    "Stein1999": ("10.1007/978-1-4612-1494-6", ["interpolation of spatial data"]),
    "Craig1996": ("10.1093/oso/9780198523567.003.0004", ["matching hydrocarbon reservoir history"]),
    "McCabe1976": ("10.1109/TSE.1976.233837", ["complexity measure"]),
}
# key: (arXiv identifier, words that must appear in the title, lower case)
ARXIV = {
    "Ament2023": ("2310.20708v2", ["unexpected improvements to expected improvement"]),
    "LeGratiet2013": ("1210.0686v3", ["recursive co-kriging"]),
    "GramacyLee2011": ("1004.4027", ["optimization under unknown constraints"]),
}
ARXIV_PAGE = "https://arxiv.org/abs/"


def fetch(doi: str) -> dict:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/:()")
    req = urllib.request.Request(url, headers={"User-Agent": "toporlogy-bibliography-check"})
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
        return json.load(r)["message"]


def text(parts: list[str]) -> str:
    """Crossref strings may carry JATS/HTML markup (e.g. <b>DiceKriging</b>): tags removed, spaces collapsed."""
    return " ".join(re.sub(r"<[^>]+>", "", " ".join(parts)).split())


def summary(m: dict) -> dict:
    authors = [f"{a.get('family', a.get('name', '?'))}, {a.get('given', '')}".strip(", ") for a in m.get("author", [])]
    editors = [f"{a.get('family', '?')}, {a.get('given', '')}".strip(", ") for a in m.get("editor", [])]
    date = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts", [[None]])
    return {"title": text(m.get("title", [])), "authors": authors, "editors": editors,
            "container": text(m.get("container-title", [])), "volume": m.get("volume"), "issue": m.get("issue"),
            "pages": m.get("page"), "year": date[0][0], "publisher": m.get("publisher"), "type": m.get("type"),
            "isbn": m.get("ISBN")}


def fetch_arxiv(ident: str) -> dict:
    """The citation_* meta tags of the abstract page (the export API answers 403 from here, 2026-12-02)."""
    url = ARXIV_PAGE + urllib.parse.quote(ident)
    req = urllib.request.Request(url, headers={"User-Agent": "toporlogy-bibliography-check"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
        page = r.read().decode("utf-8")
    meta: dict[str, list[str]] = {}
    for name, value in re.findall(r'<meta name="citation_([a-z_]+)" content="([^"]*)"', page):
        meta.setdefault(name, []).append(html.unescape(value))
    if "title" not in meta:
        raise KeyError(ident)
    date = meta.get("date", [""])[0]
    return {"title": " ".join(meta["title"][0].split()), "authors": meta.get("author", []), "date": date,
            "online_date": meta.get("online_date", [None])[0],
            "year": int(date[:4]) if date[:4].isdigit() else None}


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("kesif_kaynaklar.json")
    rec = {"fetched": time.strftime("%Y-%m-%d %H:%M:%S %z"), "source": "https://api.crossref.org/works/<doi>",
           "records": {}}
    bad = 0
    for key, (doi, words) in SOURCES.items():
        try:
            s = summary(fetch(doi))
            ok = all(w in s["title"].lower() for w in words)
        except (urllib.error.URLError, KeyError, ValueError) as e:
            s, ok = {"error": repr(e)}, False
        bad += not ok
        rec["records"][key] = {"doi": doi, "title_matches": ok, **s}
        print(f"{'OK ' if ok else 'BAD'} {key:22s} {s.get('year')} {s.get('title', s.get('error'))[:90]}")
    rec["arxiv_source"] = ARXIV_PAGE + "<id> (citation_* meta tags)"
    rec["arxiv"] = {}
    for key, (ident, words) in ARXIV.items():
        try:
            s = fetch_arxiv(ident)
            ok = all(w in s["title"].lower() for w in words)
        except (urllib.error.URLError, KeyError, ValueError) as e:
            s, ok = {"error": repr(e)}, False
        bad += not ok
        rec["arxiv"][key] = {"arxiv": ident, "title_matches": ok, **s}
        print(f"{'OK ' if ok else 'BAD'} {key:22s} {s.get('year')} {s.get('title', s.get('error'))[:90]}")
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}; {bad} mismatch(es)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
