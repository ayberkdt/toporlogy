"""Tables of docs/olcumler/kesif_saglamlik.md from the raw records (no number is typed by hand).

usage: python docs/olcumler/kesif_saglamlik_rapor.py

Reads the mutation records (kesif_saglamlik_mutasyon_ilk.json, kesif_saglamlik_mutasyon.json,
kesif_saglamlik_mutasyon_xfailsiz.json) and the coverage records (kesif_saglamlik_kapsama_ilk.json,
kesif_saglamlik_kapsama.json, from ``coverage json``) and the modularity record (kesif_moduler.json, from
kesif_moduler.py), checks every table with datawiz ``tablo.denetle`` and writes
kesif_saglamlik.json (the numbers) and kesif_saglamlik.txt (the Markdown tables and the audit lines). Exit code 1
when a table has an audit error (HATA) or a record is missing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from datawiz import tablo

HERE = Path(__file__).resolve().parent
MUT = {"ilk": "kesif_saglamlik_mutasyon_ilk.json", "son": "kesif_saglamlik_mutasyon.json",
       "xfailsiz": "kesif_saglamlik_mutasyon_xfailsiz.json"}
COV = {"ilk": "kesif_saglamlik_kapsama_ilk.json",
       "son": "kesif_saglamlik_kapsama.json"}


def load(name: str) -> dict | None:
    p = HERE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


STRICT_XFAILS = {e["nodeid"] for e in json.loads((HERE.parent / "vv_kutugu.json").read_text(encoding="utf-8"))["xfail"]}


def kind(m: dict) -> str | None:
    """How a mutant was killed. The first run predates the recorded kind: a strict xfail of the ledger can only be
    FAILED by passing (XPASS(strict)), so its kind is read from the ledger."""
    if not m["killed"]:
        return None
    return m.get("first_failure_kind") or ("xpass-strict" if m["first_failure"] in STRICT_XFAILS else "failure")


def short(nodeid: str | None) -> str:
    return "-" if nodeid is None else nodeid.split("::", 1)[1]


def mutation_table(runs: dict[str, dict]) -> pd.DataFrame:
    latest = list(runs.values())[-1]          # the mutant texts of the newest run (two were adapted to new code)
    rows = []
    for i, m in enumerate(latest["mutants"]):
        row = {"#": m["number"], "Mutant": m["meaning"]}
        for label, rec in runs.items():
            r = rec["mutants"][i]
            assert r["number"] == m["number"]
            mark = {None: "kaldı", "xpass-strict": "XPASS(strict)", "failure": "öldü"}[kind(r)]
            row[f"{label}: sonuç"] = mark
            row[f"{label}: ilk kalan test"] = short(r["first_failure"])
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_table(records: dict[str, dict]) -> pd.DataFrame:
    rows = []
    files = sorted({f for rec in records.values() for f in rec["files"]})
    for f in files:
        row: dict[str, Any] = {"Modül": Path(f).name}
        for label, rec in records.items():
            s = rec["files"].get(f, {}).get("summary")
            row[f"{label}: dal kapsaması (%)"] = None if s is None else round(s["percent_covered"], 1)
            row[f"{label}: kaçan deyim"] = "-" if s is None else s["missing_lines"]
            row[f"{label}: eksik dal"] = "-" if s is None else s["missing_branches"]
        rows.append(row)
    return pd.DataFrame(rows)


def modularity_table(rec: dict) -> pd.DataFrame:
    """Per module: size and the largest McCabe complexity at the base commit and now (``-`` where the module did
    not exist), the longest function now and the functions above the limit."""
    rows = []
    for name, now in rec["now"]["modules"].items():
        was = rec["before"]["modules"].get(name)
        rows.append({"Modül": name,
                     "taban: satır": pd.NA if was is None else was["lines"],
                     "taban: en büyük karmaşıklık": pd.NA if was is None else was["complexity_max"],
                     "şimdi: satır": now["lines"], "şimdi: fonksiyon": now["functions"],
                     "şimdi: en uzun fonksiyon (satır)": now["length_max"],
                     "şimdi: en büyük karmaşıklık": now["complexity_max"],
                     f"şimdi: {rec['limit']}'u aşan": len(now["above_limit"])})
    df = pd.DataFrame(rows)
    for c in df.columns[1:]:
        df[c] = df[c].astype("Int64")
    return df


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    out: dict = {}
    text: list[str] = []
    bad = 0
    runs = {k: v for k, v in ((k, load(n)) for k, n in MUT.items()) if v is not None}
    covs = {k: v for k, v in ((k, load(n)) for k, n in COV.items()) if v is not None}
    if not runs or not covs:
        missing = [n for k, n in MUT.items() if k not in runs] + [n for k, n in COV.items() if k not in covs]
        print("missing records:", missing)
        return 1
    out["mutation"] = {}
    for k, v in runs.items():
        ms = v["mutants"]
        out["mutation"][k] = {"killed": v["killed"], "total": v["total"], "when": v["when"],
                              "deselected": len(v.get("deselected", [])),
                              "xpass_strict_kills": sum(kind(m) == "xpass-strict" for m in ms),
                              "survivors": [m["number"] for m in ms if not m["killed"]]}
    out["coverage"] = {k: {"percent": round(v["totals"]["percent_covered"], 2),
                           "missing_lines": v["totals"]["missing_lines"],
                           "missing_branches": v["totals"]["missing_branches"]} for k, v in covs.items()}
    mod = load("kesif_moduler.json")
    if mod is None:
        print("missing records: ['kesif_moduler.json']")
        return 1
    out["modularity"] = {"base": mod["base"], "limit": mod["limit"], "cycle_before": mod["before"]["cycle"],
                         "cycle_now": mod["now"]["cycle"],
                         "above_limit_before": {k: v["above_limit"] for k, v in mod["before"]["modules"].items()
                                                if v["above_limit"]},
                         "above_limit_now": {k: v["above_limit"] for k, v in mod["now"]["modules"].items()
                                             if v["above_limit"]}}
    tables = (("Mutasyon", mutation_table(runs)), ("Kapsama", coverage_table(covs)),
              ("Modülerlik", modularity_table(mod)))
    for title, df in tables:
        decimals = ({c: 1 for c in df.columns if c.endswith("(%)")}          # counts stay exact (no 2-digit rounding)
                    | {c: 0 for c in df.columns if str(df[c].dtype) == "Int64"}) or None
        findings = tablo.denetle(df, decimals)
        bad += sum("[HATA]" in f for f in findings)          # the gate: 0 HATA; BİLGİ/UYARI are written
        text += [f"## {title}", "", tablo.markdown_tablo(df, ondaliklar=decimals), "",
                 f"datawiz tablo.denetle: {len(findings)} bulgu"]
        text += [f"- {f}" for f in findings] + [""]
    (HERE / "kesif_saglamlik.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (HERE / "kesif_saglamlik.txt").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
