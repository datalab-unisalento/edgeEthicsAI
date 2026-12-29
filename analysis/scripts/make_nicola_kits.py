#!/usr/bin/env python3
"""Build the two reviewer kits for the mapping study (paper Sec. 09 todos).

    analysis/kits/kappa-sample/     second-coder sample for Cohen's kappa
        sample-papers.csv             115 sampled core papers (title, year, abstract, ...)
        first-coder-key.csv           the first coder's role and the rule-assigned dimensions
        INSTRUCTIONS.md               what to code and how
        verify-kappa.py               computes Cohen's kappa once the sample is coded
    analysis/kits/screening-495/
        screening-papers.csv          the 495 rule-flagged records with empty screening columns
        INSTRUCTIONS.md               screening protocol and the six criteria

Sources: the coded corpus workbook (All records and Core papers sheets,
analysis/coded/Ethics_ML_Compression_coded_corpus.xlsx, tracked in the
repository) and the cleaned Scopus export (data/processed/scopus-cleaned.csv,
regenerate with analysis/scripts/clean_corpus.py). The workbook flags exactly
495 records with ``Needs abstract screening``, all outside the title pool --
the number quoted in the paper.

Usage:  python3 analysis/scripts/make_nicola_kits.py
"""
import os
import random

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORKBOOK = os.path.join(ROOT, "coded", "Ethics_ML_Compression_coded_corpus.xlsx")
CLEANED = os.path.join(ROOT, "..", "data", "processed", "scopus-cleaned.csv")
KITS = os.path.join(ROOT, "kits")
SEED = 0
N_SAMPLE = 115                       # 14% of the 823-paper core set
META = ["Title", "Year", "Authors", "Source title", "Document Type", "DOI", "EID"]

ROLES = {"R1": "R1 assessment (measures how compression changes an ethical property)",
         "R2": "R2 ethics-aware compression (method with an ethical constraint)",
         "R3": "R3 instrument (compression for an ethical goal)",
         "R4": "R4 attack vector/target",
         "R5": "R5 enabler (privacy by locality, sustainability, access)",
         "R6": "R6 survey/position"}
DIMS = ["Fairness & bias", "Privacy & data protection", "Security & robustness",
        "Safety & harmful content", "Transparency & explainability",
        "Trustworthiness, accountability & governance",
        "Environmental sustainability", "Social impact, access & inclusion"]


def main():
    core = pd.read_excel(WORKBOOK, "Core papers")
    allrec = pd.read_excel(WORKBOOK, "All records")
    clean = pd.read_csv(CLEANED, encoding="utf-8-sig")
    # a few core papers are duplicate titles dropped in cleaning; the raw
    # export still has their abstracts
    raw = pd.read_csv(os.path.join(ROOT, "..", "data", "raw", "scopus-export-2026-11-30.csv"),
                      encoding="utf-8-sig")
    cl = clean.set_index("EID")
    rawi = raw.set_index("EID")

    def record(eid):
        src = cl.loc[eid] if eid in cl.index else rawi.loc[eid]
        return {"Title": src["Title"], "Year": src["Year"], "Authors": src["Authors"],
                "Source title": src["Source title"], "Document Type": src["Document Type"],
                "DOI": src["DOI"], "Abstract": src["Abstract"]}

    os.makedirs(KITS, exist_ok=True)

    # ---------------------------------------------------------- kappa kit
    kdir = os.path.join(KITS, "kappa-sample")
    os.makedirs(kdir, exist_ok=True)
    rng = random.Random(SEED)
    sample = sorted(rng.sample(range(len(core)), N_SAMPLE))
    core_s = core.iloc[sample]
    auto = allrec.set_index("EID")
    rows = []
    for _, r in core_s.iterrows():
        rows.append({"EID": r["EID"], **record(r["EID"])})
    sample_df = pd.DataFrame(rows)
    sample_df.to_csv(os.path.join(kdir, "sample-papers.csv"), index=False, encoding="utf-8-sig")

    key = []
    for _, r in core_s.iterrows():
        a = auto.loc[r["EID"]]
        key.append({
            "EID": r["EID"],
            "role": r["Role code"],
            **{f"dim:{d}": int(a[f"Auto dim: {d}"] == 1) for d in DIMS}})
    pd.DataFrame(key).to_csv(os.path.join(kdir, "first-coder-key.csv"),
                             index=False, encoding="utf-8-sig")
    print(f"kappa kit: {len(sample_df)} papers (of {len(core)} core), roles "
          f"{core_s['Role code'].value_counts().to_dict()}")

    # ------------------------------------------------------ screening kit
    sdir = os.path.join(KITS, "screening-495")
    os.makedirs(sdir, exist_ok=True)
    todo = allrec[allrec["Needs abstract screening"] == 1]
    assert len(todo) == 495, len(todo)
    srows = []
    for _, r in todo.iterrows():
        srows.append({**record(r["EID"]), "EID": r["EID"],
                      "include": "", "reason": "", "dimension": "", "role": "", "notes": ""})
    pd.DataFrame(srows).to_csv(os.path.join(sdir, "screening-papers.csv"),
                               index=False, encoding="utf-8-sig")
    print(f"screening kit: {len(srows)} records flagged for abstract screening")


if __name__ == "__main__":
    main()
