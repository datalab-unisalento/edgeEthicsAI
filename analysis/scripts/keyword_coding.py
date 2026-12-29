#!/usr/bin/env python3
"""Interim keyword-rule coding of the cleaned Scopus export, for the bubble plots.

This is NOT the manual coding of the 823-paper core set (role facet: title screening by
one coder). It applies the rules below to the cleaned export so that the dimension x role
and dimension x deployment plots can be drawn now. Rule-based facets have known false
positives (see analysis/scopus-mapping-analysis.md, "Limitations"); the output is labelled
as such wherever it is used.

Selection (in scope): a compression term AND an ethics term in the title, or a compression
term in the title/abstract and an ethics term in the title or author keywords.
Dimensions (multi-label): matched on title + author keywords.
Role (one label): first matching rule in the order R6, R4, R5, R2, R1, R3, matched on
title + abstract; records matching no rule are reported as unclassified and not plotted.
Deployment (multi-label): matched on title + abstract; "Not specified" when none matches.

Input : data/processed/scopus-cleaned.csv   (run analysis/scripts/clean_corpus.py first)
Output: analysis/coded/keyword-coded.csv    (id, dimension, role, deployment, coding)

Usage: python3 -I analysis/scripts/keyword_coding.py
"""
import csv
import os
import re
import sys

csv.field_size_limit(10**9)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
IN = os.path.join(ROOT, "data", "processed", "scopus-cleaned.csv")
OUT = os.path.join(ROOT, "analysis", "coded", "keyword-coded.csv")

COMPRESSION = r"\b(prun\w*|quantiz\w*|quantis\w*|distill\w*|compress\w*|tinyml|binarized|low-bit|int8|int4|sparsif\w*|model compression)"
ETHICS = (r"\b(fair\w*|bias\w*|privacy|private|explainab\w*|interpretab\w*|xai|robust\w*|attack\w*|"
          r"safety|toxic\w*|trustworth\w*|accountab\w*|governance|sustainab\w*|green|ethic\w*|"
          r"responsib\w*|inclusi\w*|democrat\w*|unlearn\w*|adversarial|backdoor\w*|poison\w*|membership inference)")

DIMENSIONS = {
    "Fairness & bias": r"\b(fair\w*|bias\w*|disparit\w*|discriminat\w*|demographic\w*)",
    "Privacy & data protection": r"\b(privacy|private|differential\w*|membership inference|unlearn\w*|federated|data protection|leakage)",
    "Security & robustness": r"\b(adversarial|attack\w*|robust\w*|backdoor\w*|poison\w*|watermark\w*|security|trojan\w*|model extraction|model theft)",
    "Safety & harmful content": r"\b(safety|toxic\w*|harmful|hallucinat\w*|alignment|jailbreak\w*)",
    "Transparency & explainability": r"\b(explainab\w*|explanation\w*|interpretab\w*|xai|saliency|transparen\w*|attribution\w*)",
    "Trustworthiness & governance": r"\b(trust\w*|accountab\w*|governance|responsib\w*|regulat\w*|ai act|ethic\w*|audit\w*)",
    "Environmental sustainability": r"\b(energy|green|carbon|sustainab\w*|emission\w*|power consumption)",
    "Social impact & inclusion": r"\b(social|inclusi\w*|access\w*|low-resource|democrat\w*|digital divide)",
}
ROLE_RULES = [
    ("R6", r"\b(survey|review|position paper|perspective|roadmap|systematic literature|mapping study|overview|agenda)"),
    ("R4", r"\b(attack\w*|backdoor\w*|poison\w*|model extraction|model theft|membership inference|adversarial)"),
    ("R5", r"\b(green|energy-efficient|carbon|sustainab\w*|privacy-preserving|on-device|low-resource|democrat\w*|access\w*)"),
    ("R2", r"\b(fair\w*-aware|aware\w*|constrain\w*|regulari\w*|differentially private|fairness-aware|robustness-aware|debias\w*)"),
    ("R1", r"\b(bias\w*|fair\w*|privacy|explainab\w*|robust\w*|trust\w*|safety|toxic\w*|evaluat\w*|assess\w*|audit\w*|measur\w*|impact\w*|effect\w*)"),
    ("R3", r"\b(fair\w*|privacy|explain\w*|robust\w*|debias\w*|ethic\w*)"),
]
DEPLOYMENTS = {
    "Microcontrollers / TinyML": r"\b(tinyml|microcontroller\w*|\bmcus?\b|tiny ml|tinyml)",
    "Mobile & wearable": r"\b(mobile|smartphone\w*|wearable\w*|on-device|android)",
    "Edge / IoT / embedded": r"\b(edge|iot|internet of things|embedded|fog computing)",
    "Cloud / server": r"\b(cloud|data ?center\w*|server\w*)",
}
DEPLOY_ORDER = ["Microcontrollers / TinyML", "Mobile & wearable", "Edge / IoT / embedded", "Cloud / server"]


def has(pattern, text):
    return re.search(pattern, text, flags=re.I) is not None


def code_record(r):
    title = r["Title"] or ""
    abstract = r["Abstract"] or ""
    kw = r["Author Keywords"] or ""
    ta = f"{title} {abstract}"
    tk = f"{title} {kw}"
    in_scope = (has(COMPRESSION, title) and has(ETHICS, title)) or \
               (has(COMPRESSION, ta) and (has(ETHICS, title) or has(ETHICS, kw)))
    if not in_scope:
        return None
    dims = [d for d, p in DIMENSIONS.items() if has(p, tk)]
    role = next((code for code, p in ROLE_RULES if has(p, ta)), None)
    deps = [d for d in DEPLOY_ORDER if has(DEPLOYMENTS[d], ta)]
    return {"dims": dims, "role": role, "deps": deps or ["Not specified"]}


def main():
    if not os.path.exists(IN):
        sys.exit(f"missing {IN}: run analysis/scripts/clean_corpus.py first")
    with open(IN, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    coded, unclassified, dropped_no_dim = [], 0, 0
    for i, r in enumerate(rows):
        c = code_record(r)
        if c is None:
            continue
        if not c["dims"]:
            dropped_no_dim += 1
            continue
        if c["role"] is None:
            unclassified += 1
            continue
        coded.append({"id": r["EID"] or str(i), "dimension": ";".join(c["dims"]),
                      "role": c["role"], "deployment": ";".join(c["deps"]), "coding": "keyword-rules"})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "dimension", "role", "deployment", "coding"])
        w.writeheader()
        w.writerows(coded)
    print(f"in scope & coded: {len(coded)} | no dimension rule: {dropped_no_dim} | "
          f"no role rule: {unclassified} | wrote {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
