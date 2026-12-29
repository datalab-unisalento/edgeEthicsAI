#!/usr/bin/env python3
"""Build paper/scopus.bib from the Scopus export for the papers the draft cites.

Each entry is looked up by a unique, lower-case title fragment so that the
bibliographic data come from the export itself, not from memory.
Foundational works that Scopus does not index live in paper/refs.bib.

Usage (from the repository root):
    python3 -I analysis/scripts/make_bib.py
"""
from __future__ import annotations

import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/scopus-export-2026-11-30.csv"
OUT = ROOT / "paper/scopus.bib"

# citation key -> unique title fragment (lower case)
CITED = {
    "iofinova2023bias": "bias in pruned vision models",
    "hong2024decoding": "decoding compressed trust",
    "lin2022fairgrape": "fairgrape",
    "mireshghallah2022dpcompression": "differentially private model compression",
    "wu2022fairprune": "fairprune",
    "zheng2023graphunlearning": "graph unlearning using knowledge distillation",
    "dardini2027quantbackdoor": "quantization-triggered backdoors",
    "porsia2024modeltheft": "model theft attack against a tinyml",
    "xu2024yologreen": "optimizing yolov5 for green ai",
    "an2025privacyhar": "privacy-preserving real-time human activity recognition using on-device small",
    "fourati2026position": "compressed models should be robust and publicly shared",
    "xu2024beyondperplexity": "beyond perplexity: multi-dimensional safety",
    "rath2026quantundoes": "quantization undoes alignment",
    "piano2026smalldangerous": "small but dangerous",
    "dong2025durable": "durable quantization conditioned misalignment",
    "zhang2025bitsprivacy": "bits for privacy",
    "stahl2027memorization": "effect of quantization on memorization",
    "panesar2026ondevice": "on-device is not private",
    "tran2027distilled": "distilled but not private",
    "ali2026unlearning4bit": "targeted unlearning in 4-bit",
    "zhang2026forget": "forget by uncertainty",
    "abitante2026quantrobust": "quantization-robust llm unlearning",
    "marcuzzi2026quantbias": "how quantization shapes bias",
    "rath2026pruningbias": "weight pruning amplifies bias",
    "manduru2026vacuous": "vacuous neutrality",
    "arjonaginer2026sovereignty": "small language models for digital sovereignty",
    "denecke2026slmhealth": "ethical implications of small language models",
    "hutiri2023tiny": "tiny, always-on, and fragile",
    "eilam2023sustainability": "towards a methodology and framework for ai sustainability metrics",
    "sulaima2026resource": "ethical, societal, and sustainability dimensions of resource-efficient",
    "prakash2023tinyml": "is tinyml sustainable",
    "belcastro2025greenfair": "advancing green and fair ai",
    "lin2026slmtrust": "benchmarking trustworthiness of slms",
    "tank2026faircompression": "fair compression benchmarking, calibration-aware",
    "mohammadshahi2022compressedmt": "what do compressed multilingual machine translation",
    "tran2022pruning": "pruning has a disparate impact on model accuracy",
    "bahri2026explanation": "explanation retention under quantization",
    "sanjaya2026quantxai": "quantization effects on explainability in indonesian",
}

csv.field_size_limit(10**9)

TEX_ESCAPE = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_"}


def esc(s: str) -> str:
    return "".join(TEX_ESCAPE.get(ch, ch) for ch in s.strip())


def authors(full: str, short: str) -> str:
    # "Author full names" looks like "Iofinova, Eugenia (5720...); Peste, Alexandra (...)"
    src = full or short
    names = []
    for part in src.split(";"):
        part = part.split("(")[0].strip()
        if part:
            names.append(part)
    return " and ".join(names)


def entry(key: str, r: dict) -> str:
    dtype = r["Document Type"]
    kind = {"Article": "article", "Review": "article", "Book chapter": "incollection"}.get(dtype, "inproceedings")
    venue_field = {"article": "journal", "incollection": "booktitle", "inproceedings": "booktitle"}[kind]
    fields = [
        ("author", authors(r["Author full names"], r["Authors"])),
        ("title", "{" + r["Title"].strip() + "}"),
        (venue_field, r["Source title"]),
        ("year", r["Year"]),
        ("volume", r["Volume"]),
        ("number", r["Issue"]),
        ("pages", "--".join(p for p in (r["Page start"], r["Page end"]) if p)),
        ("publisher", r["Publisher"]),
        ("doi", r["DOI"]),
        ("note", "Scopus EID " + r["EID"]),
    ]
    body = ",\n".join(f"  {k} = {{{esc(v) if k not in ('title', 'doi') else v}}}"
                      for k, v in fields if v)
    return f"@{kind}{{{key},\n{body}\n}}\n"


def main() -> None:
    with RAW.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:  # Springer titles carry non-breaking spaces
        for k in ("Title", "Source title", "Authors", "Author full names"):
            r[k] = r[k].replace("\xa0", " ")
    out, missing = [], []
    for key, frag in CITED.items():
        hits = [r for r in rows if frag in r["Title"].lower()]
        if len(hits) != 1:
            missing.append((key, len(hits)))
            continue
        out.append(entry(key, hits[0]))
    OUT.write_text("% Generated by analysis/scripts/make_bib.py from the Scopus export -- do not edit\n\n"
                   + "\n".join(out), encoding="utf-8")
    print(f"wrote {len(out)} entries to {OUT.relative_to(ROOT)}")
    if missing:
        print("not uniquely matched:", missing, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
