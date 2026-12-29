# edgeEthicsAI

Code and data for the paper **"Does It Still Hold After Compression? A Systematic Map of Ethics in Compressed and Edge AI — and a Framework for Deciding When a Compressed Model Is Acceptable"** (Monticchio, Saad, Baldi, Longo — University of Salento).

The paper asks one question: *does a guarantee earned by a full model still hold after compression?* It contributes (1) a systematic map of 823 papers on ethics and model compression, (2) a five-level decision framework for adopting a compressed model, (3) a paired measurement protocol, instantiated in three pilots:

- **Adult pilot** — tabular task, five edge devices (numpy and ONNX Runtime), 2,000-pair confirmation set;
- **CivilComments pilot** — a 110M-parameter pre-trained language model under domain shift (known-fragile compression recipes; the protocol catches the damage);
- **Keyword-spotting case study** — AudioMNIST wake-word spotting on the reference machine, run at two sample rates; one candidate is adopted, and the adoption is shown to depend on the runtime measured.

The framework makes the required confidence an explicit parameter and separates **adopt** (every requirement holds with confidence ≥ 1−δ), **defer** (keep the reference, collect data) and **reject or modify** (some single requirement is more likely violated than not).

## Repository layout

```
implementation/   framework + pilots (numpy-only float32 path, ONNX Runtime int8 path)
  edgeethics/     model, metrics, confidence (Conf), evaluation, diagnostics
  scripts/        data preparation, candidate building, device runs, evaluation, tables
  hf/             CivilComments pilot: data preparation, candidate builds, device runs
  models*/        candidate weights (tracked; small)
  results/        stored per-device runs: paired predictions, decisions, diagnostics, timing
  tests/          unit and regression tests (includes the paper's worked example)
analysis/
  coded/          the coded corpus (823 papers, codebook, full coded workbook)
  scripts/        cleaning, coding, figures, reviewer kits, case-study counts
  kits/           second-coder sample (Cohen's kappa) and 495-paper screening kits
edge-devices/     board inventory and hostnames
LICENSE           MIT
```

The manuscript and the review correspondence are in the authors' private repository and are not part of this public artifact.

## Reproducing the results

Mapping study (counts, cross-tabulations, figures):

```bash
python analysis/scripts/facet_counts.py          # per-dimension/technique counts (Sec. 4)
python analysis/scripts/bubble_plots.py --input analysis/coded/core-823-coded.csv
python analysis/scripts/clean_corpus.py          # 9,109 -> 8,473 cleaning (needs the Scopus export, see below)
```

Pilots and case study (numpy only, CPU, no GPU required):

```bash
cd implementation
python -I scripts/prepare_adult.py               # download + encode UCI Adult
python -I scripts/build_candidates.py            # train reference + 5 compression candidates
python -I scripts/run_device.py --label <host> --out results/<host> --record-hostname
python -I scripts/evaluate.py --run results/<host>
python -I scripts/run_diagnostics.py
python -I scripts/make_tables.py                 # writes paper/generated/*.tex
```

Keyword-spotting case study end to end (downloads AudioMNIST, ~1 GB):

```bash
cd implementation
python -I scripts/run_case_study.py --device-label <host>
```

Unit tests (21, includes the paper's worked example):

```bash
cd implementation && python -m unittest discover -s tests -v
```

## Data

- **UCI Adult**, **CivilComments (WILDS)**, **AudioMNIST** are downloaded by the preparation scripts from their public sources (UCI, Hugging Face Hub / WILDS, Zenodo/GitHub) and cached under `implementation/data/cache/` (git-ignored).
- **Coded corpus** (`analysis/coded/`): the 823-paper core set with the seven-facet coding, the codebook, and the full coded workbook including the screening state of all 8,473 cleaned records.
- **Scopus export**: the raw export is **not redistributed** (Elsevier terms). The exact query is given in the paper (Sec. 3); `analysis/scripts/clean_corpus.py` reproduces the cleaning from an export obtained with your own institutional access. The reviewer-kit CSVs in this repository carry the record identifiers and titles **without the abstracts** (same licensing reason); fetch the records by DOI from Scopus, or use the private working copies.
- **Stored device runs** (`implementation/results/`): all per-example predictions, decisions, diagnostics and timings quoted in the paper, so every table and verdict can be re-derived without hardware.

## Citation

```bibtex
@article{monticchio2026edgeethics,
  title  = {Does It Still Hold After Compression? A Systematic Map of Ethics
            in Compressed and Edge AI -- and a Framework for Deciding When a
            Compressed Model Is Acceptable},
  author = {Monticchio, Nicola and Saad, Motaz and Baldi, Paolo and Longo, Antonella},
  note   = {Code and data: \url{https://github.com/datalab-unisalento/edgeEthicsAI}},
  year   = {2026}
}
```

## License

MIT (see `LICENSE`). The paper text in `paper/` is the authors' manuscript.
