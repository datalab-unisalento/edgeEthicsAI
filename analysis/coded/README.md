# Coded core set

`core-823-coded.csv` is the coded workbook behind the bubble plots (paper Sec. 4, $n=823$). It follows the schema in `codebook-core-823.md`.

`Ethics_ML_Compression_coded_corpus.xlsx` is the full coded-corpus workbook
(the v3 snapshot of the mapping study): the `Core papers` sheet holds the
823 hand-coded roles, the `All records` sheet carries the screening state of
all 8,473 cleaned records, including the flag that selects the 495
rule-flagged papers for abstract screening. `analysis/scripts/make_nicola_kits.py`
builds the reviewer kits from it.

Columns (one row per core paper):

| Column | Values |
|---|---|
| `id` | Scopus EID |
| `dimension` | one or more of the eight dimensions, separated by `;` |
| `role` | `R1`..`R6` (one role) |
| `deployment` | one or more of: `Microcontrollers / TinyML`, `Mobile & wearable`, `Edge / IoT / embedded`, `Cloud / server`, `Not specified`; separated by `;` |
| (optional) | `technique`, `learning_setting`, `modality`, `research_type`, `domain`, `found_via`, `edge_any`, `coding` |

Provenance: roles come from title screening; dimension and deployment are coded by the keyword rules documented in `codebook-core-823.md` and implemented in `analysis/scripts/core_facets.py` / `analysis/scripts/facets.py` (each row records this in `coding`).

Regenerate the paper figures with:

```bash
python3 -I analysis/scripts/bubble_plots.py --input analysis/coded/core-823-coded.csv --check
python3 -I analysis/scripts/bubble_plots.py --input analysis/coded/core-823-coded.csv
```

## Interim keyword-rule coding (superseded)

`keyword-coded.csv` was produced by `analysis/scripts/keyword_coding.py` from the cleaned Scopus export (keyword rules only, `coding = keyword-rules`). It is kept for reference; the paper figure now uses `core-823-coded.csv`.
