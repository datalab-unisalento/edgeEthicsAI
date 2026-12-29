# Second-coder sample for Cohen's kappa

You are the second coder. The first coder coded the **role** of compression by
hand from title and abstract; the other facets were assigned by keyword rules.
This sample is a random 14% of the 823-paper core set (115 papers, seed 0).

## What to code

For each paper in `sample-papers.csv` (open it in Excel or any spreadsheet), fill
two columns you add yourself:

1. **`role_2`** — the role of compression, one primary role per paper:

   | Code | Role |
   |------|------|
   | R1 | Assessment: measures how compression changes an ethical property |
   | R2 | Ethics-aware compression: compression method with an ethical constraint or objective |
   | R3 | Instrument: compression technique used to reach an ethical goal (unlearning, debiasing, interpretable students, watermarking) |
   | R4 | Attack vector or target: attacks on compressed models, attacks built with compression |
   | R5 | Enabler: compression enables an ethical outcome (privacy by locality, low energy, access) |
   | R6 | Survey / position paper |

   Code from the **title and abstract only** (that is how the first coder worked).
   When in doubt, ask: "if I removed every mention of compression, would the
   ethical contribution of this paper still stand?" If yes, compression is R3
   (instrument) or R5 (enabler); if no, R1/R2.

2. **`dimension_2`** — the ethical dimensions, multi-label, semicolon-separated
   (`;`) from: Fairness & bias; Privacy & data protection; Security & robustness;
   Safety & harmful content; Transparency & explainability; Trustworthiness,
   accountability & governance; Environmental sustainability; Social impact,
   access & inclusion.

   Code a dimension only when it is **studied or engineered**, not when it is a
   motivating adjective ("we care about fair, private AI" is not a dimension).
   Definitions and edge cases are in `analysis/coded/codebook-core-823.md`.

## Rules

- Do **not** look at `first-coder-key.csv` or at the workbook before you finish;
  the comparison must be blind.
- Where a paper is ambiguous, code it as you see it and add a note — ambiguity
  is a finding, not an error.
- Save as CSV (UTF-8) with the two new columns filled.

When you return the file, run:

    python3 analysis/kits/kappa-sample/verify-kappa.py --coded sample-papers-coded.csv

It reports Cohen's kappa for the role (two coders, chance-corrected) and,
per dimension, kappa against the rule-assigned codes — the latter is a check
of the keyword rules, not of a second human.
