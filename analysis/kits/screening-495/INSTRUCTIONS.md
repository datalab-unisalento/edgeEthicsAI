# Abstract screening of the 495 rule-flagged papers

These 495 records are the rule-flagged papers **outside the title pool** of the
mapping study: their title does not name both an ethical concern and a
compression concept, but a rule-based filter estimates that 100--125 of them
belong in the core set. The task is to screen them on title **and abstract**
and recover the ones the title screen missed.

## What to fill in (columns already in the file)

- **`include`** — `yes` if the paper belongs in the core set, `no` otherwise.
  A paper belongs if it studies or engineers the link between model compression
  (pruning, quantization, distillation, compact architectures, TinyML, ...) and
  an ethical property of the model (fairness, privacy, robustness to attack,
  safety, explainability, accountability, sustainability, access). Not if the
  ethical term names the task, not the model (toxicity detection, image privacy
  prediction), or if compression is only a passing adjective.
- **`reason`** — for `no`, the criterion that excludes it, one of:
  - EC1: explainability used only as a pruning/distillation criterion ("pruning by explaining")
  - EC2: the ethical term names the task, not a property of the model
  - EC3: "privacy-preserving" is only a descriptor of a federated pipeline (no analysis or engineering of privacy)
  - EC4: statistical bias (inductive bias, weight bias) or robustness to noise/domain shift
  - EC5: "lightweight and explainable/secure" application, link not studied
  - none (included), or `unclear` if you cannot decide from title+abstract
- **`dimension`** — for `yes`: the ethical dimensions, multi-label, `;`-separated
  (same list as the codebook).
- **`role`** — for `yes`: R1--R6, same definitions as the first screening
  (`analysis/kits/kappa-sample/INSTRUCTIONS.md` has the table).
- **`notes`** — anything else, optional.

## Practical notes

- Work in title+abstract only; do not fetch the full texts.
- Expect roughly 20--25% of these to be includable: a 40-paper validation
  sample found 8--10 genuine core papers.
- Save as CSV (UTF-8) with the same columns.
