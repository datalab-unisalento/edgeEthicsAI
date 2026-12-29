# Codebook: core set of 823 papers (ethics × ML model compression)

Version for `analysis/coded/`. Matches the input format of `analysis/scripts/bubble_plots.py`. Source: classification scheme of the mapping report of 30 Nov 2026 (N. Monticchio).

## 1. File format

- File: `analysis/coded/core-823-coded.csv`
- Encoding: UTF-8, comma-separated.
- One row per core paper (823 rows plus header).
- Multi-label fields: values separated by `;` with no other separator. Spaces around `;` are tolerated.
- Labels must be spelled **exactly** as in Sections 3–5. The script rejects any other spelling.

| Column | Required | Cardinality | Content |
|---|---|---|---|
| `id` | yes | one | Scopus EID, e.g. `2-s2.0-105026313245` |
| `dimension` | yes | one or more | Ethical dimension(s), Section 3 |
| `role` | yes | exactly one | Role of compression, Section 4 |
| `deployment` | yes | one or more | Deployment context, Section 5 |
| `technique` | optional | one or more | Compression technique, Section 6 |
| `learning_setting` | optional | one | `federated/split` or empty (the workbook flag does not separate federated from split learning) |
| `modality` | optional | one or more | Section 6 |
| `research_type` | optional | exactly one | Section 6 |
| `domain` | optional | zero or more | Section 6 |
| `found_via` | optional | one | `title-screening`, `recovered-efficiency-vocabulary`, `recovered-review-search` |
| `edge_any` | optional | one | `1` if the paper is an edge paper (Scopus edge block or edge hardware named), else `0`. 317 papers |
| `coding` | optional | one | `title-screening role; keyword-rule facets` for this file (the interim file uses `keyword-rules`) |

The figure uses only the first four columns. The script ignores the others, but they document the remaining facets.

## 2. General rule

Code a dimension, role or context only when the paper **studies or engineers** it. A motivating adjective is not enough: "lightweight and explainable", "privacy-preserving" used as a label, or "green" in the introduction only.

## 3. Facet 1: ethical dimension (`dimension`, multi-label)

| Label in the CSV | Label in the report | Includes | Excludes |
|---|---|---|---|
| `Fairness & bias` | Fairness & bias | Group or individual fairness, disparate impact, demographic bias | Statistical uses of "bias": inductive bias, weight bias correction, popularity bias in recommenders |
| `Privacy & data protection` | Privacy & data protection (incl. unlearning) | Differential privacy, leakage, membership inference or model inversion analysed as privacy risk, machine unlearning, secure computation | Federated papers where "privacy-preserving" is only a descriptor; tasks where privacy names the task, e.g. image-privacy prediction |
| `Security & robustness` | Security & robustness to attacks (incl. IP and watermarking) | Adversarial attacks and defences, backdoors, poisoning, model extraction or theft, watermarking, IP protection | Technical robustness to noise or domain shift without an adversary |
| `Safety & harmful content` | Safety & harmful content | Alignment, jailbreaks, toxicity or harmful outputs of the model, hallucination | Toxicity or hate-speech *detection* as the task |
| `Transparency & explainability` | Transparency & explainability | Explanations, interpretability, faithfulness, distillation into interpretable models | Explainability used only as a pruning or distillation criterion ("pruning by explaining") |
| `Trustworthiness & governance` | Trustworthiness, accountability & governance | Accountability, audit, regulation (e.g. AI Act), documentation, responsible deployment, holistic trust benchmarks | Generic "trustworthy" in the title with no study of it |
| `Environmental sustainability` | Environmental sustainability | Energy, carbon, life-cycle or embodied emissions *assessed or optimised as an environmental goal* | Carbon-emission *forecasting* as the task; energy efficiency reported only as a hardware metric |
| `Social impact & inclusion` | Social impact, access & inclusion | Access in low-resource settings, digital divide, low-resource languages, democratisation | |

Human agency and oversight (EU HLEG) has no dedicated core paper. It is kept as an empty category in the text and is not a CSV label.

## 4. Facet 2: role of compression (`role`, exactly one)

One **primary** role per paper, from title and abstract.

| Label | Name | Definition | Typical title |
|---|---|---|---|
| `R1` | Assessment | Measures how compression changes an ethical property | "Bias in Pruned Vision Models" |
| `R2` | Ethics-aware compression | A compression method with an ethical constraint or objective | "FairGRAPE: Fairness-Aware Gradient Pruning" |
| `R3` | Technique as instrument | Distillation, pruning or quantization used to reach an ethical goal, not to shrink the model | "FairPrune"; "Graph Unlearning Using Knowledge Distillation" |
| `R4` | Attack target or tool | Attacks on compressed or TinyML models, attacks built with distillation, security of TinyML | "Quantization-Triggered Backdoors in Language Models" |
| `R5` | Enabler | Compression makes an ethical outcome possible: privacy by keeping data local, lower energy and carbon, access in low-resource settings | "Optimizing YOLOv5 for Green AI" |
| `R6` | Overview or position | Surveys, position papers, governance frameworks spanning roles | "Position Paper: Compressed Models Should Be Robust and Publicly Shared" |

Disambiguation rules:
- **R2 vs R3.** In R2 the aim is a smaller model and the ethical goal constrains how it is compressed. In R3 the aim is the ethical goal and the compression technique is the means, whether or not the model ends up smaller. Test: would the paper still make sense if the model size did not change? Yes → R3.
- **R1 vs R4.** An attack used to *measure* a property of compressed models (e.g. membership inference as a privacy audit) is R1. A new attack, or a defence against one, is R4.
- **R5 vs R1.** R5 *claims* the ethical benefit of compression. R1 *measures* it. A paper that claims on-device privacy and also measures leakage is R1.
- **R6** takes precedence when the paper is a secondary study or a position paper, whatever else it discusses.

## 5. Facet 4: deployment context (`deployment`, multi-label)

| Label in the CSV | Includes |
|---|---|
| `Microcontrollers / TinyML` | MCUs, TinyML, always-on sensors |
| `Mobile & wearable` | Smartphones, wearables, on-device inference on consumer devices |
| `Edge / IoT / embedded` | Edge servers and gateways, IoT nodes, embedded boards (Jetson, Raspberry Pi), fog |
| `Cloud / server` | Data-centre or server deployment, when stated |
| `Not specified` | None of the above stated. Use alone, never together with another label |

A paper is an **edge paper** if it matches the edge block of the Scopus string or carries at least one of the first three labels (column `edge_any`). Six papers match only the Scopus edge block and have no deployment label: they are edge papers in `edge_any` but `Not specified` in `deployment`, so the edge columns of the figure sum to 311 rather than 317. The learning setting goes in the separate optional column `learning_setting`, not in `deployment`.

## 6. Optional facets (documentation only)

- **`technique`:** Pruning & sparsity; Quantization & low-bit; Knowledge distillation; Low-rank & factorization; Compact architectures & NAS; Small language models; Dataset distillation; Communication / update compression; TinyML (technique unspecified); Generic compression; Efficient / Green AI (technique unspecified). Prefer the technique named in the title.
- **`modality`:** Language & LLMs/SLMs; Vision; Speech & audio; Multimodal & VLMs; Graphs; Time series, sensor & tabular.
- **`research_type`:** Evaluation / empirical study; Solution proposal; Secondary study; Philosophical / position. Wieringa classes, with validation and evaluation merged.
- **`domain`:** Healthcare; Face & biometrics; Autonomous systems; Cybersecurity applications; Finance & recommendation; Industry & energy; Agriculture; Education. Only if the paper targets a domain.

## 7. Inclusion and exclusion criteria (from screening)

1. Exclude explainability used only as a pruning or distillation criterion.
2. Exclude papers where the ethical term names the task, not a property of the model.
3. Exclude federated papers where "privacy-preserving" is only a descriptor. Include them when privacy is analysed or engineered.
4. Exclude statistical uses of bias and technical robustness to noise or domain shift.
5. Exclude applications that are only "lightweight and explainable" or "lightweight and secure" without studying the link.
6. Include distill-to-interpretable-model work (R3).

## 8. How the facets were coded

- **Core set and role:** title screening of 1,387 candidates, plus two recovery passes (efficiency vocabulary, review search), by one coder. *[State here whether screening was manual or AI-assisted.]*
- **Other facets:** documented keyword rules, spot-checked. Known false positives were fixed: "recognition" read as "eco", "feature extraction" read as model extraction, "forget" in catastrophic forgetting. The rules are the regular expressions in `facets.py` (dimension, technique, deployment, modality, domain, noise filters), with the refinements for the core set in `core_facets.py` (for example, energy-only mentions count as Environmental sustainability only for roles R1, R5 and R6).
- **Agreement:** to be done. Two reviewers code a random 10–15% of the core set on dimension and role, and Cohen's κ is reported.

## 9. Differences from the interim rules in `keyword_coding.py`

These explain why the interim figure does not match the manual counts:
- **R3 is almost empty by construction.** Its rule is checked after R1, and R1's terms (fair, privacy, explain, robust) cover R3's. In manual coding R3 has 256 papers.
- **`robust*` is coded as Security & robustness.** This criterion excludes robustness without an adversary (criterion 4).
- **`federated` alone is coded as Privacy.** This criterion requires privacy to be analysed or engineered (criterion 3).
- **Scope differs.** The interim file has 2,986 records against the 823-paper core set, because the exclusion criteria of Section 7 are not applied.
