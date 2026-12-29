# Ethics of ML Model Compression and Edge AI: Classification Scheme and Research-Gap Analysis

Nov 30, 2026 · @Nicola

## Summary

Classify each paper on seven facets, and make the **role of compression** the central one: it separates six research streams that keyword facets alone blur together. Of the 9,109 Scopus records, 823 papers really address ethics together with model compression or resource-efficient AI. Almost half of them (380) deal with privacy, 42% of those in federated settings.

- **Saturated:** privacy-preserving federated learning with distillation or compressed updates (277 method papers); knowledge distillation as a route to interpretability (71); distillation-based defences against membership inference and backdoors.
- **Hot (2025–27 vs 2023–24):** safety alignment of quantized and small language models (×3.4); privacy-risk audits of compressed models (1 → 13 papers); unlearning in quantized models; governance and digital sovereignty with small models.
- **Best gaps for a publication:** fairness of compressed models on edge hardware (17 edge papers against 33 expected, 1 on microcontrollers); testing the privacy-by-locality claim on device (63 papers assert it, 5 test it on edge); environmental assessments beyond inference energy (two frameworks propose life-cycle metrics, but no study applies one to a compressed deployment); the fairness cost of green compression (one research-agenda paper links fairness and sustainability; no empirical study does).

The corpus is dominated by solution proposals (73%). Evaluation studies, the evidence a mapping study needs, number 155, and only 62 of them concern edge deployment.

The reviews worth reading first, with one line on what each offers, are in Key reviews.

## Corpus and method

The 823-paper core set combines title screening of every in-scope paper whose title names both an ethical concern and a compression concept (768 papers) with a second pass that recovered 55 more.

| Step | Records | What happened |
| --- | --- | --- |
| Scopus export (broad string, no edge block) | 9,109 | As delivered, 2016–2027 |
| Cleaned | 8,473 | Removed 556 conference front-matter records, 54 errata, editorials, notes, letters, retracted items and whole books, 3 without abstract, 23 duplicate titles |
| ML model compression present | 6,496 | Rule filter on title, abstract and author keywords; 1,977 removed as noise, mainly compressive strength of concrete, engines, toxicology, image or signal compression and vector quantization |
| Title names ethics and compression | 1,387 | Candidate pool |
| Core after title screening | 768 | Title screening with role coding; 619 excluded |
| Recovered: efficiency vocabulary | +38 | Of 127 removed records that say "resource-efficient", "efficient AI" or "Green AI" without naming a technique and have substantive ethics content |
| Recovered: review search | +17 | Reviews, surveys and position papers with substantive ethics content, from a targeted search of all secondary studies |
| Core set | 823 | Used for every figure in this report |

**Why manual title screening.** A rule-based relevance filter (keyword co-occurrence in the same sentence) reached only 45% precision on a 60-paper validation sample. The main false positives were explainability methods used merely as a pruning criterion and "privacy-preserving" used as a label on federated-learning papers. Title screening was therefore used to define the core set and to code the role facet. The other facets (dimension, technique, deployment, modality, domain, research type) were assigned by documented keyword rules and spot-checked.

**Recall.** Of 495 rule-flagged papers outside the title pool, a 40-paper sample contained roughly 8–10 genuine core papers. About 100–125 core papers are therefore likely missed, so the title screen captures an estimated 85–90% of the relevant literature.

**Edge flag.** A paper counts as edge when its text matches the edge block of the original Scopus string, or names microcontrollers, mobile or wearable devices, or edge, IoT or embedded hardware. 317 of the 823 core papers (39%) are edge papers.

## Recommended classification scheme

Use seven facets, all multi-label except role and research type. Facet 2 is the one that makes the map informative: the same pair of keywords ("pruning" and "privacy") can describe an attack, a defence, a measurement or a deployment claim.

| Facet | Categories | Coding rule |
| --- | --- | --- |
| 1. Ethical dimension | Fairness & bias · Privacy & data protection (incl. unlearning) · Security & robustness to attacks (incl. IP and watermarking) · Safety & harmful content (alignment, toxicity, hallucination) · Transparency & explainability · Trustworthiness, accountability & governance · Environmental sustainability · Social impact, access & inclusion | Code a dimension only when it is studied or engineered, not when it is a motivating adjective. Maps onto the EU HLEG requirements for trustworthy AI; human agency and oversight has no dedicated core paper and can be kept as an empty category |
| 2. Role of compression | R1–R6 (next table) | One primary role per paper, from title and abstract |
| 3. Compression technique | Pruning & sparsity · Quantization & low-bit · Knowledge distillation · Low-rank & factorization · Compact architectures & NAS · Small language models · Dataset distillation · Communication / update compression · TinyML (technique unspecified) · Generic compression · Efficient / Green AI (technique unspecified) | Prefer the technique named in the title |
| 4. Deployment context | Microcontrollers / TinyML · Mobile & wearable · Edge / IoT / embedded · Cloud / server · Not specified; plus learning setting: centralized, federated, split | Edge = any of the first three |
| 5. Model family / modality | Language & LLMs/SLMs · Vision · Speech & audio · Multimodal & VLMs · Graphs · Time series, sensor & tabular | From task and model names |
| 6. Research type | Evaluation / empirical study · Solution proposal · Secondary study · Philosophical / position | Wieringa classes; validation and evaluation are merged because abstracts rarely separate them |
| 7. Application domain (optional) | Healthcare · Face & biometrics · Autonomous systems · Cybersecurity applications · Finance & recommendation · Industry & energy · Agriculture · Education | Only if the paper targets a domain |

**Facet 2, role of compression**

| Role | Definition | Typical title | Core papers |
| --- | --- | --- | --- |
| R1 Assessment | Measures how compression changes an ethical property | "Bias in Pruned Vision Models", "Decoding Compressed Trust" | 106 |
| R2 Ethics-aware compression | A compression method with an ethical constraint or objective | "FairGRAPE: Fairness-Aware Gradient Pruning", "Differentially Private Model Compression" | 237 |
| R3 Technique as instrument | Distillation, pruning or quantization used to reach an ethical goal, not to shrink the model | "FairPrune", "Graph Unlearning Using Knowledge Distillation" | 256 |
| R4 Attack target or tool | Attacks on compressed or TinyML models, attacks built with distillation, security of TinyML | "Quantization-Triggered Backdoors in Language Models", "Model Theft Attack against a tinyML Application" | 40 |
| R5 Enabler | Compression makes an ethical outcome possible: privacy by keeping data local, lower energy and carbon, access in low-resource settings | "Optimizing YOLOv5 for Green AI", "Privacy-Preserving HAR Using On-Device Small Language Models" | 123 |
| R6 Overview or position | Surveys, position papers, governance frameworks spanning roles | "Position Paper: Compressed Models Should Be Robust and Publicly Shared" | 61 |

**Inclusion and exclusion criteria that emerged from screening**

- Exclude explainability used only as a pruning or distillation criterion ("pruning by explaining"): explainability is a tool there, not an ethical goal.
- Exclude papers where the ethical term names the task, not a property of the model (image-privacy prediction, toxicity or hate-speech detection, carbon-emission forecasting).
- Exclude federated papers where "privacy-preserving" is only a descriptor; include them when privacy is analysed or engineered (differential privacy, leakage, attacks, unlearning, secure computation).
- Exclude statistical uses of bias (inductive bias, weight bias correction, popularity bias in recommenders) and technical robustness to noise or domain shift.
- Exclude applications that are simply "lightweight and explainable" or "lightweight and secure" without studying the link.
- Include distill-to-interpretable-model work (R3), since transparency is the stated goal.

## Systematic map

&#91;embedded content: Scopus export of 30 Nov 2026 · 823 core papers · a paper can carry several dimensions\]

Fairness has no paper in the attack or enabler roles, and 20% of its papers concern edge devices against 39% overall. Social impact appears only as enabler claims or positions, never as an assessment.

&#91;embedded content: Scopus export of 30 Nov 2026 · 823 core papers · 2027 = articles in press\]

The smallest dimensions grew fastest from low bases; fairness, the dimension with the clearest edge gap, is also the one growing slowest.

## Saturated areas

Three overlapping streams hold 364 papers, 44% of the core set; a new paper there needs a clear technical advance to stand out.

| Stream | Core papers | Signal |
| --- | --- | --- |
| Privacy-aware compression and distillation in federated or collaborative learning (privacy × R2/R3) | 277 | 47% federated; growth still ×3.1 from 2023–24 to 2025–27, so the area is crowded and still filling |
| Knowledge distillation as a route to interpretable models (transparency × R3) | 71 | Active since 2018; most recent entries are domain applications rather than new methods |
| Distillation, pruning or quantization as a defence against membership inference, backdoors and poisoning (security and privacy × R3) | 43 | Mature attack/defence pairs; growth ×1.7 against ×2.6 for the whole core set |

A large peripheral literature (about 5,000 records in the export) attaches "lightweight and explainable" or "lightweight and privacy-preserving" to application models without studying the link. It inflates keyword counts but adds little to the map.

## Hot areas

Five threads grew fastest between 2023–24 and 2025–27 while staying small enough to enter now.

| Thread | Papers | Growth | Representative titles |
| --- | --- | --- | --- |
| Safety alignment of quantized, pruned and small language models | 33 (14 in 2026) | 7 → 24 | "Beyond Perplexity: Multi-dimensional Safety Evaluation of LLM Compression"; "Quantization Undoes Alignment"; "Small but Dangerous: Evaluating and Mitigating Jailbreak Vulnerabilities in SLMs"; "Durable Quantization Conditioned Misalignment Attack on LLMs" |
| Privacy-risk audits of compression (privacy × R1) | 15 | 1 → 13 | "Bits for Privacy: Evaluating Post-Training Quantization via Membership Inference"; "The Effect of Quantization on Memorization in LLMs"; "On-Device Is Not Private"; "Distilled but Not Private" |
| Unlearning that survives compression | about 8 since 2025, inside 39 unlearning papers | new thread | "On the Reliability of Targeted Unlearning in 4-Bit Quantized LLMs"; "Forget by Uncertainty: Unlearning for Quantized Neural Networks"; "Quantization-Robust LLM Unlearning via Low-Rank Adaptation" |
| Bias in compressed LLMs and SLMs | 25 assessment papers on fairness, 13 on language models and 10 on vision | steady, ×1.3 | "How Quantization Shapes Bias in LLMs"; "Weight Pruning Amplifies Bias: Compressed LLMs for Edge AI"; "Beyond Bias Scores: Vacuous Neutrality in SLMs" |
| Governance, sovereignty and responsible deployment with small models | 46 | 8 → 38 | "Small Language Models for Digital Sovereignty in Higher Education"; "Ethical Implications of SLMs in Healthcare"; median citations 0, mostly position and system papers |

The first three overlap: all ask whether a guarantee earned on the full model (alignment, privacy, forgetting) still holds after compression. That shared question is a strong framing for a paper.

## Research gaps and publication opportunities

The strongest opening is fairness of compressed models on edge hardware: it is the largest shortfall against expectation, it sits squarely in your edge focus, and the few existing papers are recent and little cited. "Expected" below is the count a cell would have if dimensions and contexts were independent; a cell well under it is a candidate gap, then checked by reading its papers.

| # | Gap | Evidence in the core set | A publishable study |
| --- | --- | --- | --- |
| 1 | **Fairness of compressed models at the edge** | 17 edge papers vs 33 expected; 1 on microcontrollers, 1 on mobile/wearable, 3 on speech, 3 on sensor or time-series data; anchor: "Tiny, Always-on, and Fragile" (2023) | Audit int8/int4 quantization and pruning of TinyML tasks (keyword spotting across accents and genders, wearable health across skin tones and ages, activity recognition across body types); then a fairness-aware TinyML compression method |
| 2 | **Privacy by locality is claimed, rarely tested** | 63 papers argue that on-device or compressed models protect privacy (R5); 5 edge papers measure leakage (vs 19 expected); "On-Device Is Not Private" (2026) and "Distilled but Not Private" (2027) are first signs | Measure membership inference, model inversion and extraction on quantized and distilled on-device models, and test whether compression raises or lowers memorization |
| 3 | **Environmental claims stop at inference energy** | 124 sustainability papers (44 enabler claims, 39 reviews or positions); 27 assessments, none measuring the manufacturing (embodied) emissions of a compressed deployment; two frameworks propose life-cycle metrics ("Towards a Methodology and Framework for AI Sustainability Metrics", 2023; Sulaima et al., 2026); 14 carbon-aware methods vs 34 expected; anchor: "Is TinyML Sustainable?" (2023) | Life-cycle assessment of a compressed edge deployment (device manufacture, fleet size, lifetime) against cloud inference, including rebound effects |
| 4 | **The fairness cost of green compression** | 1 paper combines fairness and sustainability ("Advancing Green and Fair AI", a research agenda, no experiments); 3 combine fairness and privacy; only 10 papers study three or more dimensions | Joint study of how much energy each compression level saves and how much subgroup accuracy it costs: a Pareto analysis that turns two literatures into one trade-off |
| 5 | **Holistic trust benchmark for edge models** | Holistic benchmarks are almost all on language models ("Decoding Compressed Trust"; "Benchmarking Trustworthiness of SLMs: Pre-trained vs. Compressed"); one 2026 study covers fairness, calibration and explanations for a single edge vision task (COVID-19 chest X-ray); none covers audio or sensor models | A "compressed trust" benchmark for TinyML and edge vision covering fairness, privacy leakage, robustness and explanation faithfulness |
| 6 | **Explanations after compression, on device** | Explainability × SLMs: 4 vs 11.6 expected; × TinyML: 2 vs 8.4; 16 assessment papers overall | Do saliency and attribution maps stay faithful after quantization on edge hardware? |
| 7 | **Social claims without evidence** | 20 social-impact papers, all enabler or position papers, 0 assessments | Test democratization claims: who gains and who loses when models are compressed for low-resource languages, devices or regions ("What Do Compressed Multilingual Machine Translation Models Forget?" is the closest precedent) |
| 8 | **Governance of compressed derivatives** | 46 governance papers, mostly positions; model cards mentioned in 2 of 6,496 in-scope records, the AI Act in 10 | Ethics or policy paper on responsibility and disclosure when third parties quantize or distil released models; documentation standards for compressed variants |

Gaps 1, 2 and 4 suit an empirical paper in an ML or IoT venue. Gaps 3, 7 and 8 suit an ethics, sustainability or policy venue, and pair well with the mapping study itself.

The papers behind each gap are listed in Gap papers.

## Recommendations for the mapping-study protocol

Frame the study around the role facet and report edge versus non-edge for every research question.

1. **Research questions.** RQ1 which ethical dimensions are studied; RQ2 in which role compression appears; RQ3 which techniques and model families; RQ4 in which deployment contexts; RQ5 what kind of evidence (research type), and how all of these change over time.
2. **Screening.** Start from the 823-paper core set and the 619 titles excluded at screening, both in the workbook. Screen the 495 rule-flagged papers outside the title pool on abstracts: an estimated 100–125 of them belong in the core set.
3. **Agreement.** Have two reviewers code a random 10–15% of the core set independently on dimension and role, and report Cohen's kappa. Treat the role column here as a first coder, not ground truth.
4. **Snowballing.** Run backward and forward snowballing from the 106 assessment papers. Several foundational studies on what compressed networks forget, and much LLM-compression safety work, appear first as arXiv preprints that Scopus does not index.
5. **Exclusion criteria.** Adopt the six criteria in the scheme section and report how many papers each removes.
6. **Map.** Present dimension × role and dimension × deployment as bubble plots, with the growth table beside them; that pairing shows saturated and open cells at a glance.

## Limitations and files

Counts are indicative: the role facet comes from title screening by one coder, and the other facets from keyword rules.

- **Title-only screening** misses papers that state only one of the two concepts in the title (an estimated 10–15% of the core). Papers that describe efficiency only in general terms ("resource-efficient", "Green AI") were recovered in a second pass.
- **Rule-based facets** can mis-tag a dimension when a word is ambiguous; known false positives ("recognition" read as "eco", "feature extraction" read as model extraction, "forget" in catastrophic forgetting) were fixed, but others may remain.
- **2026 and 2027.** The export was taken on 30 November 2026; 2027 records are articles in press, so the last period is slightly under-counted.
- **Scopus only.** Preprints, workshop papers and much of the LLM-safety literature sit on arXiv.
- **Citations** are Scopus counts at export, normalized by years since publication; recent papers are necessarily low.

The accompanying workbook (Excel) holds the 823 coded core papers (with how each was found), all 8,473 cleaned records with their screening status, the cross-tabulations and a codebook.
