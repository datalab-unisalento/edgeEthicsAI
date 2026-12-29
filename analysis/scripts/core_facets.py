import pandas as pd, numpy as np, re, sys
sys.path.insert(0, 'scripts')
from facets import *
r = pd.read_pickle('out/classified.pkl')
pool = pd.read_pickle('out/pool_screened.pkl')
adds = pd.read_pickle('out/additions.pkl')
sel = pd.concat([pool[pool.screen_core][['EID', 'screen_role']].assign(added_via='title screening'), adds[['EID','screen_role','added_via']]]).drop_duplicates('EID')
core = r.merge(sel, on='EID')
T = core.Title.fillna('')
TA = T + '. ' + core.Abstract_clean.fillna('')
TAK = TA + '. ' + core['Author Keywords'].fillna('')

ROLE_NAMES = {1: 'R1 Assessment: effect of compression on an ethical property',
              2: 'R2 Ethics-aware compression method',
              3: 'R3 Compression technique as instrument for an ethical goal',
              4: 'R4 Compressed / TinyML models as attack target or attack tool',
              5: 'R5 Compression as enabler (privacy-by-locality, sustainability, access)',
              6: 'R6 Overview, position or governance (multiple roles)'}
core['role'] = core.screen_role.map(ROLE_NAMES)

# ---- ethical dimension from the title (primary), abstract as fallback
DIM_T = {
 'Fairness & bias': R(r"\bfair\w*|\bunfair\w*|\bbias\w*|debias\w*|unbias\w*|equit\w*|stereotyp\w*|prejudice|disparate|disparit\w*|intersectional|gender|racial|race\b|skin tone|demographic|minorit\w*"),
 'Privacy & data protection': R(r"privacy|private|\bdp\b|differential\w*|membership|inversion|leak\w*|unlearn\w*|forget by|to forget|forgotten|delete|memori[sz]\w*|confidential|de-identification|anonym\w*|homomorphic|\bhe[- ]|\bfhe\b|tfhe|\bmpc\b|multi-?party|two-party|3-party|secure (inference|computation|aggregation|multi)|encrypt\w*|sensitive|attribute inference|re-identification|\bpii\b|on-premise|zero-knowledge"),
 'Security & robustness': R(r"adversarial|backdoor\w*|trojan|poison\w*|byzantine|attack\w*|stealing|theft|(model|data|knowledge) extraction|watermark\w*|intellectual property|\bip\b|copyright|infringement|ownership|malicious|free-rider|threat\w*|jailbreak\w*|fault injection|bit-flip|security|secure|securing|resilien\w*|attestation|defen[cs]\w*|defending|robust\w*(?=[^.]*(attack|adversar|backdoor|byzantine|poison))"),
 'Safety & harmful content': R(r"safety|\bsafe\b|toxic\w*|harmful|hallucinat\w*|safety alignment|misalignment|undoes alignment|alignment degradation|(llm|slm|model) alignment|jailbreak\w*|guardian|guardrail\w*|content moderation|abuse"),
 'Transparency & explainability': R(r"explain\w*|explanation\w*|interpret\w*|transparen\w*|\bxai\b|saliency|grad-?cam|attribution|faithful\w*|auditing|audit\b|rationale\w*|glass box|concept[- ]based|self-explaining"),
 'Trustworthiness, accountability & governance': R(r"trust\w*|responsible (ai|artificial|machine|model|deployment|development|optimization|compression|lightweight|medical|innovation)|ethic\w*|governance|accountab\w*|compliance|regulat\w*|legal|auditable|law\b|esg\b|societal|sovereignty"),
 'Environmental sustainability': R(r"green|carbon|sustainab\w*|environmental|\beco[- ]\w*|\beco(friendly|logical|efficient)\w*|low-carbon|emission\w*|energy|footprint|climate|e-waste"),
 'Social impact, access & inclusion': R(r"democrati[sz]\w*|accessib\w*|digital divide|rural|low-resource settings|global south|developing countries|smallholder|under-resourced|affordab\w*|citizen|frugal|inclusi\w*|women|child|elderly|learning disabilit\w*|sovereignty"),
}
dims = pd.DataFrame({k: T.str.contains(v) for k, v in DIM_T.items()})
# 'energy' alone counts only for R5/R1/R6 core papers framed around sustainability
energy_only = T.str.contains(R(r"energy")) & ~T.str.contains(R(r"green|carbon|sustainab|environmental|eco|emission|footprint|climate"))
dims.loc[energy_only & ~core.screen_role.isin([1, 5, 6]), 'Environmental sustainability'] = False
# 'reliab' alone is weak for trust; 'education' only counts as social when not a generic domain
fallback = ~dims.any(axis=1)
eth_sub_cols = [c for c in core.columns if c.startswith('ethS:')]
for c in eth_sub_cols:
    k = c[5:]
    dims.loc[fallback, k] = core.loc[fallback, c].values
# if security matched only because of 'secure' inside privacy-preserving computation, keep privacy only
pp_comp = T.str.contains(R(r"secure (inference|computation|multi|two|aggregation)|homomorphic|\bmpc\b|fhe|two-party|3-party|multi-party"))
only_secure_word = ~T.str.contains(R(r"adversarial|backdoor|trojan|poison|byzantine|attack|stealing|theft|(model|data|knowledge) extraction|watermark|intellectual|copyright|malicious|threat|jailbreak|fault|bit-flip|attestation|defen"))
dims.loc[pp_comp & only_secure_word, 'Security & robustness'] = False
for k in DIM_T: core['dim:' + k] = dims[k].values
core['n_dims'] = dims.sum(axis=1).values

# ---- techniques (title + abstract + author keywords)
TECHX = dict(TECH)
TECHX['Small language models'] = R(r"small language models?|\bslms?\b|compact llms?|tiny llms?|lightweight llms?|on-device (llms?|language models?)|distilbert|tinybert|mobilebert|phi-\d|gemma|qwen\d?[.\-]?\d*b?|llama[- ]?3?\.?\d*[- ]?(1b|3b|7b|8b)")
TECHX['Efficient / Green AI (technique unspecified)'] = R(r'efficient (ai|artificial intelligence|deep learning|machine learning|ml|models?|inference|neural networks?|learning|llms?|language models?)|resource[- ]efficient|green (ai|artificial intelligence|machine learning|computing)|frugal (ai|edge|intelligence)|energy[- ](efficient|aware) (ai|artificial|deep|machine|ml|models?|neural|inference|learning)|sustainable ai')
TECHX['Dataset distillation'] = R(r"dataset distillation|data distillation|dataset condensation|image distillation|synthetic data distillation")
tech = pd.DataFrame({k: TAK.str.contains(v) for k, v in TECHX.items()})
tech_title = pd.DataFrame({k: T.str.contains(v) for k, v in TECHX.items()})
# prefer title-level technique when the title names one
use_title = tech_title.drop(columns=['Generic model compression']).any(axis=1)
tech.loc[use_title] = tech_title.loc[use_title]
ca = R(r"neural architecture search|\bnas\b|lightweight|mobilenet|efficientnet|squeezenet|shufflenet|compact (models?|networks?|cnn)|tiny (models?|networks?|transformers?)|early[- ]exit|dynamic (inference|networks?)")
tech.loc[tech['Small language models'] & ~TAK.str.contains(ca), 'Compact architectures & NAS'] = False
spec = [k for k in TECHX if k not in ('Efficient / Green AI (technique unspecified)', 'Generic model compression')]
tech.loc[tech[spec].any(axis=1), 'Efficient / Green AI (technique unspecified)'] = False
for k in TECHX: core['tech:' + k] = tech[k].values
# research type refinement for the screened core
EVAL_T = R(r"impact|effect|evaluat\w*|investigat\w*|\bstudy\b|analy[sz]\w*|benchmark\w*|measur\w*|quantif\w*|understanding|\bhow\b|\bwhat\b|\bdoes\b|\bcan\b|\bwhen\b|\bis\b|unveil\w*|examin\w*|exploring|revisit\w*|lost in|beyond|on the|limits|readiness|comparative|comparing|case study")
SURV_T = R(r"survey|review|overview|state of the art|challenges|perspective|roadmap|landscape|systematic|tutorial")
POS_T = R(r"position paper|call for|ethical implications|should|towards? (responsible|sustainable|trustworthy)|strategic|governance|regulation|compliance|law")
def rt(row):
    t = row.Title
    if row['Document Type'] in ('Review', 'Short survey') or SURV_T.search(t):
        return 'Secondary study (review / survey)'
    if row.screen_role == 6 and POS_T.search(t):
        return 'Philosophical / position paper'
    if row.screen_role == 1 or (EVAL_T.search(t) and row.research_type != 'Solution proposal'):
        return 'Evaluation / empirical study'
    if row.research_type in ('Other / unclear', 'Philosophical / position paper'):
        return 'Philosophical / position paper' if row.screen_role == 6 else 'Solution proposal'
    return row.research_type
core['research_type'] = core.apply(rt, axis=1)
# ---- deployment, setting, modality, domain
dep = pd.DataFrame({k: TAK.str.contains(v) for k, v in DEPLOY.items()})
for k in DEPLOY: core['dep:' + k] = dep[k].values
core['edge_any'] = dep[['Microcontrollers / TinyML', 'Mobile & wearable', 'Edge / IoT / embedded (general)']].any(axis=1).values | core.edge_scopus.values
core['federated'] = TAK.str.contains(FEDERATED).values
mod = pd.DataFrame({k: TAK.str.contains(v) for k, v in MODALITY.items()})
for k in MODALITY: core['mod:' + k] = mod[k].values
dom = pd.DataFrame({k: TAK.str.contains(v) for k, v in DOMAIN.items()})
for k in DOMAIN: core['dom:' + k] = dom[k].values
core.to_pickle('out/core.pkl')
print(len(core))
print(dims.sum().sort_values(ascending=False))
print('no dim:', (~dims.any(axis=1)).sum())
print(tech.sum().sort_values(ascending=False))
print('edge_any', core.edge_any.mean(), 'federated', core.federated.mean())
print(core.research_type.value_counts())
