"""Facet dictionaries and classification rules.
All matching is case-insensitive regex on English text.
"""
import re
import pandas as pd

F = re.I


def R(p):
    return re.compile(p, F)


# ---------------------------------------------------------------- ML context
ML_CTX = R(r"\b(neural|deep learning|machine learning|\bml\b|artificial intelligence|\bai\b|\bllms?\b|language models?|"
           r"transformers?|\bcnns?\b|\bdnns?\b|\bgnns?\b|\bbert\b|\bgpt|convolutional|classifiers?|"
           r"student model|teacher model|vision models?|foundation models?|tinyml|federated learning|"
           r"resnet|mobilenet|yolo\w*|\bvit\b|diffusion models?|\bdeep\b|autoencoders?|pre[- ]?trained|\btrain(ed|ing)\b|"
           r"learning (models?|algorithms?|systems?)|data[- ]driven|recommend\w*|\bkans?\b|knowledge distillation|on[- ]device|edge ai)")

# ---------------------------------------------------------------- compression techniques (ML sense)
TECH = {
    "Pruning & sparsity": R(
        r"\bprun(e|ed|es|ing)\b|\b(model|network|weight|parameter|llm|attention)s? sparsif\w*|sparsif\w* (of )?(the )?(models?|networks?|weights?|llms?|parameters?|dnns?)|\bsparse (models?|networks?|neural|weights?|training|subnetworks?|llms?|transformers?)|"
        r"lottery tickets?|\bunstructured sparsity|\bstructured sparsity|\bweight sparsity|channel pruning|filter pruning"),
    "Quantization & low-bit": R(
        r"(?<!vector )(?<!vector-)\bquanti[sz](ation|ed|ing|e)\b(?! of (energy|charge|conductance))|\blow[- ]bit\b|"
        r"\b(binary|binarized|binarised|ternary) (neural|networks?|weights?)|\bbnns?\b|\b(int8|int4|fp8|fp16)\b|"
        r"\b(2|3|4|8)[- ]bit\b|mixed[- ]precision|fixed[- ]point (arithmetic|inference|networks?)|\bptq\b|\bqat\b"),
    "Knowledge distillation": R(
        r"knowledge distill\w*|\bdistill(ed|ing|ation)? (knowledge|models?|students?|teachers?|networks?|llms?|language models?|"
        r"versions?|bert|representations?|features?|logits)|teacher[- ]student|student[- ](model|network)s?|"
        r"self[- ]distill\w*|federated distillation|dataset distillation|data[- ]free distillation|\bkd\b|"
        r"(model|ensemble|policy|response|logit|feature|contrastive|online|mutual|cross[- ]modal|progressive|adversarial|"
        r"reverse|bidirectional|selective|multi[- ]teacher|decoupled|relational|hierarchical|layer[- ]wise|attention|"
        r"black[- ]box|white[- ]box) distillation|distillation[- ]based|\bdistil\w*bert|distilled from"),
    "Low-rank & factorization": R(
        r"low[- ]rank (approximation|factori[sz]ation|decomposition|compression|adaptation|matri)|tensor (decomposition|factori[sz]ation|train)|"
        r"(svd|singular value decomposition)[- ]based (compression|pruning|approximation)|(compress\w*|low[- ]rank|weights?)[^.]{0,40}\b(svd|singular value decomposition)|matrix factori[sz]ation (of|for) (weights?|layers?)|weight factori[sz]ation|\blora\b|\bqlora\b"),
    "Compact architectures & NAS": R(
        r"neural architecture search|\bnas\b|lightweight (models?|networks?|neural|architectures?|cnns?|deep|transformers?|frameworks?|detectors?)|"
        r"mobilenet\w*|efficientnet\w*|squeezenet|shufflenet|small language models?|\bslms?\b|compact (models?|networks?|architectures?)|"
        r"tiny (models?|networks?|transformers?)|early[- ]exit\w*|dynamic (inference|networks?)|efficient architectures?"),
    "TinyML (technique unspecified)": R(r"tinyml|tiny machine learning|tiny ml\b"),
    "Communication / update compression": R(
        r"gradient (compression|sparsification|quantization)|communication[- ](compression|efficient)|compressed (gradients?|updates?|communication)|"
        r"(update|uplink|model update) compression|compress(ing|ed)? (the )?(model )?updates"),
    "Generic model compression": R(
        r"model compression|network compression|compress(ed|ing)? (deep |neural |the |large |language |vision )*(models?|networks?|llms?|dnns?|cnns?|transformers?)|"
        r"compression (techniques?|methods?|algorithms?|strateg\w+|schemes?) (for|of|on) (deep|neural|dnn|cnn|llm|language|models?|ai)|"
        r"(llm|dnn|cnn|neural network|model) compression|compressed (llms?|dnns?|cnns?|models?|networks?)"),
}

# Non-ML-compression noise signals
NOISE = {
    "Materials / civil (compressive strength etc.)": R(r"compressive|concrete|mortar|asphalt|cement|axially[- ]compressed|compression (test|behaviou?r|strength)|steel|masonry"),
    "Engines / energy storage": R(r"compression[- ]ignition|compressed air|compressor|combustion|engine|hydrogen storage"),
    "Pharmacology / toxicology": R(r"\brats?\b|\bmice\b|wistar|toxicolog\w*|extract of|oral administration|histopatholog"),
    "Signal / image / data compression": R(r"image compression|video compression|compressed sensing|compressive sensing|data compression|lossy|lossless|codec|bit[- ]?rate|jpeg|point cloud compression|signal compression"),
    "Vector quantization (non-model)": R(r"vector quanti[sz]ation|learning vector quanti|vq[- ]vae|vqgan|codebook"),
    "Medical compression (clinical)": R(r"compression (therapy|stockings?|garments?|bandag\w+|fractures?)|spinal cord compression|chest compressions?|nerve compression"),
}

# ---------------------------------------------------------------- ethical dimensions
ETH = {
    "Fairness & bias": R(
        r"\bfairness\b|fairness[- ]aware|\bunfair\w*|\bfair (models?|classifiers?|representations?|learning|ml|ai|prun\w*|compression|distill\w*|"
        r"quanti\w*|treatment|outcomes?|predictions?|federated)|disparate (impact|effect|accurac\w*|performance)|\bdisparit(y|ies)\b|"
        r"\bdebias\w*|bias mitigation|mitigat\w* (the )?bias|(social|societal|demographic|gender|racial|race|ethnic|algorithmic|group|subgroup|"
        r"stereotyp\w*|harmful|cultural|political|religious|age|skin[- ]tone) bias\w*|bias (amplification|against)|biased (predictions?|outputs?|models?|decisions?)|"
        r"(induce|exacerbate|amplify|increase|introduce)s? (the )?bias|under[- ]?represented|protected (attributes?|groups?)|sensitive (attributes?|groups?)|"
        r"minority (groups?|classes)|demographic (groups?|parity)|equali[sz]ed odds|equal opportunity|\bequit(y|able)\b|"
        r"\bdiscriminat(ion|ory) (against|towards?|based)|non[- ]discriminat\w*|stereotypes?"),
    "Privacy & data protection": R(
        r"\bprivacy\b|privacy[- ]preserving|differential(ly)? privat\w*|\bprivate (data|information|inference|training)|membership inference|model inversion|"
        r"attribute inference|data (leakage|protection|reconstruction attack)|\bleak(age|s)? (of )?(private|sensitive|training)|\bgdpr\b|"
        r"confidential\w*|sensitive (data|information|user)|right to be forgotten|\bunlearn\w*|homomorphic encryption|secure (multi[- ]party|aggregation|inference)"),
    "Security & robustness": R(
        r"adversarial (attacks?|examples?|robustness|perturbations?|training|defen[cs]e)|backdoor\w*|trojan\w*|poisoning|model (stealing|extraction|theft)|"
        r"\bwatermark\w*|intellectual property|ip protection|evasion attacks?|robust(ness)? (to|against) (adversarial|attacks?|perturbations?)|"
        r"certified robustness|jailbreak\w*|\battacks? (on|against) (compressed|pruned|quantized|distilled)"),
    "Safety & harmful content": R(
        r"\btoxic(ity)?\b(?=[^.]{0,80}\b(llms?|language|text|content|generation|outputs?|responses?|models?)\b)|harmful (content|outputs?|responses?|generations?|behaviou?rs?)|"
        r"safety alignment|\bai safety\b|safety[- ]critical|\bsafety (of|risks?|evaluation|benchmarks?|guardrails?|mechanisms?) |hallucinat\w*|"
        r"misinformation|\bguardrails?\b|refusal|\bred[- ]teaming"),
    "Transparency & explainability": R(
        r"explainab\w*|\bxai\b|interpretab\w*|\btransparen(cy|t)\b|explanations?\b|\bshap\b|\blime\b|saliency|grad[- ]?cam|attribution (methods?|maps?)|"
        r"model cards?|datasheets?"),
    "Trustworthiness, accountability & governance": R(
        r"trustworth\w*|responsible (ai|artificial|machine|development|deployment|innovation)|\bethic(s|al)\b|accountab\w*|\bgovernance\b|"
        r"\bregulat(ion|ory|ions)\b|\bai act\b|\baudit\w*|\bcompliance\b|human rights|value[- ]sensitive|human oversight|\btrust\b|\bliability"),
    "Environmental sustainability": R(
        r"\bcarbon\b|\bco2\b|green (ai|computing|machine learning|deep learning|nlp|llms?)|\bsustainab\w*|environmental (impact|footprint|costs?|sustainability|concerns?)|"
        r"\bclimate\b|e[- ]waste|\bemissions?\b|life[- ]cycle assessment"),
    "Social impact, access & inclusion": R(
        r"digital divide|democrati[sz]\w*|\baccessibility\b|low[- ]resource (languages?|settings?|communities|countries|regions|environments)|"
        r"global south|developing (countries|nations|regions)|underserved|\binclusi(on|ve|vity)\b|societal (impact|implications?|benefits?)|"
        r"social (impact|good|implications?)|marginali[sz]ed|rural|low[- ]income|affordab\w*|linguistic diversity"),
}
SOCIAL_NOISE_INCLUSIVE = R(r"inclusive of|all[- ]inclusive")

# ---------------------------------------------------------------- deployment / setting
EDGE_SCOPUS = R(  # replicates the edge block of the Scopus string (TITLE-ABS-KEY)
    r"edge devices?|edge computing|edge ai\b|edge intelligence|edge inference|edge deployment|fog computing|\bon[- ]?device\b|"
    r"embedded systems?|embedded devices?|embedded ai\b|embedded machine learning|microcontrollers?|internet of things|\biot\b|"
    r"mobile devices?|smartphones?|wearables?|resource[- ]constrained|resource[- ]limited|low[- ]power|tinyml|tiny machine learning|ml sensors?")
DEPLOY = {
    "Microcontrollers / TinyML": R(r"microcontrollers?|\bmcus?\b|tinyml|tiny machine learning|tiny ml\b|arduino|cortex[- ]m|esp32|stm32|\bkb of (ram|memory|flash)|kilobytes?"),
    "Mobile & wearable": R(r"smartphones?|mobile (devices?|phones?|platforms?|apps?|applications?|computing|terminals?)|\bandroid\b|\bios\b|wearables?|smart ?watch\w*|hearables?"),
    "Edge / IoT / embedded (general)": R(
        r"edge[- ](devices?|computing|ai\b|intelligence|inference|servers?|platforms?|deployment|deployed|hardware|environments?|cloud|based|enabled|native|gateways?|ml\b)|(at|on) the edge\b|\bon[- ]?device\b|"
        r"embedded (systems?|devices?|platforms?|hardware|ai)|\biot\b|internet of things|\bfog\b|raspberry pi|jetson|\bfpgas?\b|resource[- ](constrained|limited)|"
        r"low[- ]power (devices?|hardware|platforms?)|\bsensors? nodes?"),
    "Cloud / server / data centre": R(r"\bcloud\b|data ?cent(er|re)s?|\bgpus? clusters?|inference servers?|serving (systems?|llms?)"),
}
FEDERATED = R(r"federated|\bfl\b(?=[^a-z])|split learning|swarm learning")

# ---------------------------------------------------------------- modality / model family
MODALITY = {
    "Language / LLMs": R(r"\bllms?\b|language models?|\bnlp\b|natural language|\bbert\b|\bgpt\w*|\bllama\w*|text (classification|generation)|\bslms?\b|machine translation|chatbots?|question answering"),
    "Vision": R(r"\bimages?\b|\bvision\b|visual|\bcnns?\b|convolutional|object detection|segmentation|\bvit\b|vision transformers?|resnet\w*|yolo\w*|face|video|imagenet|cifar"),
    "Speech & audio": R(r"\bspeech\b|\baudio\b|keyword spotting|speaker|acoustic|\basr\b|sound"),
    "Multimodal / VLMs": R(r"multi[- ]?modal|vision[- ]language|\bvlms?\b|\bclip\b|text[- ]to[- ]image|image[- ]text"),
    "Graphs": R(r"\bgraphs?\b|\bgnns?\b|graph neural"),
    "Time series, sensor & tabular": R(r"time[- ]series|\btabular\b|sensor data|\becg\b|\beeg\b|accelerometer|activity recognition|\bcsi\b|signals?\b"),
}

# ---------------------------------------------------------------- application domain
DOMAIN = {
    "Healthcare & medicine": R(r"medical|health\w*|clinical|patients?|disease|diagnos\w*|hospital|\becg\b|\beeg\b|radiolog\w*|cancer|tumou?r|biomedical"),
    "Face & biometrics": R(r"\bfac(e|ial)\b|biometric\w*|person re[- ]?identification|fingerprint|iris recognition|gender classification"),
    "Autonomous systems & transport": R(r"autonomous (driving|vehicles?|systems?)|self[- ]driving|vehicular|\buavs?\b|drones?|robot\w*|traffic|transportation"),
    "Cybersecurity applications (IDS, malware)": R(r"intrusion detection|\bids\b|malware|anomaly detection|cyber[- ]?attacks?|phishing|spam|network traffic"),
    "Finance & e-commerce": R(r"financ\w*|credit|banking|fraud|e[- ]commerce|recommend\w* systems?|recommendation"),
    "Smart cities, industry & energy": R(r"smart (cit\w+|grid|home|buildings?|manufacturing|factor\w+)|industrial|industry 4|manufacturing|fault diagnosis|predictive maintenance|power (grid|system)"),
    "Agriculture & environment monitoring": R(r"agricultur\w*|crops?|plant disease|leaf disease|farming|wildlife|forest|environmental monitoring"),
    "Education": R(r"\beducation\w*|students' |learners|teaching|classroom"),
}

# ---------------------------------------------------------------- research type (Wieringa / Petersen)
SURVEY = R(r"\bsurvey\b|systematic (literature )?review|literature review|scoping review|\boverview\b|state[- ]of[- ]the[- ]art review|mapping study|\btutorial\b|comprehensive review|\breview (of|on)\b")
POSITION = R(r"position paper|\bwe argue\b|\bperspective\b|vision paper|\bthis (essay|commentary|chapter) (discusses|explores|argues)|\bwe discuss\b|\bconceptual (framework|analysis)\b|philosoph\w*|\bwe reflect\b|\bcall for\b")
EVAL = R(r"empirical (study|analysis|evaluation|investigation)|\bwe (investigate|examine|analy[sz]e|study|evaluate|assess|measure|quantify|characteri[sz]e|benchmark|explore|reveal|find|uncover|show that)\b|"
         r"\bimpact of\b|\beffects? of\b|\bbenchmark(ing)?\b|case study|comparative (study|analysis|evaluation)|our (findings|analysis|results) (show|reveal|suggest|indicate)")
PROPOSE = R(r"\bwe (propose|present|introduce|develop|design|devise)\b|\b(this|the) (paper|work|study|article) (proposes|presents|introduces|develops)|\bnovel\b|\bproposed (method|approach|framework|scheme|algorithm|model|system)")


# ---------------------------------------------------------------- strong (substantive) cues per ethical dimension
ETH_STRONG = {
    "Fairness & bias": ETH["Fairness & bias"],
    "Privacy & data protection": R(r"membership inference|model inversion|attribute inference|differential(ly)? privat\w*|\bleak\w*|privacy (risks?|leakage|budget|guarantees?|analysis|attacks?|threats?|loss|vulnerabilit\w*|protection)|"
                                   r"\bunlearn\w*|right to be forgotten|\bgdpr\b|data reconstruction|reconstruction attacks?|homomorphic|secure (aggregation|inference|multi)"),
    "Security & robustness": ETH["Security & robustness"],
    "Safety & harmful content": ETH["Safety & harmful content"],
    "Transparency & explainability": R(r"explainab\w*|interpretab\w*|\bxai\b|\bshap\b|\blime\b|grad[- ]?cam|saliency|model cards?"),
    "Trustworthiness, accountability & governance": R(r"trustworth\w*|responsible (ai|artificial|machine|development|deployment)|\bethic(s|al)\b|accountab\w*|\bgovernance\b|\bregulat(ion|ory)\b|\bai act\b|\baudit\w*"),
    "Environmental sustainability": R(r"\bcarbon\b|\bco2\b|\bemissions?\b|green (ai|computing|machine learning|deep learning|nlp|llms?)|environmental (impact|footprint|costs?)|\bfootprints?\b|life[- ]cycle"),
    "Social impact, access & inclusion": R(r"digital divide|democrati[sz]\w*|low[- ]resource (languages?|settings?|communities|countries|regions)|\baccessibility\b|global south|underserved|inclusion|inclusivity|developing (countries|nations)|affordab\w*"),
}
FL_CLIENT_FAIR = R(r"(client|participant|contribution|incentive|collaborative|performance)[- ]?(level )?fairness|fair(ness)? (among|across|between) (clients|participants|devices)|fair (aggregation|incentive|contribution|reward)")
SOCIAL_FAIR = R(r"demographic|gender|racial|\brace\b|ethnic|skin|sensitive attribute|protected (attribute|group)|group fairness|social bias|stereotyp|under[- ]?represented|minorit|\bage\b|disparate impact|equalized odds|debias|bias")

# ---------------------------------------------------------------- role of compression (how compression relates to the ethical dimension)
C = r"(compress\w*|prun\w*|quanti[sz]\w*|distill\w*|sparsi\w*|low[- ]bit|binari[sz]\w*|tinyml|small language models?|slms?|lightweight models?)"
CM = r"(compressed|pruned|quanti[sz]ed|distilled|sparse|low[- ]bit|binari[sz]ed|small|smaller|lightweight|tiny|efficient)"
EW = r"(fair\w*|bias\w*|privacy|private|robust\w*|trust\w*|safe\w*|toxic\w*|explainab\w*|interpretab\w*|ethic\w*|carbon|energy|sustainab\w*|green|disparit\w*|disparate|leak\w*|membership|security|secure|vulnerab\w*|alignment|hallucinat\w*|truthful\w*|forget\w*|calibration|uncertaint\w*)"
ROLE_ATTACK = R(r"(attack\w*|stealing|extraction|theft|backdoor\w*|trojan\w*|exploit\w*|vulnerab\w*|threat\w*)[^.]{0,80}\b" + C + r"|\b" + C + r"[^.]{0,80}(attack\w*|stealing|theft|backdoor\w*|vulnerab\w*|exploit\w*)")
ROLE_IMPACT = R(r"(impact|effect|influence|costs?|consequences?|implications?|role)s? of (model |network |llm |weight |post[- ]training |knowledge )?" + C +
                r"|\b" + C + r"\b[^.]{0,40}\b(affects?|impacts?|harms?|degrades?|exacerbates?|amplif\w+|induces?|hurts?|worsens?|compromises?|erodes?|preserves? or|alters?|changes?)\b[^.]{0,40}" + EW +
                r"|\b" + EW + r"\b[^.]{0,30}\bof (the )?" + CM + r" (models?|networks?|llms?|language models?|dnns?|cnns?|transformers?|students?|vision)" +
                r"|\b" + CM + r" (models?|networks?|llms?|language models?|students?)\b[^.]{0,40}\b(exhibit|show|suffer|retain|lose|forget|become|are (more|less))" +
                r"|what (do|does) (compressed|pruned|quantized|distilled)|hidden costs?|do(es)? (compression|pruning|quantization|distillation) (affect|hurt|harm|preserve|improve)|(when|does) (compression|pruning|quantization) meets?")
ROLE_AWARE = R(r"(fair\w*|fairness[- ]aware|bias[- ]aware|privacy[- ]preserving|privacy[- ]aware|differentially[- ]private|private|robust(ness)?[- ]aware|robust|trustworthy|responsible|secure|green|carbon[- ]aware|energy[- ]aware|explainable|interpretable|safety[- ]aware|safe|ethical)[- ]"
               r"(model |network |llm |neural |federated |knowledge )?(compression|pruning|quantization|distillation)"
               r"|\b(compression|pruning|quantization|distillation)\b[^.]{0,50}\b(preserv\w+|maintain\w*|improv\w+|mitigat\w+|ensur\w+|guarantee\w*|enhanc\w+|balanc\w+|jointly|while)\b[^.]{0,40}" + EW +
               r"|\b" + EW + r"[- ]?(constrained|preserving|aware|guaranteed)\b[^.]{0,30}\b(compression|pruning|quantization|distillation)")
ROLE_INSTRUMENT = R(r"(unlearn\w*|debias\w*|bias mitigation|defen[cs]e\w*|defend\w*|mitigat\w* (the )?(bias|attack|backdoor|leak|privacy)|watermark\w*|interpretab\w*|explainab\w*|explanations?|remov\w* (the )?backdoor\w*|privacy protection|purif\w*)[^.]{0,80}\b(via|using|through|by|based on|with)\b[^.]{0,30}" + C +
                    r"|\b" + C + r"[^.]{0,30}\b(as|for) (a )?(defen[cs]e|unlearning|debiasing|interpretab\w*|explanation|privacy protection|watermark\w*|bias mitigation)")
ROLE_ENABLER = R(r"(on[- ]?device|locally|local (inference|processing|deployment)|without (sending|transmitting|uploading)|offline|keep\w* (the )?data|edge)[^.]{0,80}(privacy|private|confidential)"
                 r"|(privacy|private|confidential)[^.]{0,80}(on[- ]?device|locally|local (inference|processing|deployment)|edge devices?|offline)"
                 r"|(carbon|emissions?|footprint|green|sustainab\w*|environmental)[^.]{0,80}" + C + r"|\b" + C + r"[^.]{0,80}(carbon|emissions?|footprint|green ai|sustainab\w*|environmental)"
                 r"|(democrati[sz]\w*|accessib\w*|low[- ]resource|digital divide|affordab\w*|underserved|rural|inclusi\w*)")

# XAI used as a technical criterion for compression (not an ethical goal)
XAI_AS_TOOL = R(r"(explanation|explainab\w*|interpretab\w*|xai|lrp|relevance|attribution|shap|grad[- ]?cam|saliency)[- ]?(based|guided|driven|aware|informed)?[- ](pruning|compression|distillation|quantization)|"
                r"(pruning|compression|distillation|quantization) (by|via|using|through|based on|guided by) (explain\w*|interpretab\w*|xai|lrp|relevance|attribution|shap|grad[- ]?cam|saliency)|pruning by explaining")
