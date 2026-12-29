"""Reference implementation of the measurement protocol and decision rule of the paper.

Modules
    model       numpy-only MLP, pruning and quantization, gradient-x-input attributions
    metrics     paired cells, group harms, disparity, flip rates, agreement, faithfulness
    confidence  Dirichlet confidence Conf(c), frequentist comparison, three-way decision
    evaluate    assembles the paired evaluation of all candidates from device outputs
"""
__all__ = ["model", "metrics", "confidence", "evaluate"]
