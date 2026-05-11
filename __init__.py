# -*- coding: utf-8 -*-
"""Dual-Verify: 双模型校验框架"""

from core.verifier import DualVerifier, Verdict, VerificationResult
from core.comparator import OutputComparator
from core.scorer import ConfidenceScorer
from models.caller import ModelCaller, ModelConfig

__version__ = "0.1.0"
__all__ = [
    "DualVerifier", "Verdict", "VerificationResult",
    "OutputComparator", "ConfidenceScorer",
    "ModelCaller", "ModelConfig",
]
