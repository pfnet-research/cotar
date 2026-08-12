"""
Predictor interface for COTAR.

This reduced release exposes only the neural COTAR predictor.

Example:
    >>> from cotar import COTAR
    >>> cotar = COTAR.from_pretrained()
    >>> result = cotar.predict(mol)
"""

from cotar.predictors.cotar import COTAR

__all__ = ["COTAR"]
