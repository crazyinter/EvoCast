"""Amino-acid vocabulary and three-letter to one-letter conversion."""
from __future__ import annotations

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"

_THREE_TO_ONE = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}


def three_to_one(three: str) -> str:
    """Convert a three-letter amino-acid code to its one-letter form."""
    if three not in _THREE_TO_ONE:
        raise KeyError(f"Unknown amino-acid code: {three}")
    return _THREE_TO_ONE[three]
