from __future__ import annotations

import re
from typing import Sequence


_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def extract_floats(s: str) -> list[float]:
    out: list[float] = []
    for m in _FLOAT_RE.finditer(s):
        try:
            out.append(float(m.group(0)))
        except ValueError:
            continue
    return out


def numbers_pairing_compatible(norm_a: str, norm_b: str, rel_tol: float, abs_tol: float) -> bool:
    """True if numeric tokens are pairwise close (same count) or neither has numbers."""
    fa = extract_floats(norm_a)
    fb = extract_floats(norm_b)
    if not fa and not fb:
        return True
    if len(fa) != len(fb):
        return False
    for a, b in zip(fa, fb, strict=True):
        lim = max(abs_tol, rel_tol * max(abs(a), abs(b), 1e-9))
        if abs(a - b) > lim:
            return False
    return True


def numbers_value_mismatch(norm_a: str, norm_b: str, rel_tol: float, abs_tol: float) -> bool:
    """True when both strings contain numbers but at least one pair differs beyond tolerance."""
    fa = extract_floats(norm_a)
    fb = extract_floats(norm_b)
    if not fa or not fb:
        return False
    if len(fa) != len(fb):
        return True
    for a, b in zip(fa, fb, strict=True):
        lim = max(abs_tol, rel_tol * max(abs(a), abs(b), 1e-9))
        if abs(a - b) > lim:
            return True
    return False
