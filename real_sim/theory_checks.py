"""Checks for the explicitly scoped actuator lemma in THEORY_BOUND_REPAIR.md.

Numerical regression checks supplement the algebraic proof, not replace it.
"""
from __future__ import annotations
import numpy as np


def actuator_errors(commands, z0, beta):
    z = np.asarray(z0, float).copy()
    errors = []
    for q in np.asarray(commands):
        z = beta*z + (1-beta)*q
        errors.append(np.linalg.norm(z-q))
    return np.array(errors)


def discounted_lag_bound(commands, z0, beta, gamma):
    """Finite-horizon normalized sum upper bound; omits only nonnegative tail terms."""
    q = np.asarray(commands, float)
    if not (0 <= beta < 1 and 0 < gamma < 1) or not len(q):
        raise ValueError('Require nonempty commands, beta in [0,1), gamma in (0,1)')
    initial = np.linalg.norm(np.asarray(z0)-q[0])
    changes = np.linalg.norm(np.diff(q, axis=0), axis=-1)
    weighted_changes = (1-gamma)*np.sum(gamma**np.arange(1,len(q))*changes)
    return beta*((1-gamma)*initial + weighted_changes)/(1-gamma*beta)
