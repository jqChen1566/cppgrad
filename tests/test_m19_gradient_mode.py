"""Regression tests for the angular-momentum aware CPP gradient mode.

Reverse-mode differentiation of the moment-table kernel is
memory-prohibitive for l >= 3 shells (CaH 1f: >30 min and ~125 GB on the
first compile), so cpp_gradient dispatches such bases to forward mode by
default.  These tests pin that dispatch and check the forward gradient
against central differences on a minimal f-f basis.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cppgrad.core import (
    Basis,
    CART_COMPONENTS,
    Shell,
    cpp_gradient,
    finite_difference,
    max_angular_momentum,
    resolve_gradient_mode,
)

SLOW = os.environ.get("CPPGRAD_SLOW", "") == "1"


def _basis(atoms, spec):
    shells = [
        Shell(atom, l, np.asarray(exps), np.ones((1, len(exps))))
        for atom, l, exps in spec
    ]
    aos = []
    idx = 0
    for si, sh in enumerate(shells):
        for ic in range(sh.coeffs.shape[0]):
            for comp in CART_COMPONENTS[sh.l]:
                aos.append((si, ic, comp, idx))
                idx += 1
    return Basis(atoms, shells, aos)


def _cah_1f():
    """CaH 6s4p2d1f (metal) plus a 2s1p hydrogen basis, nao = 45."""
    atoms = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.9]])
    s = [3.0, 1.0, 0.3, 0.1, 0.05, 0.025]
    p = [1.0, 0.3, 0.1, 0.03]
    spec = [(0, 0, [e]) for e in s]
    spec += [(0, 1, [e]) for e in p]
    spec += [(0, 2, [1.0]), (0, 2, [0.15]), (0, 3, [0.4883])]
    spec += [(1, 0, [13.0]), (1, 0, [1.9]), (1, 1, [0.6])]
    return _basis(atoms, spec)


def _ff_min():
    """Two atoms with one s and one f shell each, nao = 22."""
    atoms = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.2]])
    spec = [
        (0, 0, [3.0]), (0, 3, [0.4883]),
        (1, 0, [1.0]), (1, 3, [0.4883]),
    ]
    return _basis(atoms, spec)


def _random_density(nao, seed=7):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((nao, 2))
    pmat = c @ c.T
    pmat /= np.trace(pmat) / 3.0
    return 0.5 * pmat, 0.5 * pmat


def test_cah_1f_auto_uses_forward():
    basis = _cah_1f()
    assert len(basis.aos) == 45
    assert max_angular_momentum(basis) == 3
    assert resolve_gradient_mode(basis, "auto") == "forward"
    assert resolve_gradient_mode(basis, "forward") == "forward"


def test_reverse_refused_for_f():
    basis = _cah_1f()
    with pytest.raises(ValueError, match="l >= 3"):
        resolve_gradient_mode(basis, "reverse")
    with pytest.raises(ValueError):
        resolve_gradient_mode(basis, "invalid")


def test_low_l_keeps_reverse():
    atoms = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.8]])
    spec = [(0, 0, [3.0]), (0, 1, [1.0]), (0, 2, [1.0]), (1, 0, [1.0])]
    basis = _basis(atoms, spec)
    assert max_angular_momentum(basis) == 2
    assert resolve_gradient_mode(basis, "auto") == "reverse"


@pytest.mark.skipif(not SLOW, reason="set CPPGRAD_SLOW=1 for the forward FD check")
def test_forward_gradient_matches_fd_small_f():
    basis = _ff_min()
    geom = np.asarray(basis.atoms)
    nao = len(basis.aos)
    assert nao == 22
    dma, dmb = _random_density(nao)
    args = (3.06, 1.0 / 1.53 ** 2, 1, [0, 1], [2.0, 1.0])
    grad = np.asarray(cpp_gradient(
        geom, dma, dmb, basis, 0, *args, mode="auto"))
    fd = np.asarray(finite_difference(
        geom, dma, dmb, basis, 0, *args, step=1.0e-4,
        coords=[(0, 2), (1, 2)],
    ))
    assert abs(grad[0, 2] - fd[0, 2]) < 1.0e-8
    assert abs(grad[1, 2] - fd[1, 2]) < 1.0e-8
    assert abs(grad[0, 2] + grad[1, 2]) < 1.0e-10
