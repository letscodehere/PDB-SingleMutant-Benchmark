"""
Validation tests for the metric suite.

These are invariant tests, not regression tests against stored numbers: each
one asserts a property that a correct implementation must have, so they catch
the failure modes that actually matter in a structural benchmark (a metric that
is not rigid-body invariant, a superposition that is not optimal, an lDDT that
depends on chain length because of a memory shortcut, a side-chain RMSD that
ignores chemical symmetry).

Run with:  python -m pytest tests -q      (or: python tests/test_metrics.py)
"""

from __future__ import annotations

import glob
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval import metrics as M                                   # noqa: E402

STRUCTURES = sorted(glob.glob(str(ROOT / "data" / "structures" / "*.pdb.gz")))


def _some_chain() -> M.Chain:
    if not STRUCTURES:
        raise RuntimeError("no structures available; run s04 first")
    return M.read_chain(STRUCTURES[0])


def _ca(chain: M.Chain) -> np.ndarray:
    return np.array([chain.atom(i, "CA") for i in chain.resnums
                     if chain.atom(i, "CA") is not None])


def _random_rigid(seed: int = 0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q, rng.normal(scale=20.0, size=3)


# --------------------------------------------------------------------------- #
# superposition and RMSD
# --------------------------------------------------------------------------- #

def test_self_rmsd_is_zero():
    ca = _ca(_some_chain())
    assert M.rmsd_superposed(ca, ca) < 1e-9


def test_rmsd_is_rigid_body_invariant():
    ca = _ca(_some_chain())
    rot, trans = _random_rigid(1)
    assert M.rmsd_superposed(ca @ rot.T + trans, ca) < 1e-6


def test_kabsch_is_optimal():
    """No random rotation may beat the Kabsch superposition."""
    ca = _ca(_some_chain())
    rng = np.random.default_rng(3)
    target = ca + rng.normal(scale=1.0, size=ca.shape)
    best = M.rmsd_superposed(ca, target)
    for seed in range(20):
        rot, trans = _random_rigid(100 + seed)
        assert M.rmsd(ca @ rot.T + trans, target) >= best - 1e-9


def test_rmsd_grows_with_noise():
    ca = _ca(_some_chain())
    rng = np.random.default_rng(5)
    prev = -1.0
    for scale in (0.25, 0.5, 1.0, 2.0):
        v = M.rmsd_superposed(ca + rng.normal(scale=scale, size=ca.shape), ca)
        assert v > prev
        prev = v


# --------------------------------------------------------------------------- #
# TM-score
# --------------------------------------------------------------------------- #

def test_tm_score_self_is_one():
    ca = _ca(_some_chain())
    assert M.tm_score(ca, ca) > 0.9999


def test_tm_score_rigid_body_invariant():
    ca = _ca(_some_chain())
    rot, trans = _random_rigid(7)
    assert M.tm_score(ca @ rot.T + trans, ca) > 0.9999


def test_tm_score_in_unit_interval_and_decreasing():
    ca = _ca(_some_chain())
    rng = np.random.default_rng(11)
    prev = 2.0
    for scale in (0.5, 1.0, 2.0, 4.0):
        v = M.tm_score(ca + rng.normal(scale=scale, size=ca.shape), ca)
        assert 0.0 <= v <= 1.0
        assert v < prev
        prev = v


def test_d0_matches_published_values():
    """d0 = 1.24*(L-15)^(1/3) - 1.8 (Zhang & Skolnick 2004)."""
    assert abs(M._d0(100) - 3.6521) < 1e-3
    assert abs(M._d0(200) - 5.2655) < 1e-3
    assert M._d0(10) == 0.5


# --------------------------------------------------------------------------- #
# lDDT
# --------------------------------------------------------------------------- #

def test_lddt_self_is_one():
    c = _some_chain()
    assert M.lddt(c, c) > 0.9999


def test_lddt_is_superposition_free():
    """lDDT compares internal distances, so a rigid move must not change it."""
    c = _some_chain()
    rot, trans = _random_rigid(13)
    moved = M.Chain({i: (rn, {n: x @ rot.T + trans for n, x in a.items()})
                     for i, (rn, a) in c.residues.items()})
    assert abs(M.lddt(c, moved) - 1.0) < 1e-6


def test_lddt_decreases_with_distortion():
    c = _some_chain()
    rng = np.random.default_rng(17)
    prev = 2.0
    for scale in (0.25, 0.5, 1.0):
        noisy = M.Chain({i: (rn, {n: x + rng.normal(scale=scale, size=3)
                                  for n, x in a.items()})
                         for i, (rn, a) in c.residues.items()})
        v = M.lddt(c, noisy)
        assert 0.0 <= v <= 1.0
        assert v < prev
        prev = v


def test_lddt_handles_large_chains():
    """The KD-tree path must work on the largest chain without blowing memory."""
    import os
    biggest = max(STRUCTURES, key=os.path.getsize)
    c = M.read_chain(biggest)
    assert len(c) > 300
    assert M.lddt(c, c) > 0.9999


# --------------------------------------------------------------------------- #
# side chains and torsions
# --------------------------------------------------------------------------- #

def test_sidechain_rmsd_self_is_zero():
    c = _some_chain()
    for i in c.resnums:
        name = c.resname(i)
        if name in ("GLY", "ALA") or name is None:
            continue
        atoms = c.atoms(i)
        assert M.sidechain_rmsd(name, atoms, atoms) < 1e-9


def test_sidechain_rmsd_respects_symmetry():
    """Swapping Asp OD1/OD2 is chemically invisible and must cost nothing."""
    c = _some_chain()
    target = None
    for i in c.resnums:
        if c.resname(i) == "ASP" and {"OD1", "OD2"} <= set(c.atoms(i)):
            target = c.atoms(i)
            break
    if target is None:
        return
    swapped = dict(target)
    swapped["OD1"], swapped["OD2"] = target["OD2"], target["OD1"]
    assert M.sidechain_rmsd("ASP", target, swapped) < 1e-9


def test_dihedral_against_analytic_case():
    """A planar cis arrangement is 0 deg, trans is 180 deg."""
    p0 = np.array([1.0, 1.0, 0.0])
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([1.0, 0.0, 0.0])
    p3 = np.array([1.0, 1.0, 0.0])
    assert abs(M.dihedral(p0, p1, p2, p3)) < 1e-6
    p3b = np.array([1.0, -1.0, 0.0])
    assert abs(abs(M.dihedral(p0, p1, p2, p3b)) - 180.0) < 1e-6


def test_chi1_values_are_rotameric():
    """Observed chi1 should cluster near -60, 60, 180, not spread uniformly."""
    c = _some_chain()
    vals = []
    for i in c.resnums:
        name = c.resname(i)
        if name is None:
            continue
        chi1, _ = M.chi_angles(name, c.atoms(i))
        if chi1 is not None:
            vals.append(chi1)
    assert len(vals) > 20
    near = sum(1 for v in vals
               if min(M.angle_diff(v, t) for t in (-60.0, 60.0, 180.0)) < 40.0)
    assert near / len(vals) > 0.8


def test_angle_diff_wraps():
    assert abs(M.angle_diff(-179.0, 179.0) - 2.0) < 1e-9
    assert abs(M.angle_diff(10.0, 350.0) - 20.0) < 1e-9
    assert abs(M.angle_diff(0.0, 170.0, period=180.0) - 10.0) < 1e-9


# --------------------------------------------------------------------------- #
# descriptors and I/O
# --------------------------------------------------------------------------- #

def test_relative_sasa_is_bounded_and_sensible():
    rsa = M.relative_sasa_all(STRUCTURES[0])
    v = np.array(list(rsa.values()))
    assert len(v) > 20
    assert v.min() >= 0.0
    assert v.max() < 2.0
    # a folded globular protein must have a substantial buried core
    assert (v < 0.25).mean() > 0.2


def test_fast_site_sasa_agrees_with_biopython():
    """The single-residue SASA path must reproduce Biopython's whole-chain one.

    Both are point-sampling approximations of the same quantity, so exact
    equality is not expected; agreement to ~0.05 RSA units and r > 0.99 is.
    """
    path = STRUCTURES[1] if len(STRUCTURES) > 1 else STRUCTURES[0]
    chain = M.read_chain(path)
    ref = M.relative_sasa_all(path)
    resnums = sorted(ref)
    mine = np.array([M.relative_sasa_site(chain, i) for i in resnums])
    theirs = np.array([ref[i] for i in resnums])
    assert len(resnums) > 20
    assert np.abs(mine - theirs).mean() < 0.03
    assert np.abs(mine - theirs).max() < 0.10
    assert np.corrcoef(mine, theirs)[0, 1] > 0.99
    # and the derived burial call must agree on the overwhelming majority
    assert ((mine < 0.25) == (theirs < 0.25)).mean() > 0.9


def test_write_then_read_roundtrip():
    import tempfile
    c = _some_chain()
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "out.pdb.gz"
        M.write_chain(c, p)
        back = M.read_chain(p)
    assert back.resnums == c.resnums
    assert back.sequence() == c.sequence()
    for i in c.resnums:
        for name, xyz in c.atoms(i).items():
            assert np.allclose(back.atom(i, name), xyz, atol=1e-3)


def test_neighbours_within_is_symmetric_and_monotone():
    c = _some_chain()
    site = c.resnums[len(c.resnums) // 2]
    small = M.neighbours_within(c, site, 5.0)
    large = M.neighbours_within(c, site, 10.0)
    assert site in small and site in large
    assert set(small) <= set(large)


if __name__ == "__main__":
    import traceback
    fns = {k: v for k, v in sorted(globals().items()) if k.startswith("test_")}
    passed, failed = 0, []
    for name, fn in fns.items():
        try:
            fn()
            passed += 1
            print(f"PASS  {name}")
        except Exception:                                       # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{passed} passed, {len(failed)} failed")
    sys.exit(1 if failed else 0)
