"""
Mutant-structure prediction methods that run on commodity CPU.

All of them take (wild-type chain, site, target residue type) and return a
predicted mutant chain.  All of them keep the wild-type backbone fixed; they
differ only in how the new side chain -- and optionally its neighbours -- is
placed.  That shared restriction is deliberate: it isolates the side-chain
placement problem, and the magnitude of backbone change that the methods cannot
capture is measured separately by the null baseline.

Methods
-------
null_wt         Wild-type coordinates returned unchanged, with the mutated
                residue truncated to the atoms that the mutant residue also
                has.  This is the "do nothing" control: because a point mutant
                is globally almost identical to its wild type, this baseline
                sets the score that any method must beat for its predictions to
                mean anything.
graft_modal     Graft the most populated rotamer of the target residue type.
                Ignores the environment entirely -- a naive mutation model.
graft_wt_chi    Graft the template whose chi1/chi2 best match the *wild-type*
                residue's own torsions.  Tests the hypothesis that a mutated
                side chain simply keeps the rotamer of the residue it replaced.
rotamer_scan    Score every template of the target type with a soft-sphere
                repulsion term against the fixed environment plus a rotamer
                prior, and keep the best.  A minimal SCWRL/FoldX-style model.
rotamer_repack  rotamer_scan, then iteratively re-select rotamers for all
                neighbouring residues within REPACK_RADIUS, three passes,
                minimising the same energy.  Models the induced repacking that
                the single-residue methods cannot.

Energy
------
    E = sum_{i in moved, j in fixed} w_rep * max(0, d_ij^min - d_ij)^2
        - w_prior * log p(rotamer)

with d^min = 0.85 * (vdW_i + vdW_j), a soft-sphere form standard in side-chain
packing.  Intra-residue pairs separated by fewer than three bonds are not
enumerated (the template geometry is experimental and therefore already
self-consistent).  Weights are fixed a priori, not fitted to the test split.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval import metrics as M                                   # noqa: E402

W_REP = 1.0
W_PRIOR = 0.5
CLASH_SCALE = 0.85
REPACK_RADIUS = 6.0
REPACK_PASSES = 3
ENV_RADIUS = 12.0

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90}

ONE_TO_THREE = {v: k for k, v in M.THREE_TO_ONE.items()}


def _radius(atom_name: str) -> float:
    el = "SE" if atom_name.startswith("SE") else atom_name[0]
    return VDW.get(el, 1.70)


# --------------------------------------------------------------------------- #
# library
# --------------------------------------------------------------------------- #

class RotamerLibrary:
    def __init__(self, path: str | pathlib.Path):
        blob = np.load(path, allow_pickle=False)
        self.templates: dict[str, list[dict]] = collections.defaultdict(list)
        for line in blob["index"]:
            tag, res, w1, w2, prior, pop = str(line).split("\t")
            self.templates[res].append({
                "tag": tag,
                "well": (int(w1), int(w2)),
                "prior": float(prior),
                "population": int(pop),
                "names": [str(x) for x in blob[f"names::{tag}"]],
                "local": np.asarray(blob[f"coords::{tag}"], dtype=float),
            })
        for res in self.templates:
            self.templates[res].sort(key=lambda t: -t["prior"])

        # Backbone-conditioned prior, p(rotamer well | residue, backbone bin),
        # written beside the templates by stage 7.  Absent for libraries built
        # before that stage was extended, in which case the unconditional
        # prior is used and the backbone-dependent methods fall back to their
        # backbone-independent counterparts.
        self.bb_prior: dict[str, float] = {}
        bb_path = pathlib.Path(path).with_name("rotamer_prior_bb.json")
        if bb_path.exists():
            raw = json.loads(bb_path.read_text(encoding="utf-8"))
            self.bb_prior = {k: v["prior"] for k, v in raw.items()}

    def for_residue(self, resname: str) -> list[dict]:
        return self.templates.get(resname, [])

    def prior_given_backbone(self, resname: str, ss: str, well) -> float | None:
        """p(rotamer well | residue type, backbone bin), or None if unseen."""
        if not self.bb_prior:
            return None
        return self.bb_prior.get(f"{resname}|{ss}|{well[0]}|{well[1]}")


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #

def local_frame(n, ca, c):
    e1 = n - ca
    e1 = e1 / np.linalg.norm(e1)
    v = c - ca
    e3 = np.cross(e1, v)
    e3 = e3 / np.linalg.norm(e3)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3]), ca


def graft(template: dict, backbone: dict[str, np.ndarray]
          ) -> dict[str, np.ndarray] | None:
    """Place a template side chain on a target backbone (N, CA, C)."""
    if not all(a in backbone for a in ("N", "CA", "C")):
        return None
    rot, origin = local_frame(backbone["N"], backbone["CA"], backbone["C"])
    xyz = template["local"] @ rot + origin
    return dict(zip(template["names"], xyz))


def copy_chain(chain: M.Chain) -> M.Chain:
    return M.Chain({i: (rn, {n: x.copy() for n, x in ats.items()})
                    for i, (rn, ats) in chain.residues.items()})


def backbone_of(chain: M.Chain, site: int) -> dict[str, np.ndarray]:
    return {n: x for n, x in chain.atoms(site).items() if n in M.BACKBONE}


# --------------------------------------------------------------------------- #
# energy
# --------------------------------------------------------------------------- #

def _env_atoms(chain: M.Chain, exclude: set[int], centre: np.ndarray,
               radius: float = ENV_RADIUS
               ) -> tuple[np.ndarray, np.ndarray]:
    xyz, rad = [], []
    for i, (_rn, ats) in chain.residues.items():
        for name, pos in ats.items():
            if i in exclude and name not in M.BACKBONE:
                continue
            xyz.append(pos)
            rad.append(_radius(name))
    if not xyz:
        return np.zeros((0, 3)), np.zeros(0)
    xyz_a = np.asarray(xyz)
    rad_a = np.asarray(rad)
    keep = np.linalg.norm(xyz_a - centre, axis=1) <= radius
    return xyz_a[keep], rad_a[keep]


def clash_energy(moved: dict[str, np.ndarray], env_xyz: np.ndarray,
                 env_rad: np.ndarray) -> float:
    if not moved or len(env_xyz) == 0:
        return 0.0
    names = list(moved)
    pos = np.array([moved[n] for n in names])
    rad = np.array([_radius(n) for n in names])
    d = np.linalg.norm(pos[:, None, :] - env_xyz[None, :, :], axis=-1)
    dmin = CLASH_SCALE * (rad[:, None] + env_rad[None, :])
    viol = np.clip(dmin - d, 0.0, None)
    return float(W_REP * (viol ** 2).sum())


#: Atom-level hydrophobicity used by the solvation term.  Positive means the
#: atom prefers to be buried, negative means it prefers solvent.  The scale is
#: deliberately crude -- carbon and sulphur bury, nitrogen and oxygen do not --
#: because the question being asked is whether *any* environment term beyond
#: hard-sphere repulsion improves rotamer selection, not whether a particular
#: solvation model is accurate.
BURY_PREF = {"C": 1.0, "S": 1.0, "SE": 1.0, "N": -1.0, "O": -1.0}
W_SOLV = 0.35
BURY_RADIUS = 6.5


def burial_counts(moved: dict[str, np.ndarray],
                  env_xyz: np.ndarray) -> np.ndarray:
    """Neighbour-atom count within BURY_RADIUS of each placed atom."""
    if not moved or len(env_xyz) == 0:
        return np.zeros(len(moved))
    pos = np.array([moved[n] for n in moved])
    d = np.linalg.norm(pos[:, None, :] - env_xyz[None, :, :], axis=-1)
    return (d <= BURY_RADIUS).sum(axis=1).astype(float)


def solvation_energy(moved: dict[str, np.ndarray],
                     env_xyz: np.ndarray) -> float:
    """Reward burying carbon and sulphur, penalise burying N and O.

    A soft-sphere term cannot distinguish two rotamers that both avoid
    collisions, which the error decomposition identifies as the dominant
    failure mode.  This is the cheapest term that can: it is a function of the
    environment rather than of the backbone, and it discriminates exactly
    among the collision-free placements that the repulsion treats as equal.
    """
    if not moved:
        return 0.0
    counts = burial_counts(moved, env_xyz)
    prefs = np.array([BURY_PREF.get("SE" if n.startswith("SE") else n[0], 0.0)
                      for n in moved])
    # normalise so the term does not scale with side-chain size, which would
    # otherwise systematically favour small residues
    return float(-W_SOLV * (prefs * counts).sum() / max(len(moved), 1))


def total_energy(chain: M.Chain, mobile: list[int]) -> float:
    """Energy of the mobile residues' side chains against everything else."""
    e = 0.0
    for i in mobile:
        sc = {n: x for n, x in chain.atoms(i).items() if n not in M.BACKBONE}
        if not sc:
            continue
        centre = np.array(list(sc.values())).mean(0)
        env_xyz, env_rad = _env_atoms(chain, exclude={i}, centre=centre)
        e += clash_energy(sc, env_xyz, env_rad)
    return e


# --------------------------------------------------------------------------- #
# methods
# --------------------------------------------------------------------------- #

def _set_residue(chain: M.Chain, site: int, resname: str,
                 sidechain: dict[str, np.ndarray]) -> None:
    bb = backbone_of(chain, site)
    merged = dict(bb)
    merged.update(sidechain)
    chain.residues[site] = (resname, merged)


def null_wt(wt: M.Chain, site: int, target_aa: str,
            library: RotamerLibrary) -> M.Chain:
    """Return the wild type unchanged, truncated at the mutated position."""
    out = copy_chain(wt)
    target = ONE_TO_THREE[target_aa]
    keep = set(M.BACKBONE) | {"CB"} if target != "GLY" else set(M.BACKBONE)
    atoms = {n: x for n, x in out.atoms(site).items() if n in keep}
    out.residues[site] = (target, atoms)
    return out


def graft_modal(wt: M.Chain, site: int, target_aa: str,
                library: RotamerLibrary) -> M.Chain:
    out = copy_chain(wt)
    target = ONE_TO_THREE[target_aa]
    if target in ("GLY", "ALA"):
        return _trivial(out, site, target)
    cands = library.for_residue(target)
    if not cands:
        return _trivial(out, site, target)
    sc = graft(cands[0], backbone_of(out, site))
    if sc is None:
        return _trivial(out, site, target)
    _set_residue(out, site, target, sc)
    return out


def graft_wt_chi(wt: M.Chain, site: int, target_aa: str,
                 library: RotamerLibrary) -> M.Chain:
    """Pick the template closest in chi1/chi2 to the wild-type residue."""
    out = copy_chain(wt)
    target = ONE_TO_THREE[target_aa]
    if target in ("GLY", "ALA"):
        return _trivial(out, site, target)
    wt_name = wt.resname(site)
    chi1, chi2 = M.chi_angles(wt_name, wt.atoms(site))
    cands = library.for_residue(target)
    if not cands or chi1 is None:
        return graft_modal(wt, site, target_aa, library)

    from s07_build_rotamer_library import chi_well
    w1 = chi_well(chi1)
    w2 = chi_well(chi2)
    best, best_cost = None, None
    for t in cands:
        c = (0 if t["well"][0] == w1 else 1) + (0 if t["well"][1] == w2 else 0.5)
        c -= 0.01 * t["prior"]
        if best_cost is None or c < best_cost:
            best, best_cost = t, c
    sc = graft(best, backbone_of(out, site))
    if sc is None:
        return _trivial(out, site, target)
    _set_residue(out, site, target, sc)
    return out


def rotamer_scan(wt: M.Chain, site: int, target_aa: str,
                 library: RotamerLibrary) -> M.Chain:
    out = copy_chain(wt)
    target = ONE_TO_THREE[target_aa]
    if target in ("GLY", "ALA"):
        return _trivial(out, site, target)
    cands = library.for_residue(target)
    if not cands:
        return _trivial(out, site, target)

    bb = backbone_of(out, site)
    if "CA" not in bb:
        return _trivial(out, site, target)
    env_xyz, env_rad = _env_atoms(out, exclude={site}, centre=bb["CA"])

    best, best_e = None, None
    for t in cands:
        sc = graft(t, bb)
        if sc is None:
            continue
        e = clash_energy(sc, env_xyz, env_rad)
        e -= W_PRIOR * np.log(max(t["prior"], 1e-6))
        if best_e is None or e < best_e:
            best, best_e = sc, e
    if best is None:
        return _trivial(out, site, target)
    _set_residue(out, site, target, best)
    return out


def graft_bbdep(wt: M.Chain, site: int, target_aa: str,
                library: RotamerLibrary) -> M.Chain:
    """Most likely rotamer *given the local backbone conformation*.

    This is the backbone-dependent rotamer library idea in its simplest form,
    and it is the proper control for graft_modal: if conditioning the prior on
    the backbone helps, the difference between the two is that benefit, with
    the environment still ignored entirely.
    """
    out = copy_chain(wt)
    target = ONE_TO_THREE[target_aa]
    if target in ("GLY", "ALA"):
        return _trivial(out, site, target)
    cands = library.for_residue(target)
    if not cands:
        return _trivial(out, site, target)
    try:
        ss = M.secondary_structure(wt, site)
    except Exception:                                           # noqa: BLE001
        ss = "C"
    best, best_p = None, None
    for t in cands:
        p = library.prior_given_backbone(target, ss, t["well"])
        if p is None:
            p = t["prior"] * 1e-3        # unseen in this backbone context
        if best_p is None or p > best_p:
            best, best_p = t, p
    if best is None:
        return graft_modal(wt, site, target_aa, library)
    sc = graft(best, backbone_of(out, site))
    if sc is None:
        return _trivial(out, site, target)
    _set_residue(out, site, target, sc)
    return out


def rotamer_scan_bb(wt: M.Chain, site: int, target_aa: str,
                    library: RotamerLibrary) -> M.Chain:
    """rotamer_scan with the prior conditioned on the local backbone.

    Identical to rotamer_scan in every other respect, so the difference
    between them isolates the value of backbone-dependent rotamer statistics
    inside a packing-based scoring function.
    """
    out = copy_chain(wt)
    target = ONE_TO_THREE[target_aa]
    if target in ("GLY", "ALA"):
        return _trivial(out, site, target)
    cands = library.for_residue(target)
    if not cands:
        return _trivial(out, site, target)
    bb = backbone_of(out, site)
    if "CA" not in bb:
        return _trivial(out, site, target)
    try:
        ss = M.secondary_structure(wt, site)
    except Exception:                                           # noqa: BLE001
        ss = "C"
    env_xyz, env_rad = _env_atoms(out, exclude={site}, centre=bb["CA"])

    best, best_e = None, None
    for t in cands:
        sc = graft(t, bb)
        if sc is None:
            continue
        p = library.prior_given_backbone(target, ss, t["well"])
        if p is None:
            p = t["prior"] * 1e-3
        e = clash_energy(sc, env_xyz, env_rad)
        e -= W_PRIOR * np.log(max(p, 1e-6))
        if best_e is None or e < best_e:
            best, best_e = sc, e
    if best is None:
        return _trivial(out, site, target)
    _set_residue(out, site, target, best)
    return out


def rotamer_scan_solv(wt: M.Chain, site: int, target_aa: str,
                      library: RotamerLibrary) -> M.Chain:
    """rotamer_scan plus an atom-level solvation term.

    The error decomposition attributes most of the remaining side-chain error
    to choosing among templates the repulsion term scores equally.  This
    method tests the explanation offered for that: that the missing ingredient
    is an environment term rather than more prior knowledge about the
    backbone.  Everything except the added term is identical to rotamer_scan,
    so the pair is a second clean ablation.
    """
    out = copy_chain(wt)
    target = ONE_TO_THREE[target_aa]
    if target in ("GLY", "ALA"):
        return _trivial(out, site, target)
    cands = library.for_residue(target)
    if not cands:
        return _trivial(out, site, target)
    bb = backbone_of(out, site)
    if "CA" not in bb:
        return _trivial(out, site, target)
    env_xyz, env_rad = _env_atoms(out, exclude={site}, centre=bb["CA"])

    best, best_e = None, None
    for t in cands:
        sc = graft(t, bb)
        if sc is None:
            continue
        e = clash_energy(sc, env_xyz, env_rad)
        e -= W_PRIOR * np.log(max(t["prior"], 1e-6))
        e += solvation_energy(sc, env_xyz)
        if best_e is None or e < best_e:
            best, best_e = sc, e
    if best is None:
        return _trivial(out, site, target)
    _set_residue(out, site, target, best)
    return out


def rotamer_repack(wt: M.Chain, site: int, target_aa: str,
                   library: RotamerLibrary) -> M.Chain:
    """rotamer_scan, then iterative re-selection of neighbouring rotamers."""
    out = rotamer_scan(wt, site, target_aa, library)
    neigh = [i for i in M.neighbours_within(out, site, REPACK_RADIUS)
             if i != site and out.resname(i) not in (None, "GLY", "ALA", "PRO")]
    order = [site] + neigh

    for _ in range(REPACK_PASSES):
        changed = False
        for i in order:
            resname = out.resname(i)
            cands = library.for_residue(resname)
            if not cands:
                continue
            bb = backbone_of(out, i)
            if "CA" not in bb:
                continue
            env_xyz, env_rad = _env_atoms(out, exclude={i}, centre=bb["CA"])
            current = {n: x for n, x in out.atoms(i).items()
                       if n not in M.BACKBONE}
            cur_e = (clash_energy(current, env_xyz, env_rad) if current else 1e9)
            best, best_e = None, cur_e
            for t in cands:
                sc = graft(t, bb)
                if sc is None:
                    continue
                e = clash_energy(sc, env_xyz, env_rad)
                e -= W_PRIOR * np.log(max(t["prior"], 1e-6))
                if e < best_e - 1e-9:
                    best, best_e = sc, e
            if best is not None:
                _set_residue(out, i, resname, best)
                changed = True
        if not changed:
            break
    return out


def _trivial(chain: M.Chain, site: int, target: str) -> M.Chain:
    """Fallback: keep backbone (+CB when the target has one)."""
    keep = set(M.BACKBONE) if target == "GLY" else set(M.BACKBONE) | {"CB"}
    atoms = {n: x for n, x in chain.atoms(site).items() if n in keep}
    chain.residues[site] = (target, atoms)
    return chain


def _to_wt_frame(wt: M.Chain, experimental: M.Chain, site: int
                 ) -> dict[str, np.ndarray] | None:
    """Experimental atoms of `site`, rotated into the wild-type frame."""
    common = [i for i in sorted(set(wt.resnums) & set(experimental.resnums))
              if i != site
              and wt.atom(i, "CA") is not None
              and experimental.atom(i, "CA") is not None]
    if len(common) < 10 or site not in experimental.residues:
        return None
    exp_ca = np.array([experimental.atom(i, "CA") for i in common])
    wt_ca = np.array([wt.atom(i, "CA") for i in common])
    try:
        rot, trans = M.kabsch(exp_ca, wt_ca)
    except np.linalg.LinAlgError:
        return None
    return {n: M.apply_transform(x[None, :], rot, trans)[0]
            for n, x in experimental.atoms(site).items()}


def oracle_rotamer(wt: M.Chain, site: int, target_aa: str,
                   library: RotamerLibrary, experimental: M.Chain) -> M.Chain:
    """UPPER BOUND, NOT A PREDICTOR.

    Grafts the library template that minimises side-chain RMSD to the
    *experimental* mutant side chain.  It therefore uses the answer and must
    never be reported as a prediction method.

    Its purpose is diagnostic: it separates two very different explanations for
    a poor score.  If the oracle is accurate while `rotamer_scan` is not, the
    template library and the grafting geometry are adequate and the *scoring
    function* is the limitation.  If even the oracle is inaccurate, the
    limitation is the discrete rotamer representation itself (or the fixed
    wild-type backbone), and no amount of better scoring would help.
    """
    out = copy_chain(wt)
    target = ONE_TO_THREE[target_aa]
    if target in ("GLY", "ALA"):
        return _trivial(out, site, target)
    cands = library.for_residue(target)
    exp_res = experimental.residues.get(site)
    if not cands or not exp_res or exp_res[0] != target:
        return rotamer_scan(wt, site, target_aa, library)

    # The experimental mutant sits in its own crystal frame, while every
    # prediction here is built on the wild-type backbone and therefore lives in
    # the wild-type frame.  Comparing the two directly would minimise RMSD
    # against a mis-registered target and would not be an upper bound at all.
    # Bring the experimental side chain into the wild-type frame first, using
    # the same global CA superposition the scorer uses.
    exp_target = _to_wt_frame(wt, experimental, site)
    if exp_target is None:
        return rotamer_scan(wt, site, target_aa, library)

    bb = backbone_of(out, site)
    expected = set(M.SIDECHAIN_ATOMS.get(target, []))
    best, best_err = None, None
    for t in cands:
        sc = graft(t, bb)
        if sc is None:
            continue
        # Only complete templates may compete.  `sidechain_rmsd` scores the
        # atoms the two structures share, so a template missing atoms would be
        # scored on a subset and could win on that basis alone -- making the
        # oracle prefer incomplete side chains and understating the upper bound.
        if not expected <= set(sc):
            continue
        merged = dict(bb)
        merged.update(sc)
        err = M.sidechain_rmsd(target, exp_target, merged)
        if err != err:                                  # NaN
            continue
        if best_err is None or err < best_err:
            best, best_err = sc, err
    if best is None:
        return _trivial(out, site, target)
    _set_residue(out, site, target, best)
    return out


METHODS = {
    "null_wt": null_wt,
    "graft_modal": graft_modal,
    "graft_wt_chi": graft_wt_chi,
    "rotamer_scan": rotamer_scan,
    "rotamer_repack": rotamer_repack,
    "graft_bbdep": graft_bbdep,
    "rotamer_scan_bb": rotamer_scan_bb,
    "rotamer_scan_solv": rotamer_scan_solv,
}

# Methods that require the experimental answer.  Kept separate from METHODS so
# an oracle can never be run or reported by accident as a prediction.
ORACLES = {
    "oracle_rotamer": oracle_rotamer,
}
