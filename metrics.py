"""
Structure comparison metrics for mutant-structure benchmarking.

Everything here operates on single-chain PDB files whose residues are numbered
by SEQRES index (see s04_fetch_structures.py), so residue *i* in one structure
always corresponds to residue *i* in the other.  No sequence alignment is
performed at evaluation time.

Implemented
-----------
rmsd_superposed      optimal-superposition RMSD (Kabsch) over a chosen atom set
tm_score             TM-score with the standard iterative superposition search
lddt                 superposition-free local distance difference test
sidechain_rmsd       symmetry-aware side-chain heavy-atom RMSD
chi_angles           chi1/chi2 torsions, with symmetry folding
relative_sasa        Shrake-Rupley relative solvent accessibility
secondary_structure  approximate 3-state assignment from backbone torsions

Scope note: `secondary_structure` is a phi/psi-based approximation, not DSSP
(no hydrogen-bond analysis).  It is used only for descriptive dataset
stratification, never as an evaluation metric.
"""

from __future__ import annotations

import gzip
import math
import pathlib

import numpy as np

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #

BACKBONE = ("N", "CA", "C", "O")
_IGNORE = {"OXT"}

CHI1_ATOMS = {
    "ARG": "CG", "ASN": "CG", "ASP": "CG", "CYS": "SG", "GLN": "CG",
    "GLU": "CG", "HIS": "CG", "ILE": "CG1", "LEU": "CG", "LYS": "CG",
    "MET": "CG", "PHE": "CG", "PRO": "CG", "SER": "OG", "THR": "OG1",
    "TRP": "CG", "TYR": "CG", "VAL": "CG1",
}
CHI2_ATOMS = {
    "ARG": ("CB", "CG", "CD"), "ASN": ("CB", "CG", "OD1"),
    "ASP": ("CB", "CG", "OD1"), "GLN": ("CB", "CG", "CD"),
    "GLU": ("CB", "CG", "CD"), "HIS": ("CB", "CG", "ND1"),
    "ILE": ("CB", "CG1", "CD1"), "LEU": ("CB", "CG", "CD1"),
    "LYS": ("CB", "CG", "CD"), "MET": ("CB", "CG", "SD"),
    "PHE": ("CB", "CG", "CD1"), "PRO": ("CB", "CG", "CD"),
    "TRP": ("CB", "CG", "CD1"), "TYR": ("CB", "CG", "CD1"),
}

# Chemically equivalent atom pairs: side-chain RMSD is minimised over these
# swaps, and chi2 of these residues is folded into [-90, 90).
SYMMETRIC_SWAPS = {
    "ASP": [("OD1", "OD2")],
    "GLU": [("OE1", "OE2")],
    "PHE": [("CD1", "CD2"), ("CE1", "CE2")],
    "TYR": [("CD1", "CD2"), ("CE1", "CE2")],
    "ARG": [("NH1", "NH2")],
}
CHI2_SYMMETRIC = {"ASP", "GLU", "PHE", "TYR"}

# Canonical side-chain heavy atoms per residue type.  Used both for the
# experimental completeness filter (a mutated residue with a partly modelled
# side chain cannot serve as ground truth) and for the prediction completeness
# check (a method that does not build every side-chain atom has not predicted
# the side chain, and must not be scored on a convenient subset of it).
SIDECHAIN_ATOMS = {
    "ALA": ["CB"],
    "ARG": ["CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "ASN": ["CB", "CG", "OD1", "ND2"],
    "ASP": ["CB", "CG", "OD1", "OD2"],
    "CYS": ["CB", "SG"],
    "GLN": ["CB", "CG", "CD", "OE1", "NE2"],
    "GLU": ["CB", "CG", "CD", "OE1", "OE2"],
    "GLY": [],
    "HIS": ["CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "ILE": ["CB", "CG1", "CG2", "CD1"],
    "LEU": ["CB", "CG", "CD1", "CD2"],
    "LYS": ["CB", "CG", "CD", "CE", "NZ"],
    "MET": ["CB", "CG", "SD", "CE"],
    "PHE": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "PRO": ["CB", "CG", "CD"],
    "SER": ["CB", "OG"],
    "THR": ["CB", "OG1", "CG2"],
    "TRP": ["CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "TYR": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "VAL": ["CB", "CG1", "CG2"],
}

# Tien et al. (2013) theoretical maximum solvent accessibility, A^2
MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90, "H": 1.20}

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #

class Chain:
    """Minimal single-chain container: {resnum: (resname, {atom: xyz})}."""

    def __init__(self, residues: dict[int, tuple[str, dict[str, np.ndarray]]]):
        self.residues = residues

    @property
    def resnums(self) -> list[int]:
        return sorted(self.residues)

    def resname(self, i: int) -> str | None:
        r = self.residues.get(i)
        return r[0] if r else None

    def atoms(self, i: int) -> dict[str, np.ndarray]:
        r = self.residues.get(i)
        return r[1] if r else {}

    def atom(self, i: int, name: str) -> np.ndarray | None:
        return self.atoms(i).get(name)

    def sequence(self) -> str:
        return "".join(THREE_TO_ONE.get(self.resname(i), "X")
                       for i in self.resnums)

    def __len__(self) -> int:
        return len(self.residues)


def read_chain(path: str | pathlib.Path, model: int = 1) -> Chain:
    """Parse a (optionally gzipped) single-chain PDB file.

    Keeps the first MODEL only, drops hydrogens and OXT, and resolves alternate
    locations by keeping the highest-occupancy altloc per atom name.
    """
    path = pathlib.Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    residues: dict[int, tuple[str, dict[str, np.ndarray]]] = {}
    occup: dict[tuple[int, str], float] = {}
    n_model = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            rec = line[:6]
            if rec == "MODEL ":
                n_model += 1
                if n_model > model:
                    break
                continue
            if rec == "ENDMDL":
                if n_model >= model:
                    break
                continue
            if rec not in ("ATOM  ", "HETATM"):
                continue
            name = line[12:16].strip()
            if not name or name in _IGNORE:
                continue
            element = (line[76:78].strip() or name[0]).upper()
            if element == "H" or name.startswith("H"):
                continue
            resname = line[17:20].strip().upper()
            if resname not in MAX_ASA:
                continue
            try:
                resnum = int(line[22:26])
                xyz = np.array([float(line[30:38]), float(line[38:46]),
                                float(line[46:54])], dtype=float)
            except ValueError:
                continue
            try:
                occ = float(line[54:60])
            except ValueError:
                occ = 1.0
            key = (resnum, name)
            if key in occup and occ <= occup[key]:
                continue
            occup[key] = occ
            if resnum not in residues:
                residues[resnum] = (resname, {})
            residues[resnum][1][name] = xyz
    return Chain(residues)


ATOM_ORDER_HINT = ("N", "CA", "C", "O", "CB")


def write_chain(chain: "Chain", path: str | pathlib.Path,
                chain_id: str = "A") -> None:
    """Write a Chain to a (optionally gzipped) single-chain PDB file.

    Residue numbers are the Chain's own keys, i.e. SEQRES indices, so files
    written here stay directly comparable to the experimental structures.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    serial = 1
    lines = []
    for resnum in chain.resnums:
        resname, atoms = chain.residues[resnum]
        ordered = [a for a in ATOM_ORDER_HINT if a in atoms]
        ordered += sorted(a for a in atoms if a not in ATOM_ORDER_HINT)
        for name in ordered:
            x, y, z = atoms[name]
            element = "SE" if name.startswith("SE") else name[0]
            aname = name if len(name) >= 4 else f" {name:<3}"
            lines.append(
                f"ATOM  {serial:5d} {aname}{'':1}{resname:>3} {chain_id}"
                f"{resnum:4d}{'':4}{x:8.3f}{y:8.3f}{z:8.3f}"
                f"{1.00:6.2f}{0.00:6.2f}{'':10}{element:>2}\n")
            serial += 1
    lines.append("END\n")
    with opener(path, "wt", encoding="utf-8", newline="\n") as fh:
        fh.writelines(lines)


# --------------------------------------------------------------------------- #
# superposition
# --------------------------------------------------------------------------- #

def kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and translation t minimising |R*mobile + t - target|."""
    mc, tc = mobile.mean(0), target.mean(0)
    cov = (mobile - mc).T @ (target - tc)
    v, _s, wt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(v @ wt))
    dmat = np.diag([1.0, 1.0, d])
    rot = (v @ dmat @ wt).T
    return rot, tc - rot @ mc


def apply_transform(coords: np.ndarray, rot: np.ndarray,
                    trans: np.ndarray) -> np.ndarray:
    return coords @ rot.T + trans


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((a - b) ** 2).sum(1).mean()))


def rmsd_superposed(mobile: np.ndarray, target: np.ndarray) -> float:
    if len(mobile) == 0:
        return float("nan")
    rot, trans = kabsch(mobile, target)
    return rmsd(apply_transform(mobile, rot, trans), target)


# --------------------------------------------------------------------------- #
# TM-score
# --------------------------------------------------------------------------- #

def _d0(length: int) -> float:
    if length <= 15:
        return 0.5
    return max(1.24 * (length - 15) ** (1.0 / 3.0) - 1.8, 0.5)


def tm_score(mobile: np.ndarray, target: np.ndarray,
             l_ref: int | None = None) -> float:
    """TM-score for a fixed 1:1 correspondence.

    Follows the TM-score search protocol: seed superpositions from contiguous
    fragments of decreasing length, then iteratively re-superimpose on the
    subset of residues within a distance cutoff until the residue set is
    stable, keeping the best score found.
    """
    n = len(mobile)
    if n == 0:
        return float("nan")
    l_ref = l_ref or n
    d0 = _d0(l_ref)
    d0sq = d0 * d0
    best = 0.0

    def score_of(rot, trans) -> tuple[float, np.ndarray]:
        moved = apply_transform(mobile, rot, trans)
        dsq = ((moved - target) ** 2).sum(1)
        return float((1.0 / (1.0 + dsq / d0sq)).sum() / l_ref), dsq

    l_init = n
    seeds = []
    while l_init >= 4:
        seeds.append(l_init)
        l_init //= 2
    if not seeds:
        seeds = [n]

    for frag in seeds:
        for start in range(0, n - frag + 1, max(1, frag // 2) if frag < n else 1):
            idx = np.arange(start, start + frag)
            if len(idx) < 3:
                continue
            try:
                rot, trans = kabsch(mobile[idx], target[idx])
            except np.linalg.LinAlgError:
                continue
            d_cut = max(d0, 3.5)
            for _ in range(20):
                sc, dsq = score_of(rot, trans)
                best = max(best, sc)
                sel = np.where(dsq < d_cut * d_cut)[0]
                if len(sel) < 3:
                    d_cut += 0.5
                    continue
                try:
                    nrot, ntrans = kabsch(mobile[sel], target[sel])
                except np.linalg.LinAlgError:
                    break
                if (np.allclose(nrot, rot, atol=1e-8)
                        and np.allclose(ntrans, trans, atol=1e-8)):
                    rot, trans = nrot, ntrans
                    sc, _ = score_of(rot, trans)
                    best = max(best, sc)
                    break
                rot, trans = nrot, ntrans
    return best


# --------------------------------------------------------------------------- #
# lDDT
# --------------------------------------------------------------------------- #

def lddt(ref: Chain, model: Chain, resnums: list[int] | None = None,
         inclusion_radius: float = 15.0,
         thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
         exclude_residues: set[int] | None = None) -> float:
    """All-heavy-atom lDDT of `model` against `ref` (superposition free).

    Only atoms present in both structures with identical (resnum, atom name)
    are used, and only pairs from different residues.  `exclude_residues` drops
    residues from the atom set entirely -- used to exclude the mutated position,
    whose atom composition differs between wild type and mutant.
    """
    exclude_residues = exclude_residues or set()
    keys: list[tuple[int, str]] = []
    rc, mc = [], []
    pool = resnums if resnums is not None else ref.resnums
    for i in pool:
        if i in exclude_residues or i not in model.residues:
            continue
        if ref.resname(i) != model.resname(i):
            continue
        ra, ma = ref.atoms(i), model.atoms(i)
        for name, xyz in ra.items():
            if name in ma:
                keys.append((i, name))
                rc.append(xyz)
                mc.append(ma[name])
    if len(keys) < 2:
        return float("nan")
    rc = np.asarray(rc)
    mc = np.asarray(mc)
    res_of = np.array([k[0] for k in keys])

    # Enumerate only the reference pairs inside the inclusion radius, via a
    # KD-tree.  A dense N x N distance matrix would need O(N^2) memory, which
    # for a 1000-residue chain (~8000 atoms) is gigabytes per process.
    from scipy.spatial import cKDTree
    pairs = cKDTree(rc).query_pairs(r=inclusion_radius, output_type="ndarray")
    if len(pairs) == 0:
        return float("nan")
    i, j = pairs[:, 0], pairs[:, 1]
    keep = res_of[i] != res_of[j]
    i, j = i[keep], j[keep]
    del pairs, keep
    if len(i) == 0:
        return float("nan")

    # Distances are accumulated in blocks.  A 1000-residue chain yields several
    # million in-radius pairs; materialising their coordinate differences at
    # once costs hundreds of MB per process and exhausted memory when several
    # workers hit large chains simultaneously.
    block = 1 << 20
    total = 0
    hits = np.zeros(len(thresholds), dtype=np.int64)
    thr = np.asarray(thresholds, dtype=float)
    for start in range(0, len(i), block):
        ii = i[start:start + block]
        jj = j[start:start + block]
        dref = np.linalg.norm(rc[ii] - rc[jj], axis=1)
        dmod = np.linalg.norm(mc[ii] - mc[jj], axis=1)
        delta = np.abs(dmod - dref)
        total += len(delta)
        hits += (delta[None, :] < thr[:, None]).sum(axis=1)
    if total == 0:
        return float("nan")
    return float((hits / total).mean())


# --------------------------------------------------------------------------- #
# side chains and torsions
# --------------------------------------------------------------------------- #

def sidechain_atom_names(resname: str, atoms: dict[str, np.ndarray]) -> list[str]:
    return sorted(n for n in atoms
                  if n not in BACKBONE and n not in _IGNORE)


def sidechain_rmsd(resname: str, ref_atoms: dict[str, np.ndarray],
                   model_atoms: dict[str, np.ndarray]) -> float:
    """Symmetry-aware side-chain heavy-atom RMSD, in the given frame.

    Coordinates are compared as-is (no local superposition), which is what we
    want: a predicted side chain is correct only if it sits where the
    experimental one sits, in the frame set by the global superposition.
    """
    shared = [n for n in sidechain_atom_names(resname, ref_atoms)
              if n in model_atoms]
    if not shared:
        return float("nan")
    ref = np.array([ref_atoms[n] for n in shared])

    def err(mapping: dict[str, str]) -> float:
        model = np.array([model_atoms[mapping.get(n, n)]
                          if mapping.get(n, n) in model_atoms
                          else model_atoms[n] for n in shared])
        return float(np.sqrt(((ref - model) ** 2).sum(1).mean()))

    best = err({})
    for a, b in SYMMETRIC_SWAPS.get(resname, []):
        if a in model_atoms and b in model_atoms:
            swap = {a: b, b: a}
            # apply all swaps of this residue type together
            full = {}
            for x, y in SYMMETRIC_SWAPS[resname]:
                if x in model_atoms and y in model_atoms:
                    full[x], full[y] = y, x
            best = min(best, err(full))
            break
    return best


def dihedral(p0, p1, p2, p3) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = np.dot(v, w)
    y = np.dot(np.cross(b1n, v), w)
    return math.degrees(math.atan2(y, x))


def chi_angles(resname: str, atoms: dict[str, np.ndarray]
               ) -> tuple[float | None, float | None]:
    """(chi1, chi2) in degrees; None where undefined or atoms are missing."""
    chi1 = chi2 = None
    tip = CHI1_ATOMS.get(resname)
    if tip and all(a in atoms for a in ("N", "CA", "CB", tip)):
        chi1 = dihedral(atoms["N"], atoms["CA"], atoms["CB"], atoms[tip])
    spec = CHI2_ATOMS.get(resname)
    if spec and all(a in atoms for a in ("CA",) + spec):
        chi2 = dihedral(atoms["CA"], atoms[spec[0]], atoms[spec[1]],
                        atoms[spec[2]])
        if resname in CHI2_SYMMETRIC:
            chi2 = ((chi2 + 90.0) % 180.0) - 90.0
    return chi1, chi2


def angle_diff(a: float, b: float, period: float = 360.0) -> float:
    d = abs(a - b) % period
    return min(d, period - d)


# --------------------------------------------------------------------------- #
# descriptive structural features
# --------------------------------------------------------------------------- #

def relative_sasa_site(chain: "Chain", resnum: int, n_points: int = 256,
                       probe: float = 1.4) -> float:
    """Shrake-Rupley relative solvent accessibility of a *single* residue.

    Equivalent to `relative_sasa_all(...)[resnum]` but ~100x cheaper, because
    only the target residue's atoms are sampled rather than every atom in the
    chain.  Validated against Biopython's ShrakeRupley in
    tests/test_metrics.py.

    As in `relative_sasa_all`, this is computed on the isolated chain, so it
    reports monomer burial.
    """
    from scipy.spatial import cKDTree

    target = chain.residues.get(resnum)
    if not target:
        return float("nan")
    resname, atoms = target
    if not atoms or resname not in MAX_ASA:
        return float("nan")

    names, xyz, rad = [], [], []
    for i, (_rn, ats) in chain.residues.items():
        for name, pos in ats.items():
            names.append((i, name))
            xyz.append(pos)
            el = "SE" if name.startswith("SE") else name[0]
            rad.append(VDW_RADII.get(el, 1.70))
    xyz_a = np.asarray(xyz)
    rad_a = np.asarray(rad)
    tree = cKDTree(xyz_a)
    index_of = {k: n for n, k in enumerate(names)}
    sphere = _golden_sphere(n_points)
    max_r = float(rad_a.max()) + probe

    total = 0.0
    for name in atoms:
        self_idx = index_of[(resnum, name)]
        centre = xyz_a[self_idx]
        r = rad_a[self_idx] + probe
        pts = centre + sphere * r
        # any atom that could occlude a test point lies within r + max_r
        cand = np.asarray(tree.query_ball_point(centre, r + max_r), dtype=int)
        cand = cand[cand != self_idx]
        if len(cand) == 0:
            total += 4.0 * math.pi * r * r
            continue
        cut = rad_a[cand] + probe
        d = np.linalg.norm(pts[:, None, :] - xyz_a[cand][None, :, :], axis=-1)
        accessible = ~(d < cut[None, :]).any(axis=1)
        total += 4.0 * math.pi * r * r * float(accessible.mean())
    return total / MAX_ASA[resname]


def relative_sasa_all(path: str | pathlib.Path) -> dict[int, float]:
    """Per-residue relative solvent accessibility for a single-chain PDB.

    Uses Biopython's Shrake-Rupley implementation (rather than a hand-rolled
    one) and normalises by the Tien et al. (2013) theoretical maxima.

    Computed on the isolated chain, so it reflects *monomer* burial; residues
    at oligomeric or crystal-packing interfaces appear more exposed than they
    are in the biological assembly.  The dataset analysis reports it as such.
    """
    from Bio.PDB import PDBParser
    from Bio.PDB.SASA import ShrakeRupley

    path = pathlib.Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    parser = PDBParser(QUIET=True)
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        model = parser.get_structure("s", fh)[0]
    ShrakeRupley().compute(model, level="R")
    out: dict[int, float] = {}
    for chain in model:
        for res in chain:
            name = res.get_resname().strip().upper()
            if name not in MAX_ASA:
                continue
            out[res.get_id()[1]] = res.sasa / MAX_ASA[name]
    return out


def _golden_sphere(n: int) -> np.ndarray:
    """`n` approximately uniform points on the unit sphere (Fibonacci spiral)."""
    k = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * k
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def secondary_structure(chain: Chain, resnum: int) -> str:
    """Approximate 3-state assignment (H/E/C) from backbone phi/psi."""
    prev_c = chain.atom(resnum - 1, "C")
    nxt_n = chain.atom(resnum + 1, "N")
    n = chain.atom(resnum, "N")
    ca = chain.atom(resnum, "CA")
    c = chain.atom(resnum, "C")
    if any(x is None for x in (prev_c, nxt_n, n, ca, c)):
        return "C"
    phi = dihedral(prev_c, n, ca, c)
    psi = dihedral(n, ca, c, nxt_n)
    if -160.0 <= phi <= -20.0 and -120.0 <= psi <= 50.0:
        return "H"
    if -180.0 <= phi <= -40.0 and (90.0 <= psi <= 180.0 or -180.0 <= psi <= -150.0):
        return "E"
    return "C"


def neighbours_within(chain: Chain, resnum: int, radius: float) -> list[int]:
    """Residues with any heavy atom within `radius` of any atom of `resnum`."""
    ats = chain.atoms(resnum)
    if not ats:
        return []
    from scipy.spatial import cKDTree

    xyz, owner = [], []
    for i, (_rn, other) in chain.residues.items():
        for pos in other.values():
            xyz.append(pos)
            owner.append(i)
    if not xyz:
        return []
    tree = cKDTree(np.asarray(xyz))
    hits = tree.query_ball_point(np.array(list(ats.values())), r=radius)
    owner_a = np.asarray(owner)
    found: set[int] = set()
    for idxs in hits:
        if len(idxs):
            found.update(owner_a[np.asarray(idxs, dtype=int)].tolist())
    return sorted(found)
