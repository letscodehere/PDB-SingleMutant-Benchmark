"""
Stage 1 -- Candidate discovery.

Download the wwPDB bulk SEQRES FASTA and enumerate every pair of protein chains
whose SEQRES sequences have equal length and differ at *exactly one* position
(Hamming distance 1).

Exhaustive all-pairs comparison is infeasible (~1e6 chains => 5e11 pairs).  We use
an exact bucketing argument instead:

    If two equal-length strings differ at exactly one position, then that position
    lies either in the first half or in the second half.  Hence the two strings
    share *either* an identical first half *or* an identical second half.

So indexing every sequence under two keys -- (len, 'L', first_half) and
(len, 'R', second_half) -- guarantees that any Hamming-1 pair collides in at
least one bucket.  This is a *complete* filter (no false negatives); we then
verify each in-bucket candidate by direct comparison.  Cost is O(N) keys and
O(sum of bucket^2) verifications rather than O(N^2).

Output: data/interim/candidate_pairs.tsv
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import pathlib
import sys
import urllib.request
from collections import defaultdict

SEQRES_URL = "https://files.rcsb.org/pub/pdb/derived_data/pdb_seqres.txt.gz"

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"

# The 20 standard amino acids. Sequences containing anything else (X, U, O, ...)
# are dropped: a non-standard residue makes the "single substitution" semantics
# ambiguous and such positions are frequently modified residues rather than
# genuine point mutants.
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

MIN_LEN = 50     # below this, "one substitution" is a large relative perturbation
MAX_LEN = 1000   # above this, crystal forms are rarely comparable one-to-one


def download(force: bool = False) -> pathlib.Path:
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / "pdb_seqres.txt.gz"
    if dest.exists() and not force:
        print(f"[s01] using cached {dest} ({dest.stat().st_size/1e6:.1f} MB)")
        return dest
    print(f"[s01] downloading {SEQRES_URL}")
    urllib.request.urlretrieve(SEQRES_URL, dest)
    print(f"[s01] saved {dest} ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


def parse_seqres(path: pathlib.Path) -> dict[str, list[str]]:
    """Return {sequence: [chain_id, ...]} for standard-residue protein chains.

    Chain ids look like '1abc_A'.  Identical sequences are collapsed, which is
    the dominant size reduction (homo-oligomers and re-deposited structures).
    """
    seq_to_chains: dict[str, list[str]] = defaultdict(list)
    n_records = n_kept = 0
    with gzip.open(path, "rt") as fh:
        header = None
        chunks: list[str] = []
        for line in fh:
            if line.startswith(">"):
                if header is not None:
                    n_records += 1
                    if _keep(header, "".join(chunks)):
                        n_kept += 1
                        seq_to_chains["".join(chunks)].append(header.split()[0][1:])
                header, chunks = line.rstrip(), []
            else:
                chunks.append(line.strip())
        if header is not None:
            n_records += 1
            if _keep(header, "".join(chunks)):
                n_kept += 1
                seq_to_chains["".join(chunks)].append(header.split()[0][1:])
    print(f"[s01] parsed {n_records} chain records; {n_kept} passed residue/length "
          f"filters; {len(seq_to_chains)} unique sequences")
    return seq_to_chains


def _keep(header: str, seq: str) -> bool:
    if "mol:protein" not in header:
        return False
    if not (MIN_LEN <= len(seq) <= MAX_LEN):
        return False
    return set(seq) <= STANDARD_AA


def find_hamming1(sequences: list[str]) -> list[tuple[str, str, int]]:
    """Exact enumeration of Hamming-distance-1 pairs via half-key bucketing.

    Returns (seq_a, seq_b, 0-based mismatch index) with seq_a < seq_b lexically
    so each unordered pair appears once.
    """
    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(sequences):
        h = len(s) // 2
        buckets[(len(s), 0, s[:h])].append(i)
        buckets[(len(s), 1, s[h:])].append(i)

    print(f"[s01] built {len(buckets)} buckets; "
          f"largest = {max((len(v) for v in buckets.values()), default=0)}")

    seen: set[tuple[int, int]] = set()
    out: list[tuple[str, str, int]] = []
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        for i, j in itertools.combinations(idxs, 2):
            key = (i, j) if i < j else (j, i)
            if key in seen:
                continue
            seen.add(key)
            a, b = sequences[i], sequences[j]
            pos = _single_mismatch(a, b)
            if pos is not None:
                lo, hi = (a, b) if a < b else (b, a)
                out.append((lo, hi, pos))
    print(f"[s01] {len(out)} unique Hamming-1 sequence pairs")
    return out


def _single_mismatch(a: str, b: str) -> int | None:
    """Index of the sole mismatch, or None if the count is not exactly one."""
    found = -1
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            if found >= 0:
                return None
            found = k
    return found if found >= 0 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()

    INTERIM.mkdir(parents=True, exist_ok=True)
    seq_to_chains = parse_seqres(download(args.force_download))

    sequences = list(seq_to_chains)
    pairs = find_hamming1(sequences)

    out = INTERIM / "candidate_pairs.tsv"
    n_rows = 0
    with out.open("w", encoding="utf-8") as fh:
        fh.write("seq_pos\taa_a\taa_b\tlen\tchains_a\tchains_b\n")
        for a, b, pos in pairs:
            fh.write(
                f"{pos}\t{a[pos]}\t{b[pos]}\t{len(a)}\t"
                f"{','.join(sorted(seq_to_chains[a]))}\t"
                f"{','.join(sorted(seq_to_chains[b]))}\n"
            )
            n_rows += 1
    print(f"[s01] wrote {n_rows} candidate sequence pairs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
