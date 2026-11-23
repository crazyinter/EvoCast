"""Build residue contact and distance maps from a PDB structure."""
from __future__ import annotations

import numpy as np
from Bio.PDB import PDBParser


def load_ca_coordinates(pdb_path: str, chain_id: str = "E") -> dict[int, np.ndarray]:
    """Return a mapping residue_number -> CA coordinate from one chain."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)
    chain = structure[0][chain_id]
    coords: dict[int, np.ndarray] = {}
    for residue in chain:
        if "CA" in residue:
            coords[residue.get_id()[1]] = residue["CA"].coord
    return coords


def build_contact_map(
    pdb_path: str,
    position_start: int,
    position_end: int,
    cutoff: float = 8.0,
    chain_id: str = "E",
) -> tuple[np.ndarray, np.ndarray]:
    """Build a distance and binary contact map aligned to the RBD window."""
    coords = load_ca_coordinates(pdb_path, chain_id)
    n = position_end - position_start + 1
    positions = list(range(position_start, position_end + 1))
    points = np.array([coords[p] for p in positions if p in coords])
    present = [p for p in positions if p in coords]

    diff = points[:, None, :] - points[None, :, :]
    sub_dist = np.sqrt((diff ** 2).sum(axis=-1))

    distance = np.full((n, n), np.nan)
    idx = np.array([p - position_start for p in present])
    distance[np.ix_(idx, idx)] = sub_dist

    contact = np.zeros((n, n), dtype=np.float32)
    valid = np.isfinite(distance)
    contact[valid & (distance <= cutoff)] = 1.0
    np.fill_diagonal(contact, 0.0)
    return distance, contact
