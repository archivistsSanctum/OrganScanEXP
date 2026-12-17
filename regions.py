"""Brain region atlas support: align an atlas label volume to the loaded scan,
read region names, and compute a centroid per region for floating 3D labels.

BraTS scans are (to my knowledge) registered to the SRI24 template at 1 mm,
so the SRI24 label map (shape 240 x 240 x 155) should line up voxel for voxel
once the axis orientation is reconciled. If the shapes differ, loading fails
with a clear message instead of showing misplaced labels.
"""
import re

import nibabel as nib
import numpy as np
from nibabel import orientations as ornt_mod


def read_names(path):
    """Parse a text file with lines like '<id> <name> ...' into {id: name}."""
    names = {}
    if not path:
        return names
    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = [t for t in re.split(r"[\s,;]+", line) if t]
            if not tokens or not re.fullmatch(r"\d+", tokens[0]):
                continue
            words = [t for t in tokens[1:] if not re.fullmatch(r"[-+\d.]+", t)]
            if words:
                names[int(tokens[0])] = " ".join(words)
    return names


def load_atlas(label_path, names_path, scan_affine, scan_shape, spacing):
    """Return {'labels', 'names', 'centroids'} with labels aligned to the scan grid."""
    img = nib.load(label_path)
    data = np.rint(np.asanyarray(img.dataobj)).astype(np.int32)
    if data.ndim == 4:
        data = data[..., 0]

    transform = ornt_mod.ornt_transform(
        ornt_mod.io_orientation(img.affine), ornt_mod.io_orientation(scan_affine))
    data = ornt_mod.apply_orientation(data, transform)

    if tuple(data.shape) != tuple(scan_shape):
        raise ValueError(
            f"Atlas shape {tuple(data.shape)} does not match the scan shape "
            f"{tuple(scan_shape)}. This atlas is not in the same space as the scan "
            "(BraTS scans match the SRI24 atlas, 240 x 240 x 155).")

    flat = data.ravel()
    nonzero = np.flatnonzero(flat)
    if nonzero.size == 0:
        raise ValueError("The atlas file contains no labeled voxels.")
    ids, inverse, counts = np.unique(flat[nonzero], return_inverse=True, return_counts=True)
    xyz = np.unravel_index(nonzero, data.shape)
    sums = [np.bincount(inverse, weights=xyz[a].astype(np.float64)) / counts
            for a in range(3)]

    centroids = {}
    for j, rid in enumerate(ids):
        centroids[int(rid)] = (float(sums[0][j] * spacing[0]),
                               float(sums[1][j] * spacing[1]),
                               float(sums[2][j] * spacing[2]))
    return {"labels": data, "names": read_names(names_path), "centroids": centroids}
