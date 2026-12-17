"""Brain tumor segmentation using MONAI's pretrained `brats_mri_segmentation` bundle.

Input : a BraTS-style patient folder containing t1ce, t1, t2 and flair NIfTI files.
Output: a label volume in the ORIGINAL voxel space of the scans, using BraTS labels
        (1 = necrotic/non-enhancing core, 2 = edema, 4 = enhancing tumor).

The bundle expects 4 channels in this order: T1c, T1, T2, FLAIR (1 mm, RAS).
It was trained on BraTS 2018, so BraTS 2020 training cases overlap with its
training data and will look better than truly unseen patients.
"""
import os

import nibabel as nib
import numpy as np
from nibabel import orientations as ornt_mod

BUNDLE_NAME = "brats_mri_segmentation"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_DIR = os.path.join(APP_DIR, "model_cache")
PRED_DIR = os.path.join(APP_DIR, "predictions")

MODALITY_ORDER = ["t1ce", "t1", "t2", "flair"]  # must match the bundle's channel order
ROI_SIZE = (160, 160, 128)  # smaller = less RAM on CPU; raise to (224, 224, 144) if you have lots of RAM
OVERLAP = 0.5


def find_modalities(folder):
    """Return {modality: path} for the four scans in a patient folder."""
    found = {}
    for mod in MODALITY_ORDER:
        for fname in sorted(os.listdir(folder)):
            low = fname.lower()
            if not low.endswith((".nii", ".nii.gz")):
                continue
            stem = low[:-7] if low.endswith(".nii.gz") else low[:-4]
            if stem == mod or stem.endswith("_" + mod) or stem.endswith("-" + mod):
                found[mod] = os.path.join(folder, fname)
                break
    missing = [m for m in MODALITY_ORDER if m not in found]
    if missing:
        raise FileNotFoundError(
            f"Missing scans in {folder}: {', '.join(missing)}. "
            "Pick a patient folder that has t1ce, t1, t2 and flair files.")
    return found


def _bundle_paths():
    root = os.path.join(BUNDLE_DIR, BUNDLE_NAME)
    return (os.path.join(root, "configs", "inference.json"),
            os.path.join(root, "models", "model.pt"))


def ensure_bundle(status):
    cfg, weights = _bundle_paths()
    if not (os.path.exists(cfg) and os.path.exists(weights)):
        status("Downloading pretrained model (first run only, needs internet)...")
        from monai.bundle import download
        os.makedirs(BUNDLE_DIR, exist_ok=True)
        download(name=BUNDLE_NAME, bundle_dir=BUNDLE_DIR)
    return cfg, weights


def build_network(cfg_path, weights_path, device):
    import torch

    try:  # preferred: build the exact network the bundle defines
        from monai.bundle import ConfigParser
        parser = ConfigParser()
        parser.read_config(cfg_path)
        net = parser.get_parsed_content("network_def")
    except Exception:  # fallback: architecture as published for this bundle
        from monai.networks.nets import SegResNet
        net = SegResNet(blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1],
                        init_filters=16, in_channels=4, out_channels=3,
                        dropout_prob=0.2)

    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    net.load_state_dict(state)
    return net.to(device).eval()


def find_ground_truth(folder):
    """Return the path of the expert 'seg' file in a patient folder, or None."""
    for fname in sorted(os.listdir(folder)):
        low = fname.lower()
        if not low.endswith((".nii", ".nii.gz")):
            continue
        stem = low[:-7] if low.endswith(".nii.gz") else low[:-4]
        if stem == "seg" or stem.endswith("_seg") or stem.endswith("-seg"):
            return os.path.join(folder, fname)
    return None


def dice_scores(pred, gt):
    """Dice overlap between prediction and expert labels (1.0 = perfect)."""
    def dice(a, b):
        total = a.sum() + b.sum()
        return 1.0 if total == 0 else float(2.0 * np.logical_and(a, b).sum() / total)

    gt = np.rint(gt).astype(np.int32)
    return {
        "Whole tumor": dice(pred > 0, gt > 0),
        "Tumor core": dice((pred == 1) | (pred == 4), (gt == 1) | (gt == 4)),
        "Enhancing": dice(pred == 4, gt == 4),
    }


def segment_case(folder, status=print):
    """Run the model on one patient folder. Returns a uint8 label volume."""
    import torch
    from monai.inferers import sliding_window_inference

    paths = find_modalities(folder)
    cfg, weights = ensure_bundle(status)

    status("Loading scans...")
    imgs = [nib.load(paths[m]) for m in MODALITY_ORDER]
    io = ornt_mod.io_orientation(imgs[0].affine)
    ras = ornt_mod.axcodes2ornt(("R", "A", "S"))
    to_ras = ornt_mod.ornt_transform(io, ras)
    back = ornt_mod.ornt_transform(ras, io)

    channels = []
    for img in imgs:
        d = np.asanyarray(img.dataobj).astype(np.float32)
        if d.ndim == 4:
            d = d[..., 0]
        d = ornt_mod.apply_orientation(d, to_ras)
        nz = d != 0  # normalize over brain voxels only
        if nz.any():
            mean, std = d[nz].mean(), d[nz].std()
            d = np.where(nz, (d - mean) / (std if std > 0 else 1.0), 0.0)
        channels.append(d.astype(np.float32))

    x = torch.from_numpy(np.stack(channels)[None])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    status("Loading model...")
    net = build_network(cfg, weights, device)

    status(f"Running segmentation on {device.upper()} "
           f"({'seconds' if device == 'cuda' else 'this can take a few minutes'})...")
    with torch.no_grad():
        logits = sliding_window_inference(
            x.to(device), ROI_SIZE, 1, net, overlap=OVERLAP, mode="gaussian")
    prob = torch.sigmoid(logits)[0].cpu().numpy() > 0.5
    tc, wt, et = prob  # channel order of the bundle: TC, WT, ET

    label = np.zeros(tc.shape, dtype=np.uint8)
    label[wt] = 2   # edema (whole tumor)
    label[tc] = 1   # tumor core
    label[et] = 4   # enhancing tumor
    label = ornt_mod.apply_orientation(label, back)

    os.makedirs(PRED_DIR, exist_ok=True)
    out = os.path.join(PRED_DIR, os.path.basename(os.path.normpath(folder)) + "_pred_seg.nii.gz")
    nib.save(nib.Nifti1Image(label, imgs[0].affine), out)
    status(f"Done. Saved prediction to {out}")
    return label
