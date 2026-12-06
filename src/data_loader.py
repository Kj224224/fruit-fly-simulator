"""Connectome graph builder and cache manager for FlyWire FAFB v783.

Loads the canonical FlyWire v783 neuron completeness table and synaptic
connectivity parquet from ``data/``, builds signed sparse adjacency matrices
for both SciPy (CPU) and PyTorch (CUDA/CPU), extracts/aligns 3D soma
coordinates in micrometers centered at the origin, and constructs boolean masks
for canonical sensory afferent and descending motor populations.
"""

from __future__ import annotations

import argparse
import gzip
import io
import os
import pickle
import re
import time
import urllib.error
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow  # noqa: F401 - import before torch on Windows to avoid libarrow ABI conflict
import scipy.sparse as sp
import torch

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state.*")
warnings.filterwarnings("ignore", message="Sparse invariant checks are implicitly disabled.*")


# ---------------------------------------------------------------------------
# Canonical repository paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"

DEFAULT_COMPLETENESS_PATH = DATA_DIR / "2025_Completeness_783.csv"
DEFAULT_CONNECTIVITY_PATH = DATA_DIR / "2025_Connectivity_783.parquet"
DEFAULT_SEZ_PATH = DATA_DIR / "sez_neurons.pickle"

# FAFB v783 raw voxel-to-micrometer scaling: 4 nm x 4 nm x 40 nm
FAFB_VOXEL_TO_UM = np.array([0.004, 0.004, 0.040], dtype=np.float32)

# Candidate local coordinate/annotation files (checked in priority order)
COORDINATE_CANDIDATES = (
    DATA_DIR / "coordinates_783.csv",
    DATA_DIR / "coordinates_783.parquet",
    DATA_DIR / "coordinates.csv",
    DATA_DIR / "coordinates.csv.gz",
    DATA_DIR / "classification.csv",
    DATA_DIR / "neurons.csv.gz",
    DATA_DIR / "neurons.csv",
)

# Public FlyWire Codex / FAFB v783 coordinate download mirrors (optional)
CODEX_COORD_URLS = (
    "https://codex.flywire.ai/api/download?dataset=fafb&file=coordinates.csv.gz",
    "https://codex.flywire.ai/api/download?dataset=fafb&file=neurons.csv.gz",
)

# ---------------------------------------------------------------------------
# Canonical FlyWire v783 Neuron Root IDs (from Shiu et al. / example.ipynb)
# ---------------------------------------------------------------------------

LC_4S_IDS: List[int] = [
    720575940605598892, 720575940611134833, 720575940612580977, 720575940613256863,
    720575940613260959, 720575940614914107, 720575940615462587, 720575940617176321,
    720575940617266722, 720575940618807105, 720575940620795728, 720575940622108001,
    720575940624017251, 720575940625038090, 720575940625934973, 720575940625991043,
    720575940626605200, 720575940626626895, 720575940628454522, 720575940628462340,
    720575940630851036, 720575940638496720, 720575940603637438, 720575940610522009,
    720575940612093351, 720575940612323025, 720575940612380723, 720575940612498129,
    720575940612518055, 720575940612968421, 720575940613609484, 720575940613638041,
    720575940614572742, 720575940614582946, 720575940615053580, 720575940615127227,
    720575940615232217, 720575940615575007, 720575940616066705, 720575940616713355,
    720575940617026260, 720575940617348379, 720575940618002644, 720575940618234704,
    720575940618234715, 720575940618266459, 720575940618267227, 720575940618275520,
    720575940618312606, 720575940618676440, 720575940618709158, 720575940618723749,
    720575940619397542, 720575940620314221, 720575940620314612, 720575940620731380,
    720575940620903551, 720575940621145821, 720575940621522458, 720575940621753579,
    720575940622330582, 720575940622531767, 720575940622939836, 720575940624111763,
    720575940624790781, 720575940624856762, 720575940625841351, 720575940625845447,
    720575940625906702, 720575940625932421, 720575940626553596, 720575940626916936,
    720575940627519107, 720575940628064260, 720575940628081541, 720575940628419527,
    720575940628518400, 720575940628599895, 720575940628606713, 720575940628699560,
    720575940628891863, 720575940629753807, 720575940629964591, 720575940630154660,
    720575940630484495, 720575940630998339, 720575940631032657, 720575940631338271,
    720575940632475449, 720575940632715234, 720575940632769180, 720575940633013355,
    720575940633218863, 720575940633580384, 720575940634517856, 720575940635835967,
    720575940636957006, 720575940638456227, 720575940639817947, 720575940640612480,
    720575940641213824, 720575940645821316, 720575940649229433, 720575940652611745,
]

SUGAR_GRN_IDS: List[int] = [
    720575940616885538, 720575940630233916, 720575940639332736, 720575940632889389,
    720575940617000768, 720575940632425919, 720575940637568838, 720575940629176663,
    720575940621502051, 720575940638202345, 720575940612670570, 720575940611875570,
    720575940621754367, 720575940633143833, 720575940613601698, 720575940630797113,
    720575940639198653, 720575940639259967, 720575940624963786, 720575940640649691,
    720575940610788069, 720575940623172843, 720575940628853239,
]

BITTER_GRN_IDS: List[int] = [
    720575940619072513, 720575940646212996, 720575940622298631, 720575940642088333,
    720575940627692048, 720575940617239197, 720575940618682526, 720575940604714528,
    720575940603266592, 720575940604027168, 720575940619197093, 720575940610259370,
    720575940627578156, 720575940629481516, 720575940618887217, 720575940614281266,
    720575940634859188, 720575940645743412, 720575940637742911, 720575940617094208,
    720575940629416318, 720575940630195909, 720575940615641798, 720575940638312262,
    720575940624310345, 720575940621778381, 720575940619659861, 720575940629146711,
    720575940625750105, 720575940610483162, 720575940610481370, 720575940602353632,
    720575940610773090, 720575940617433830, 720575940628962407, 720575940626287336,
    720575940623183083, 720575940618025199, 720575940619028208, 720575940621864060,
    720575940613061118, 720575940621008895,
]

NAMED_NEURONS: Dict[str, int] = {
    "P9_left": 720575940627652358,
    "P9_right": 720575940635872101,
    "P9_oDN1_left": 720575940626730883,
    "P9_oDN1_right": 720575940620300308,
    "DNa01_left": 720575940644438551,
    "DNa01_right": 720575940627787609,
    "DNa02_left": 720575940604737708,
    "DNa02_right": 720575940629327659,
    "MDN_1": 720575940616026939,
    "MDN_2": 720575940631082808,
    "MDN_3": 720575940640331472,
    "MDN_4": 720575940610236514,
    "Giant_Fiber_1": 720575940622838154,
    "Giant_Fiber_2": 720575940632499757,
    "MN9_left": 720575940660219265,
    "MN9_right": 720575940618238523,
    "aDN1_left": 720575940624319124,
    "aDN1_right": 720575940616185531,
}


@dataclass
class ConnectomeData:
    """Container holding connectome adjacency matrices, 3D coordinates, and masks."""

    num_neurons: int
    num_edges: int
    total_synapses: int
    root_ids: np.ndarray
    id_to_idx: Dict[int, int]
    w_csr_scipy: sp.csr_matrix
    w_csr_torch: torch.Tensor
    coords_um: np.ndarray
    coords_source: str
    masks: Dict[str, np.ndarray]
    indices: Dict[str, np.ndarray]
    sez_neurons: Dict[str, List[int]]


def _resolve_indices(root_ids_to_lookup: Sequence[int], id_to_idx: Dict[int, int]) -> np.ndarray:
    """Resolve FlyWire root IDs to dense neuron indices ``[0, N)``."""
    return np.array(
        [id_to_idx[rid] for rid in root_ids_to_lookup if rid in id_to_idx],
        dtype=np.int64,
    )


def _indices_to_mask(indices: np.ndarray, num_neurons: int) -> np.ndarray:
    """Convert dense neuron index array into a boolean mask of length ``N``."""
    mask = np.zeros(num_neurons, dtype=bool)
    if len(indices) > 0:
        mask[indices] = True
    return mask


def _parse_position_string(series: pd.Series) -> Optional[np.ndarray]:
    """Parse stringified coordinate triplets such as ``'[12345 67890 3210]'``."""
    parsed = np.full((len(series), 3), np.nan, dtype=np.float64)
    pattern = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
    valid_count = 0
    for row_idx, val in enumerate(series):
        if isinstance(val, (list, tuple, np.ndarray)) and len(val) >= 3:
            parsed[row_idx] = [float(val[0]), float(val[1]), float(val[2])]
            valid_count += 1
        elif isinstance(val, str):
            nums = pattern.findall(val)
            if len(nums) >= 3:
                parsed[row_idx] = [float(nums[0]), float(nums[1]), float(nums[2])]
                valid_count += 1
    return parsed if valid_count > 0 else None


def _try_load_external_coordinates(
    id_to_idx: Dict[int, int],
    num_neurons: int,
    extra_coord_path: Optional[Path] = None,
) -> Tuple[Optional[np.ndarray], str]:
    """Attempt to load FlyWire v783 soma coordinates from local CSV/Parquet files."""
    candidates: List[Path] = []
    if extra_coord_path is not None:
        candidates.append(Path(extra_coord_path))
    candidates.extend(COORDINATE_CANDIDATES)

    for path in candidates:
        if not path.exists():
            continue
        try:
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path, low_memory=False)
        except Exception:
            continue

        id_col = next(
            (c for c in ("root_id", "flywire_id", "id", "Unnamed: 0") if c in df.columns),
            None,
        )
        if id_col is None:
            continue

        xyz: Optional[np.ndarray] = None
        for triplet in (
            ("pos_x", "pos_y", "pos_z"),
            ("soma_x", "soma_y", "soma_z"),
            ("x", "y", "z"),
        ):
            if all(col in df.columns for col in triplet):
                xyz = df[list(triplet)].to_numpy(dtype=np.float64)
                break

        if xyz is None and "position" in df.columns:
            xyz = _parse_position_string(df["position"])

        if xyz is None:
            continue

        coords = np.full((num_neurons, 3), np.nan, dtype=np.float32)
        root_vals = pd.to_numeric(df[id_col], errors="coerce")
        valid_rows = (~root_vals.isna()) & np.all(np.isfinite(xyz), axis=1)
        matched = 0
        for rid, pos in zip(root_vals[valid_rows].astype(np.int64), xyz[valid_rows]):
            idx = id_to_idx.get(int(rid))
            if idx is not None:
                coords[idx] = pos.astype(np.float32)
                matched += 1

        if matched == 0:
            continue

        # Heuristic: raw FAFB voxel coordinates span ~0..260,000 in X/Y; convert to um
        valid_mask = np.all(np.isfinite(coords), axis=1)
        max_abs = float(np.nanmax(np.abs(coords[valid_mask])))
        if max_abs > 5000.0:
            coords[valid_mask] *= FAFB_VOXEL_TO_UM

        # Fill any unmatched neurons with the median before centering
        if not np.all(valid_mask):
            median_pos = np.nanmedian(coords[valid_mask], axis=0)
            coords[~valid_mask] = median_pos

        coords -= coords.mean(axis=0, keepdims=True)
        coverage = 100.0 * matched / num_neurons
        return coords.astype(np.float32), f"{path.name} ({coverage:.1f}% matched)"

    return None, ""


def fetch_flywire_coordinates(output_path: Optional[Path] = None) -> Optional[Path]:
    """Attempt to download official FlyWire FAFB v783 coordinate metadata.

    Falls back gracefully if network access or Codex download endpoints are
    unavailable or rate-limited.
    """
    target = Path(output_path) if output_path else (DATA_DIR / "coordinates_783.csv")
    target.parent.mkdir(parents=True, exist_ok=True)

    for url in CODEX_COORD_URLS:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "fly-brain-connectome-pipeline/1.0"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
            if url.endswith(".gz") or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
            if len(df) > 1000:
                df.to_csv(target, index=False)
                print(f"[data_loader] Downloaded FlyWire coordinates to {target} ({len(df)} rows)")
                return target
        except (urllib.error.URLError, TimeoutError, OSError, Exception) as exc:
            print(f"[data_loader] Codex fetch attempt failed ({url}): {exc}")

    print("[data_loader] Remote FlyWire coordinates unavailable; using deterministic spectral 3D fallback.")
    return None


def _compute_anatomical_3d_embedding(
    w_csr: sp.csr_matrix,
    id_to_idx: Dict[int, int],
    seed: int = 783,
) -> np.ndarray:
    """Compute a deterministic bilateral 3D brain embedding in micrometers.

    When raw FAFB soma coordinates are absent locally, this diffuses known
    bilateral sensory/motor anchors (P9, DNa01/02, LC4, sugar GRNs, MN9, Giant
    Fiber) across the symmetrized normalized connectome graph and maps the
    resulting axes onto adult *Drosophila* brain dimensions (~840 x 360 x 260 um)
    centered at the origin.
    """
    n = w_csr.shape[0]
    rng = np.random.default_rng(seed)

    # Symmetrized unsigned adjacency for structural diffusion
    w_abs = w_csr.copy()
    w_abs.data = np.abs(w_abs.data)
    adj = (w_abs + w_abs.T).tocsr()
    deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
    row_norm = sp.diags(inv_deg) @ adj

    def diffuse(anchor_pos: Sequence[int], anchor_neg: Sequence[int], steps: int = 8) -> np.ndarray:
        field = rng.normal(0.0, 0.02, size=n).astype(np.float32)
        pos_idx = _resolve_indices(anchor_pos, id_to_idx)
        neg_idx = _resolve_indices(anchor_neg, id_to_idx)
        field[pos_idx] = 1.0
        field[neg_idx] = -1.0
        for _ in range(steps):
            field = 0.85 * (row_norm @ field) + 0.15 * field
            if len(pos_idx) > 0:
                field[pos_idx] = 1.0
            if len(neg_idx) > 0:
                field[neg_idx] = -1.0
        std = float(np.std(field))
        return ((field - float(np.mean(field))) / (std if std > 1e-6 else 1.0)).astype(np.float32)

    # Lateral (Left-Right, X): bilateral descending & command neurons
    left_anchors = [
        NAMED_NEURONS["P9_left"],
        NAMED_NEURONS["P9_oDN1_left"],
        NAMED_NEURONS["DNa01_left"],
        NAMED_NEURONS["DNa02_left"],
        NAMED_NEURONS["MN9_left"],
        NAMED_NEURONS["aDN1_left"],
        NAMED_NEURONS["Giant_Fiber_1"],
    ]
    right_anchors = [
        NAMED_NEURONS["P9_right"],
        NAMED_NEURONS["P9_oDN1_right"],
        NAMED_NEURONS["DNa01_right"],
        NAMED_NEURONS["DNa02_right"],
        NAMED_NEURONS["MN9_right"],
        NAMED_NEURONS["aDN1_right"],
        NAMED_NEURONS["Giant_Fiber_2"],
    ]
    x_axis = diffuse(right_anchors, left_anchors, steps=10)

    # Anterior-Posterior / Sensory-Motor (Y): visual/gustatory vs descending outputs
    anterior_anchors = LC_4S_IDS[:24] + SUGAR_GRN_IDS
    posterior_anchors = [
        NAMED_NEURONS["DNa01_left"], NAMED_NEURONS["DNa01_right"],
        NAMED_NEURONS["DNa02_left"], NAMED_NEURONS["DNa02_right"],
        NAMED_NEURONS["P9_oDN1_left"], NAMED_NEURONS["P9_oDN1_right"],
        NAMED_NEURONS["MDN_1"], NAMED_NEURONS["MDN_2"],
    ]
    y_axis = diffuse(posterior_anchors, anterior_anchors, steps=8)

    # Dorsal-Ventral (Z): optic/protocerebral (LC4/P9) vs ventral SEZ (GRNs/MN9)
    dorsal_anchors = LC_4S_IDS + [NAMED_NEURONS["P9_left"], NAMED_NEURONS["P9_right"]]
    ventral_anchors = SUGAR_GRN_IDS + BITTER_GRN_IDS + [
        NAMED_NEURONS["MN9_left"], NAMED_NEURONS["MN9_right"]
    ]
    z_axis = diffuse(dorsal_anchors, ventral_anchors, steps=8)

    # Add subtle deterministic structural variation proportional to log-degree
    log_deg = np.log1p(deg)
    log_deg = (log_deg - log_deg.mean()) / (log_deg.std() + 1e-6)
    jitter = rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32)

    # Shape into sculpted fly-brain proportions: central brain + twin optic lobes (~860 x 360 x 260 um)
    # Use rank-based uniformization on x_axis to prevent Gaussian clumping in the center
    x_rank = np.argsort(np.argsort(x_axis)).astype(np.float32) / max(n - 1, 1)
    x_uniform = (x_rank * 2.0 - 1.0)  # [-1, 1]
    x = np.sign(x_uniform) * (np.abs(x_uniform) ** 0.78) * 390.0 + 28.0 * jitter[:, 0]

    optic_wing = np.clip((np.abs(x) - 175.0) / 215.0, 0.0, 1.0)
    y_rank = np.argsort(np.argsort(y_axis)).astype(np.float32) / max(n - 1, 1)
    y_uniform = y_rank * 2.0 - 1.0
    y = y_uniform * (165.0 - 45.0 * optic_wing) + 18.0 * jitter[:, 1]

    z_rank = np.argsort(np.argsort(z_axis)).astype(np.float32) / max(n - 1, 1)
    z_uniform = z_rank * 2.0 - 1.0
    z = (z_uniform * 125.0 + 16.0 * log_deg + 14.0 * jitter[:, 2]) * (
        1.0 - 0.18 * optic_wing
    )

    # Pin sensory LC4 clusters into lateral optic lobes for clean visual spatialization
    lc4_idx = _resolve_indices(LC_4S_IDS, id_to_idx)
    if len(lc4_idx) > 0:
        lc4_side = np.where(x[lc4_idx] >= 0, 1.0, -1.0)
        x[lc4_idx] = lc4_side * rng.uniform(270.0, 385.0, size=len(lc4_idx))
        y[lc4_idx] = rng.uniform(-60.0, 40.0, size=len(lc4_idx))
        z[lc4_idx] = rng.uniform(10.0, 85.0, size=len(lc4_idx))

    coords = np.stack([x, y, z], axis=1).astype(np.float32)
    coords -= coords.mean(axis=0, keepdims=True)
    return coords


def _build_masks_and_indices(
    id_to_idx: Dict[int, int],
    coords_um: np.ndarray,
    num_neurons: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build boolean masks and dense index arrays for sensory & motor populations."""
    lc4_idx = _resolve_indices(LC_4S_IDS, id_to_idx)
    # Partition LC4 into left/right optic lobes using lateral X coordinate
    if len(lc4_idx) > 0:
        lc4_left_idx = lc4_idx[coords_um[lc4_idx, 0] < 0]
        lc4_right_idx = lc4_idx[coords_um[lc4_idx, 0] >= 0]
        if len(lc4_left_idx) == 0 or len(lc4_right_idx) == 0:
            half = len(lc4_idx) // 2
            lc4_left_idx = lc4_idx[:half]
            lc4_right_idx = lc4_idx[half:]
    else:
        lc4_left_idx = np.empty(0, dtype=np.int64)
        lc4_right_idx = np.empty(0, dtype=np.int64)

    sugar_idx = _resolve_indices(SUGAR_GRN_IDS, id_to_idx)
    bitter_idx = _resolve_indices(BITTER_GRN_IDS, id_to_idx)
    p9_idx = _resolve_indices([NAMED_NEURONS["P9_left"], NAMED_NEURONS["P9_right"]], id_to_idx)

    dna01_idx = _resolve_indices([NAMED_NEURONS["DNa01_left"], NAMED_NEURONS["DNa01_right"]], id_to_idx)
    dna02_idx = _resolve_indices([NAMED_NEURONS["DNa02_left"], NAMED_NEURONS["DNa02_right"]], id_to_idx)
    p9_odn1_idx = _resolve_indices(
        [NAMED_NEURONS["P9_oDN1_left"], NAMED_NEURONS["P9_oDN1_right"]], id_to_idx
    )
    mdn_idx = _resolve_indices(
        [NAMED_NEURONS[f"MDN_{k}"] for k in range(1, 5)], id_to_idx
    )
    gf_idx = _resolve_indices(
        [NAMED_NEURONS["Giant_Fiber_1"], NAMED_NEURONS["Giant_Fiber_2"]], id_to_idx
    )
    mn9_idx = _resolve_indices([NAMED_NEURONS["MN9_left"], NAMED_NEURONS["MN9_right"]], id_to_idx)

    motor_left_idx = _resolve_indices(
        [NAMED_NEURONS["DNa01_left"], NAMED_NEURONS["DNa02_left"], NAMED_NEURONS["P9_oDN1_left"]],
        id_to_idx,
    )
    motor_right_idx = _resolve_indices(
        [NAMED_NEURONS["DNa01_right"], NAMED_NEURONS["DNa02_right"], NAMED_NEURONS["P9_oDN1_right"]],
        id_to_idx,
    )

    sensory_all_idx = np.unique(np.concatenate([lc4_idx, sugar_idx, bitter_idx, p9_idx]))
    motor_all_idx = np.unique(
        np.concatenate([dna01_idx, dna02_idx, p9_odn1_idx, mdn_idx, gf_idx, mn9_idx])
    )

    indices: Dict[str, np.ndarray] = {
        "sensory_lc4": lc4_idx,
        "sensory_lc4_left": lc4_left_idx,
        "sensory_lc4_right": lc4_right_idx,
        "sensory_sugar_grn": sugar_idx,
        "sensory_bitter_grn": bitter_idx,
        "sensory_p9": p9_idx,
        "sensory_all": sensory_all_idx,
        "motor_dna01": dna01_idx,
        "motor_dna02": dna02_idx,
        "motor_p9_odn1": p9_odn1_idx,
        "motor_mdn": mdn_idx,
        "motor_giant_fiber": gf_idx,
        "motor_mn9": mn9_idx,
        "motor_left": motor_left_idx,
        "motor_right": motor_right_idx,
        "motor_all": motor_all_idx,
    }
    masks = {name: _indices_to_mask(idx, num_neurons) for name, idx in indices.items()}
    return masks, indices


def _scipy_csr_to_torch_csr(w_csr: sp.csr_matrix, device: str | torch.device = "cpu") -> torch.Tensor:
    """Zero-copy-friendly conversion from SciPy CSR to PyTorch CSR tensor."""
    crow = torch.from_numpy(w_csr.indptr.astype(np.int64, copy=False))
    col = torch.from_numpy(w_csr.indices.astype(np.int64, copy=False))
    val = torch.from_numpy(w_csr.data.astype(np.float32, copy=False))
    tensor = torch.sparse_csr_tensor(crow, col, val, size=w_csr.shape, dtype=torch.float32)
    if str(device) != "cpu":
        tensor = tensor.to(device=device)
    return tensor


def load_connectome(
    device: str = "cpu",
    completeness_path: Path = DEFAULT_COMPLETENESS_PATH,
    connectivity_path: Path = DEFAULT_CONNECTIVITY_PATH,
    sez_path: Path = DEFAULT_SEZ_PATH,
    cache_dir: Path = CACHE_DIR,
    coord_path: Optional[Path] = None,
    force_rebuild: bool = False,
    verbose: bool = True,
) -> ConnectomeData:
    """Load the FlyWire v783 connectome with sub-second cached artifact startup.

    Parameters
    ----------
    device:
        Target PyTorch device for ``w_csr_torch`` (``'cpu'`` or ``'cuda'``).
    completeness_path:
        Path to ``2025_Completeness_783.csv``.
    connectivity_path:
        Path to ``2025_Connectivity_783.parquet``.
    sez_path:
        Optional path to ``sez_neurons.pickle``.
    cache_dir:
        Directory for cached ``.npz`` and ``.pt`` artifacts.
    coord_path:
        Optional explicit CSV/Parquet path with 3D soma coordinates.
    force_rebuild:
        Recompute matrices, coordinates, and caches from raw files.
    verbose:
        Print timing and dataset summary diagnostics.
    """
    t0 = time.perf_counter()
    cache_dir = Path(cache_dir)
    scipy_cache = cache_dir / "connectome_w_csr.npz"
    meta_cache = cache_dir / "connectome_meta.npz"
    torch_cache = cache_dir / "connectome_w_csr.pt"

    sez_neurons: Dict[str, List[int]] = {}
    if Path(sez_path).exists():
        with open(sez_path, "rb") as f:
            sez_neurons = pickle.load(f)

    if (
        not force_rebuild
        and coord_path is None
        and scipy_cache.exists()
        and meta_cache.exists()
        and torch_cache.exists()
    ):
        w_csr_scipy = sp.load_npz(scipy_cache).astype(np.float32)
        meta = np.load(meta_cache, allow_pickle=False)
        root_ids = meta["root_ids"]
        coords_um = meta["coords_um"]
        coords_source = str(meta["coords_source"].item())
        total_synapses = int(meta["total_synapses"].item())
        num_neurons = int(root_ids.shape[0])
        id_to_idx = {int(rid): i for i, rid in enumerate(root_ids)}

        try:
            w_csr_torch = torch.load(torch_cache, map_location="cpu", weights_only=False)
            if str(device) != "cpu":
                w_csr_torch = w_csr_torch.to(device=device)
        except Exception:
            w_csr_torch = _scipy_csr_to_torch_csr(w_csr_scipy, device=device)

        masks, indices = _build_masks_and_indices(id_to_idx, coords_um, num_neurons)
        elapsed = time.perf_counter() - t0
        if verbose:
            print(
                f"[data_loader] Loaded cached v783 connectome in {elapsed:.3f}s "
                f"({num_neurons:,} neurons, {w_csr_scipy.nnz:,} edges, "
                f"{total_synapses:,} synapses, coords={coords_source})"
            )
        return ConnectomeData(
            num_neurons=num_neurons,
            num_edges=int(w_csr_scipy.nnz),
            total_synapses=total_synapses,
            root_ids=root_ids,
            id_to_idx=id_to_idx,
            w_csr_scipy=w_csr_scipy,
            w_csr_torch=w_csr_torch,
            coords_um=coords_um,
            coords_source=coords_source,
            masks=masks,
            indices=indices,
            sez_neurons=sez_neurons,
        )

    # Cold build from canonical CSV + Parquet
    df_comp = pd.read_csv(completeness_path)
    id_col = "Unnamed: 0" if "Unnamed: 0" in df_comp.columns else df_comp.columns[0]
    root_ids = df_comp[id_col].to_numpy(dtype=np.int64)
    num_neurons = int(root_ids.shape[0])
    id_to_idx = {int(rid): i for i, rid in enumerate(root_ids)}

    df_conn = pd.read_parquet(
        connectivity_path,
        columns=[
            "Presynaptic_Index",
            "Postsynaptic_Index",
            "Connectivity",
            "Excitatory x Connectivity",
        ],
    )
    post_idx = df_conn["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    pre_idx = df_conn["Presynaptic_Index"].to_numpy(dtype=np.int32)
    weights = df_conn["Excitatory x Connectivity"].to_numpy(dtype=np.float32)
    total_synapses = int(df_conn["Connectivity"].sum())

    # W[post, pre] = sign * synaptic_count so W @ spikes gives post-synaptic input
    w_csr_scipy = sp.coo_matrix(
        (weights, (post_idx, pre_idx)),
        shape=(num_neurons, num_neurons),
        dtype=np.float32,
    ).tocsr()
    w_csr_scipy.sum_duplicates()
    w_csr_scipy.sort_indices()

    coords_um, coords_source = _try_load_external_coordinates(
        id_to_idx=id_to_idx,
        num_neurons=num_neurons,
        extra_coord_path=coord_path,
    )
    if coords_um is None:
        coords_um = _compute_anatomical_3d_embedding(w_csr_scipy, id_to_idx)
        coords_source = "spectral_anatomical_fallback"

    masks, indices = _build_masks_and_indices(id_to_idx, coords_um, num_neurons)

    # Save cached artifacts
    cache_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(scipy_cache, w_csr_scipy)
    np.savez(
        meta_cache,
        root_ids=root_ids,
        coords_um=coords_um,
        coords_source=np.array(coords_source),
        total_synapses=np.array(total_synapses, dtype=np.int64),
    )
    w_csr_cpu_torch = _scipy_csr_to_torch_csr(w_csr_scipy, device="cpu")
    torch.save(w_csr_cpu_torch, torch_cache)
    w_csr_torch = w_csr_cpu_torch.to(device=device) if str(device) != "cpu" else w_csr_cpu_torch

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"[data_loader] Built & cached v783 connectome in {elapsed:.3f}s "
            f"({num_neurons:,} neurons, {w_csr_scipy.nnz:,} edges, "
            f"{total_synapses:,} synapses, coords={coords_source})"
        )

    return ConnectomeData(
        num_neurons=num_neurons,
        num_edges=int(w_csr_scipy.nnz),
        total_synapses=total_synapses,
        root_ids=root_ids,
        id_to_idx=id_to_idx,
        w_csr_scipy=w_csr_scipy,
        w_csr_torch=w_csr_torch,
        coords_um=coords_um,
        coords_source=coords_source,
        masks=masks,
        indices=indices,
        sez_neurons=sez_neurons,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build, cache, and inspect the FlyWire FAFB v783 connectome."
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target device for PyTorch CSR tensor.",
    )
    parser.add_argument(
        "--fetch-coords",
        action="store_true",
        help="Attempt to download official FlyWire Codex v783 coordinates.",
    )
    parser.add_argument(
        "--coord-path",
        type=Path,
        default=None,
        help="Optional explicit CSV/Parquet file containing neuron 3D coordinates.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of cached connectome artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    coord_path = args.coord_path
    if args.fetch_coords:
        fetched = fetch_flywire_coordinates()
        if fetched is not None and coord_path is None:
            coord_path = fetched

    data = load_connectome(
        device=args.device,
        coord_path=coord_path,
        force_rebuild=args.rebuild or args.fetch_coords,
        verbose=True,
    )
    print(f"  W_scipy shape/nnz: {data.w_csr_scipy.shape} / {data.w_csr_scipy.nnz:,} ({data.w_csr_scipy.dtype})")
    print(f"  W_torch device/layout: {data.w_csr_torch.device} / {data.w_csr_torch.layout}")
    print(
        f"  Coords (um): shape={data.coords_um.shape}, "
        f"min={data.coords_um.min(axis=0).round(1)}, max={data.coords_um.max(axis=0).round(1)}"
    )
    print("  Population sizes:")
    for key in (
        "sensory_lc4",
        "sensory_lc4_left",
        "sensory_lc4_right",
        "sensory_sugar_grn",
        "sensory_bitter_grn",
        "sensory_p9",
        "motor_dna01",
        "motor_dna02",
        "motor_p9_odn1",
        "motor_mdn",
        "motor_giant_fiber",
        "motor_mn9",
    ):
        print(f"    - {key}: {int(data.masks[key].sum())}")


if __name__ == "__main__":
    main()
