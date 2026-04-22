from __future__ import annotations

import os
import random
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from PIL import Image

from .hsja_dist import hsja_dist as hsja

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import deep_hash_wrapper as hash_utils

# Keep the original workaround from the uploaded paper script.
torch.hub._validate_not_a_forked_repo = lambda a, b, c: True


ArrayLike = Union[np.ndarray, torch.Tensor]
SUPPORTED_HASH_TYPES = ["pdq", "rdpdq", "phash", "rdphash", "neuralhash", "kalahash", "dinohash", "hybridhash"]


@dataclass
class AttackResult:
    adv_image: np.ndarray            # uint8 HWC RGB
    final_distance: float           # distance returned by HSJA
    hash_distance: int              # source-vs-adv hash Hamming distance
    queries: int                    # unavailable from current hsja_dist API -> 0
    success: bool
    output_path: str


class HashModel:
    def __init__(self, hash_type: str, device: str = "cpu") -> None:
        hash_type = str(hash_type).lower()
        if hash_type not in SUPPORTED_HASH_TYPES:
            raise ValueError(
                f"Unsupported hash_type: {hash_type}. Expected one of {SUPPORTED_HASH_TYPES}."
            )

        self.hash_type = hash_type
        self.device = device
        self.pool = None

        self.is_classical_hash = self.hash_type in ["pdq", "rdpdq", "phash", "rdphash"]
        self.evaluator = None

        if self.is_classical_hash:
            import sys
            CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
            PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
            sys.path.insert(0, PROJECT_ROOT)
            from hash_wrapper import PDQ, pHash

            if self.hash_type == "pdq":
                self.evaluator = PDQ(
                    (128, 128),
                    redistribute=False,
                    key=" ",
                    drop_DC=False,
                    Q_path=None,
                )
            elif self.hash_type == "rdpdq":
                self.evaluator = PDQ(
                    (128, 128),
                    redistribute=True,
                    key=" ",
                    drop_DC=False,
                    Q_path="hashes/CORE-PHash/PDQ_redistribution.npy",
                )
            elif self.hash_type == "phash":
                self.evaluator = pHash(
                    (128, 128),
                    redistribute=False,
                    key=" ",
                    drop_DC=False,
                    Q_path=None,
                )
            elif self.hash_type == "rdphash":
                self.evaluator = pHash(
                    (128, 128),
                    redistribute=True,
                    key=" ",
                    drop_DC=True,
                    Q_path="../hashes/CORE-PHash/pHash_redistribution.npy",
                )

    def _to_uint8_hwc_rgb(self, image) -> np.ndarray:
        """
        Convert a single image to uint8 RGB HWC.
        Accepted input:
          - numpy/tensor [C,H,W]
          - numpy/tensor [H,W,C]
        """
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        else:
            image = np.asarray(image)

        if image.ndim != 3:
            raise ValueError(f"Expected 3D image, got shape {image.shape}")

        # CHW -> HWC
        if image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
            image = np.transpose(image, (1, 2, 0))

        if image.shape[-1] != 3:
            raise ValueError(f"Expected RGB image with 3 channels, got shape {image.shape}")

        if np.issubdtype(image.dtype, np.floating):
            max_val = float(image.max()) if image.size else 0.0
            min_val = float(image.min()) if image.size else 0.0

            if min_val >= 0.0 and max_val <= 1.0:
                image = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
            else:
                image = np.clip(np.round(image), 0, 255).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)

        return image

    def _to_float_chw_tensor(self, image) -> torch.Tensor:
        """
        Convert a single image to float tensor [C,H,W] in [0,1].
        Accepted input:
          - numpy/tensor [C,H,W]
          - numpy/tensor [H,W,C]
        """
        if isinstance(image, torch.Tensor):
            x = image.detach().clone()
        else:
            x = torch.from_numpy(np.asarray(image))

        if x.ndim != 3:
            raise ValueError(f"Expected 3D image, got shape {tuple(x.shape)}")

        # HWC -> CHW
        if x.shape[-1] in (1, 3) and x.shape[0] not in (1, 3):
            x = x.permute(2, 0, 1)

        if x.shape[0] not in (1, 3):
            raise ValueError(f"Expected [C,H,W], got {tuple(x.shape)}")

        x = x.float()
        if x.max() > 1.0:
            x = x / 255.0

        return x

    def _compute_bits_classical(self, image) -> np.ndarray:
        """
        PDQ / pHash path.
        Input may be CHW float or HWC uint8, but evaluator always receives HWC RGB uint8.
        """
        image_hwc = self._to_uint8_hwc_rgb(image)

        # Your wrapper expects HWC RGB numpy array here.
        processed_img = self.evaluator.downsample(image_hwc, use_matrix=False)
        digest, _ = self.evaluator.compute_digest(processed_img, use_matrix=False)

        return np.asarray(digest, dtype=bool)

    def _compute_bits_neural(self, image) -> torch.Tensor:
        """
        Neural hash path.
        Input may be CHW float or HWC uint8, but embed_tensor receives BCHW float tensor.
        """
        x = self._to_float_chw_tensor(image).unsqueeze(0).to(self.device)

        embedding = hash_utils.embed_tensor(x, self.hash_type)
        projection_tensor = hash_utils.hash_projection_tensor(
            self.hash_type,
            device=embedding.device,
            dtype=embedding.dtype,
        )
        logits = hash_utils.hash_logits_from_embedding(
            embedding,
            self.hash_type,
            projection_tensor=projection_tensor,
        ).squeeze(0)

        return (logits > 0).to(dtype=torch.bool).detach().cpu()

    def _compute_bits(self, image):
        if self.is_classical_hash:
            return self._compute_bits_classical(image)
        return self._compute_bits_neural(image)

    def predict(self, images):
        """
        Accept:
          - [C,H,W]
          - [H,W,C]
          - [N,C,H,W]
          - [N,H,W,C]

        Return:
          numpy bool array of shape [N, num_bits]
        """
        if isinstance(images, torch.Tensor):
            x = images.detach().cpu()
        else:
            x = np.asarray(images)

        if x.ndim == 3:
            batch = [x]
        elif x.ndim == 4:
            batch = [x[i] for i in range(x.shape[0])]
        else:
            raise ValueError(
                f"Expected image or image batch with 3 or 4 dims, got shape {x.shape}"
            )

        outputs = [np.asarray(self._compute_bits(img), dtype=bool).reshape(-1) for img in batch]
        return np.stack(outputs, axis=0)


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def _resolve_device(device: Optional[str]) -> str:
    if device is not None:
        return str(device)
    return "cuda:1" if torch.cuda.is_available() else "cpu"


def _set_global_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _uint8_hwc_to_float_chw(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape [H,W,3], got {image.shape}")
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            max_val = float(image.max()) if image.size else 0.0
            if max_val <= 1.0:
                image = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
            else:
                image = np.clip(np.round(image), 0, 255).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)
    return np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1))


def _float_chw_to_uint8_hwc(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"Expected CHW image with shape [3,H,W], got {image.shape}")
    image = np.clip(np.transpose(image, (1, 2, 0)), 0.0, 1.0)
    return np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)


def _load_rgb_uint8_from_path(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def _resolve_source_rgb_uint8(
    source_image_path: Optional[str],
    *,
    source_image_tensor: Optional[ArrayLike] = None,
) -> np.ndarray:
    if source_image_tensor is not None:
        arr = source_image_tensor.detach().cpu().numpy() if isinstance(source_image_tensor, torch.Tensor) else np.asarray(source_image_tensor)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D image array, got {arr.shape}")

        if arr.shape[-1] == 3:
            if arr.dtype == np.uint8:
                return arr.copy()
            max_val = float(arr.max()) if arr.size else 0.0
            if np.issubdtype(arr.dtype, np.floating) and max_val <= 1.0:
                return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            return np.clip(np.round(arr), 0, 255).astype(np.uint8)

        if arr.shape[0] == 3:
            return _float_chw_to_uint8_hwc(arr.astype(np.float32))

        raise ValueError(
            "source_image_tensor must be RGB HWC or CHW; "
            f"got shape {arr.shape}"
        )

    if source_image_path is None:
        raise ValueError("Either source_image_tensor (RGB numpy array) or source_image_path must be provided.")

    return _load_rgb_uint8_from_path(source_image_path)


def _l2_norm_uint8(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32) / 255.0
    b = np.asarray(b, dtype=np.float32) / 255.0
    return float(np.linalg.norm((a - b).reshape(-1), ord=2))


def _hamming_distance_bits(bits_a: Any, bits_b: Any) -> int:
    a = np.asarray(bits_a, dtype=bool).reshape(-1)
    b = np.asarray(bits_b, dtype=bool).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Hash shape mismatch: {a.shape} vs {b.shape}")
    return int(np.count_nonzero(a != b))


# -----------------------------------------------------------------------------
# Core attack
# -----------------------------------------------------------------------------

def run_attack(
    *,
    source_image_path: Optional[str],
    source_image_tensor: Optional[ArrayLike],
    hash_type: str,
    output_path: str,
    epsilon: float,
    steps: int,
    device: Optional[str] = None,
    random_seed: Optional[int] = None,
    threshold: Optional[float] = None,
) -> AttackResult:
    """
    Run the paper's HSJA-based avoidance/evasion attack on a single RGB image,
    but use the same hash wrapper style as your PGD code via hash_utils.

    Parameters
    ----------
    source_image_tensor:
        Preferred input. RGB image as HWC numpy array (uint8 or float) or CHW tensor/array.
    epsilon:
        Passed through to hsja_dist as `eps`, following the uploaded implementation.
    steps:
        Number of HSJA iterations (`num_iterations`).
    threshold:
        Accepted for interface compatibility. This HSJA wrapper does not use it.
    """
    del threshold  # compatibility only for wrapper parity

    # torch_device = _resolve_device(device)
    torch_device = "cuda:1" if torch.cuda.is_available() else "cpu"
    _set_global_seed(random_seed)

    source_rgb = _resolve_source_rgb_uint8(
        source_image_path,
        source_image_tensor=source_image_tensor,
    )
    source_chw = _uint8_hwc_to_float_chw(source_rgb)

    model = HashModel(hash_type=hash_type, device=torch_device)

    perturbed, dist = hsja(
        model,
        source_chw,
        clip_max=1,
        clip_min=0,
        constraint="l1",
        num_iterations=int(steps),
        gamma=1.0,
        stepsize_search="geometric_progression",
        max_num_evals=124,
        init_num_evals=64,
        eps=float(epsilon),
    )

    adv_rgb = _float_chw_to_uint8_hwc(np.asarray(perturbed, dtype=np.float32))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    Image.fromarray(adv_rgb).save(output_path)

    source_bits = model.predict(source_chw[None, ...])[0]
    adv_bits = model.predict(np.asarray(perturbed, dtype=np.float32)[None, ...])[0]
    hash_dist = _hamming_distance_bits(source_bits, adv_bits)

    return AttackResult(
        adv_image=adv_rgb,
        final_distance=float(dist),
        hash_distance=int(hash_dist),
        queries=0,
        success=bool(hash_dist > 0),
        output_path=output_path,
    )


# -----------------------------------------------------------------------------
# PGD-style public wrapper
# -----------------------------------------------------------------------------

def squint_attack(
    source_image_path: Optional[str],
    output_path: Optional[str],
    hash_type: str,
    epsilon: float,
    steps: int,
    alpha: float,
    progress_callback,
    *,
    reference_bits,
    reference_image_path: Optional[str],
    reference_image_tensor=None,
    init_image_path: Optional[str],
    score_mode: str = "distance",
    query_budget: Optional[int] = None,
    nes_samples: int = 0,
    nes_sigma: float = 0.0,
    device: Optional[str] = None,
    random_seed: Optional[int] = None,
    align_to_budget: bool = False,
    source_image_tensor=None,
    init_image_tensor=None,
    attack_mode: str = "evasion",
    target_image_path: Optional[str] = None,
    target_image_tensor=None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    HSJA-based avoidance/evasion wrapper with the same outer calling style as
    your PGD wrapper.

    Preferred input:
      - source_image_tensor: RGB numpy array with shape [H, W, 3]

    Returns
    -------
    dict
        {
          "adv_image": uint8 HWC numpy array,
          "best_distance": int,     # source-vs-adv hash Hamming distance
          "queries": 0,             # unavailable from current hsja_dist API
          "final_l2": float,
          "success": bool,
          "output_path": str,
          "attack_distance": float, # perturbation distance returned by hsja_dist
        }
    """
    del alpha
    del reference_bits, reference_image_path, reference_image_tensor
    del init_image_path, init_image_tensor
    del score_mode, query_budget, nes_samples, nes_sigma, align_to_budget
    del target_image_path, target_image_tensor

    if attack_mode.lower() != "evasion":
        raise ValueError(
            f"This wrapper only supports attack_mode='evasion'. Got {attack_mode!r}."
        )

    source_rgb = _resolve_source_rgb_uint8(
        source_image_path,
        source_image_tensor=source_image_tensor,
    )

    if output_path is None:
        tmpdir_obj = tempfile.TemporaryDirectory()
        output_path = os.path.join(tmpdir_obj.name, f"avoidance_{hash_type}_{attack_mode}.png")
    else:
        tmpdir_obj = None
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    result = run_attack(
        source_image_path=source_image_path,
        source_image_tensor=source_image_tensor,
        hash_type=hash_type,
        output_path=output_path,
        epsilon=float(epsilon),
        steps=int(steps),
        device=device,
        random_seed=random_seed,
        threshold=threshold,
    )

    if progress_callback is not None:
        progress_callback(steps, steps)

    final_l2 = _l2_norm_uint8(source_rgb, result.adv_image)

    out = {
        "adv_image": result.adv_image,
        "best_distance": int(result.hash_distance),
        "queries": int(result.queries),
        "final_l2": float(final_l2),
        "success": bool(result.success),
        "output_path": result.output_path,
        "attack_distance": float(result.final_distance),
    }

    if tmpdir_obj is not None:
        out["tmp_output_path"] = output_path

    return out
