import os
import random
import tempfile
from dataclasses import dataclass
from typing import Optional, Any, Dict

import numpy as np
import torch
from PIL import Image

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import deep_hash_wrapper as hash_utils


# ============================================================
# Constants
# ============================================================

DEFAULT_BLACKBOX_SCORE_MODE = "distance"
SUPPORTED_HASH_TYPES = ["neuralhash", "kalahash", "dinohash", "hybridhash"]


# ============================================================
# Input / format helpers
# ============================================================

def _normalize_input_tensor_01(x, device="cpu"):
    """
    Convert input image to torch tensor [1,C,H,W] in [0,1].

    Supports:
      - numpy array: HWC / HW / CHW
      - torch tensor: HWC / CHW / BCHW / BHWC
    """
    if isinstance(x, np.ndarray):
        t = torch.from_numpy(x)
    elif isinstance(x, torch.Tensor):
        t = x.detach().clone()
    else:
        raise TypeError(f"Unsupported input type: {type(x)}")

    t = t.to("cpu")

    if t.ndim == 2:
        t = t.unsqueeze(-1)

    if t.ndim == 3:
        if t.shape[0] in (1, 3) and t.shape[-1] not in (1, 3):
            t = t.unsqueeze(0)
        else:
            t = t.permute(2, 0, 1).unsqueeze(0)

    elif t.ndim == 4:
        if t.shape[-1] in (1, 3) and t.shape[1] not in (1, 3):
            t = t.permute(0, 3, 1, 2)
    else:
        raise ValueError(f"Unsupported input shape: {tuple(t.shape)}")

    t = t.float()
    if t.max() > 1.0:
        t = t / 255.0

    return t.to(device)


def _tensor_bchw_to_uint8_hwc(x: torch.Tensor) -> np.ndarray:
    """
    Convert [1,C,H,W] or [C,H,W] tensor in [0,1] to uint8 HWC numpy array.
    """
    x = x.detach().cpu()

    if x.ndim == 4:
        x = x.squeeze(0)

    if x.ndim == 3 and x.shape[0] in (1, 3):
        x = x.permute(1, 2, 0)

    x = torch.clamp(x, 0.0, 1.0)
    x = (x * 255.0).round().to(torch.uint8).numpy()

    if x.ndim == 3 and x.shape[2] == 1:
        x = x[:, :, 0]

    return x


def _to_hwc_float01(x):
    """
    Convert image/tensor to torch HWC float tensor in [0,1].
    """
    if isinstance(x, torch.Tensor):
        t = x.detach().cpu()

        if t.ndim == 4:
            t = t.squeeze(0)

        if t.ndim == 2:
            t = t.unsqueeze(-1)

        if t.ndim == 3 and t.shape[0] in (1, 3) and t.shape[-1] not in (1, 3):
            t = t.permute(1, 2, 0)

        t = t.float()
        if t.max() > 1.0:
            t = t / 255.0
        return t

    arr = np.asarray(x)
    t = torch.from_numpy(arr)

    if t.ndim == 2:
        t = t.unsqueeze(-1)

    if t.ndim == 3 and t.shape[0] in (1, 3) and t.shape[-1] not in (1, 3):
        t = t.permute(1, 2, 0)

    t = t.float()
    if t.max() > 1.0:
        t = t / 255.0
    return t


def l2_norm(image_a, image_b):
    """
    Compute L2 norm in [0,1] space.
    """
    a = _to_hwc_float01(image_a)
    b = _to_hwc_float01(image_b)

    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in l2_norm: {tuple(a.shape)} vs {tuple(b.shape)}")

    return float(torch.linalg.vector_norm((a - b).reshape(-1), ord=2))


# ============================================================
# Path / image helpers
# ============================================================

def _load_rgb(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float32)


def _load_rgb_tensor_01(path: str, device):
    src_rgb = _load_rgb(path)
    return torch.tensor(src_rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)


def _resolve_source_tensor(source_image_path: Optional[str], *, source_image_tensor, device):
    if source_image_tensor is not None:
        return _normalize_input_tensor_01(source_image_tensor, device=device)
    if source_image_path is None:
        raise ValueError("Either source_image_tensor or source_image_path must be provided.")
    return _load_rgb_tensor_01(source_image_path, device=device)


def _resolve_init_tensor(*, init_image_path: Optional[str], init_image_tensor, source_fallback, device):
    if init_image_tensor is not None:
        return _normalize_input_tensor_01(init_image_tensor, device=device)
    if init_image_path is not None:
        return _load_rgb_tensor_01(init_image_path, device=device)
    return source_fallback.clone().detach()


# ============================================================
# Hash helpers: same style as NES
# ============================================================

def _compute_hash_logits_from_tensor(x_tensor_01: torch.Tensor, hash_type: str) -> torch.Tensor:
    """
    Use the same hash pipeline style as the NES code:
      embed_tensor -> projection -> logits
    """
    embedding = hash_utils.embed_tensor(x_tensor_01.to("cpu"), hash_type)
    projection_tensor = hash_utils.hash_projection_tensor(
        hash_type,
        device=embedding.device,
        dtype=embedding.dtype,
    )
    logits = hash_utils.hash_logits_from_embedding(
        embedding,
        hash_type,
        projection_tensor=projection_tensor,
    ).squeeze(0)
    return logits


def _compute_hash_bits_from_tensor(x_tensor_01: torch.Tensor, hash_type: str) -> torch.Tensor:
    logits = _compute_hash_logits_from_tensor(x_tensor_01, hash_type)
    bits = logits > 0
    return bits.to(dtype=torch.bool, device="cpu")


def _resolve_reference_bits(
    reference_bits,
    *,
    reference_image_path: Optional[str],
    reference_image_tensor,
    hash_type: str,
    device,
):
    """
    Resolve reference bits either from explicit bits, a tensor/array image,
    or an image path.
    """
    if reference_bits is not None:
        if isinstance(reference_bits, np.ndarray):
            ref_bits = torch.from_numpy(reference_bits)
        else:
            ref_bits = reference_bits.detach().clone()

        if ref_bits.dim() == 2:
            ref_bits = ref_bits.squeeze(0)

        if ref_bits.dim() != 1:
            raise ValueError(f"reference_bits must be shape [B] or [1,B], got {tuple(ref_bits.shape)}")

        return ref_bits.to(device=device, dtype=torch.bool)

    if reference_image_tensor is not None:
        ref_tensor = _normalize_input_tensor_01(reference_image_tensor, device=device)
    elif reference_image_path is not None:
        ref_tensor = _load_rgb_tensor_01(reference_image_path, device=device)
    else:
        raise ValueError("Need one of reference_bits, reference_image_tensor, or reference_image_path.")

    return _compute_hash_bits_from_tensor(ref_tensor, hash_type).to(device=device)


def _hamming_distance_bits(bits_a: torch.Tensor, bits_b: torch.Tensor) -> int:
    a = bits_a.detach().to(dtype=torch.bool).flatten().cpu()
    b = bits_b.detach().to(dtype=torch.bool).flatten().cpu()
    if a.numel() != b.numel():
        raise ValueError(f"Hash length mismatch: {a.numel()} vs {b.numel()}")
    return int(torch.logical_xor(a, b).sum().item())


# ============================================================
# PGD helpers
# ============================================================

def _set_global_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _resolve_device(device: Optional[str] = None) -> str:
    if device is None or str(device).strip().lower() == "auto":
        return "cuda:1" if torch.cuda.is_available() else "cpu"
    return str(device)


def _resolve_threshold(hash_type: str, threshold: Optional[float]) -> float:
    if threshold is not None:
        return float(threshold)
    return float(hash_utils.HASH_DEFAULT_THRESHOLDS[hash_type])


def _project_full_l2(
    x_color: torch.Tensor,
    x0_color: torch.Tensor,
    epsilon_l2: float,
) -> torch.Tensor:
    """
    Project x_color onto the L2 ball centered at x0_color in full image space.
    Both are in [0,1].
    """
    delta = x_color - x0_color
    norm = torch.linalg.vector_norm(delta.reshape(-1), ord=2)

    if norm > epsilon_l2:
        delta = delta * (epsilon_l2 / (norm + 1e-12))

    return torch.clamp(x0_color + delta, 0.0, 1.0)


def _compute_attack_loss(
    logits: torch.Tensor,
    *,
    attack_goal: str,
    reference_bits: Optional[torch.Tensor],
    target_bits: Optional[torch.Tensor],
) -> torch.Tensor:
    """
    Differentiable surrogate loss.

    Evasion:
      want attacked bits to differ from reference bits
      -> minimize mean(reference_sign * logits)

    Collision:
      want attacked bits to match target bits
      -> minimize -mean(target_sign * logits)
    """
    if attack_goal == "evasion":
        if reference_bits is None:
            raise ValueError("reference_bits required for evasion attack")
        reference_sign = torch.where(
            reference_bits.to(logits.device),
            torch.ones_like(logits),
            -torch.ones_like(logits),
        )
        return (reference_sign * logits).mean()

    if attack_goal == "collision":
        if target_bits is None:
            raise ValueError("target_bits required for collision attack")
        target_sign = torch.where(
            target_bits.to(logits.device),
            torch.ones_like(logits),
            -torch.ones_like(logits),
        )
        return -(target_sign * logits).mean()

    raise ValueError(f"Unsupported attack_goal: {attack_goal}")


@dataclass
class AttackResult:
    success: bool
    initial_distance: float
    final_distance: float
    queries: int
    output_path: Optional[str]


# ============================================================
# Core PGD implementation
# ============================================================

def run_attack(
    source_image_path: Optional[str],
    hash_type: str,
    output_path: Optional[str],
    attack_goal: str,
    epsilon: float,
    threshold: Optional[float],
    steps: int,
    alpha: float,
    device: Optional[str] = None,
    random_seed: Optional[int] = None,
    source_image_tensor=None,
    target_image_path: Optional[str] = None,
    target_image_tensor=None,
    reference_bits=None,
    reference_image_path: Optional[str] = None,
    reference_image_tensor=None,
    init_image_path: Optional[str] = None,
    init_image_tensor=None,
) -> AttackResult:
    """
    White-box PGD attack.

    Evasion:
      - attack away from the reference hash
      - if reference_bits/reference_image_* not given, default to source image hash

    Collision:
      - attack toward target hash
      - requires target_image_path or target_image_tensor, unless reference_bits
        is explicitly used as the target bits
    """
    hash_type = str(hash_type).lower()
    if hash_type not in SUPPORTED_HASH_TYPES:
        raise ValueError(f"Unsupported hash_type: {hash_type}")

    attack_goal = str(attack_goal).lower()
    if attack_goal not in ("evasion", "collision"):
        raise ValueError("attack_goal must be 'evasion' or 'collision'")

    torch_device = "cuda:1"
    _set_global_seed(random_seed)

    epsilon = float(epsilon)
    steps = int(steps)
    alpha = float(alpha)
    _ = _resolve_threshold(hash_type, threshold)  # kept for API compatibility

    x0_color = _resolve_source_tensor(
        source_image_path,
        source_image_tensor=source_image_tensor,
        device=torch_device,
    )

    x = _resolve_init_tensor(
        init_image_path=init_image_path,
        init_image_tensor=init_image_tensor,
        source_fallback=x0_color,
        device=torch_device,
    )

    if attack_goal == "evasion":
        if reference_bits is None and reference_image_path is None and reference_image_tensor is None:
            ref_bits = _compute_hash_bits_from_tensor(x0_color, hash_type).to(torch_device)
        else:
            ref_bits = _resolve_reference_bits(
                reference_bits,
                reference_image_path=reference_image_path,
                reference_image_tensor=reference_image_tensor,
                hash_type=hash_type,
                device=torch_device,
            )
        target_bits = None

        initial_logits = _compute_hash_logits_from_tensor(x0_color, hash_type).to(torch_device)
        initial_bits = initial_logits > 0
        initial_distance = float(_hamming_distance_bits(initial_bits, ref_bits))
    else:
        if target_image_tensor is not None:
            target_tensor = _normalize_input_tensor_01(target_image_tensor, device=torch_device)
            target_bits = _compute_hash_bits_from_tensor(target_tensor, hash_type).to(torch_device)
        elif target_image_path is not None:
            target_tensor = _load_rgb_tensor_01(target_image_path, device=torch_device)
            target_bits = _compute_hash_bits_from_tensor(target_tensor, hash_type).to(torch_device)
        elif reference_bits is not None:
            if isinstance(reference_bits, np.ndarray):
                target_bits = torch.from_numpy(reference_bits).to(torch_device, dtype=torch.bool)
            else:
                target_bits = reference_bits.detach().clone().to(torch_device, dtype=torch.bool)
            if target_bits.dim() == 2:
                target_bits = target_bits.squeeze(0)
        else:
            raise ValueError(
                "collision attack requires target_image_path, target_image_tensor, or explicit reference_bits"
            )

        ref_bits = None
        initial_logits = _compute_hash_logits_from_tensor(x0_color, hash_type).to(torch_device)
        initial_bits = initial_logits > 0
        initial_distance = float(_hamming_distance_bits(initial_bits, target_bits))

    best_x = x.clone().detach()
    best_distance = initial_distance

    for step_idx in range(steps):
        x = x.detach().clone().requires_grad_(True)

        logits = _compute_hash_logits_from_tensor(x, hash_type).to(torch_device)
        loss = _compute_attack_loss(
            logits,
            attack_goal=attack_goal,
            reference_bits=ref_bits,
            target_bits=target_bits,
        )

        grad = torch.autograd.grad(loss, x)[0]
        grad_norm = torch.linalg.vector_norm(grad.reshape(-1), ord=2)

        if grad_norm > 1e-12:
            grad = grad / (grad_norm + 1e-12)

        # Gradient descent on the attack loss
        x_candidate = x - alpha * grad
        x_candidate = _project_full_l2(
            x_color=x_candidate.detach(),
            x0_color=x0_color,
            epsilon_l2=epsilon,
        )

        with torch.no_grad():
            cand_logits = _compute_hash_logits_from_tensor(x_candidate, hash_type).to(torch_device)
            cand_bits = cand_logits > 0

            if attack_goal == "evasion":
                cand_distance = float(_hamming_distance_bits(cand_bits, ref_bits))
                improved = cand_distance > best_distance
            else:
                cand_distance = float(_hamming_distance_bits(cand_bits, target_bits))
                improved = cand_distance < best_distance

            if improved:
                best_distance = cand_distance
                best_x = x_candidate.clone().detach()

        x = x_candidate.detach()

    with torch.no_grad():
        final_logits = _compute_hash_logits_from_tensor(best_x, hash_type).to(torch_device)
        final_bits = final_logits > 0

        if attack_goal == "evasion":
            final_distance = float(_hamming_distance_bits(final_bits, ref_bits))
            success = final_distance > initial_distance
        else:
            final_distance = float(_hamming_distance_bits(final_bits, target_bits))
            success = final_distance < initial_distance

    if output_path is not None:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        Image.fromarray(_tensor_bchw_to_uint8_hwc(best_x)).save(output_path)

    return AttackResult(
        success=bool(success),
        initial_distance=float(initial_distance),
        final_distance=float(final_distance),
        queries=0,
        output_path=output_path,
    )


# ============================================================
# NES-style PGD wrapper
# ============================================================

def run_pgd_attack(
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
    score_mode: str = "distance",   # kept for interface compatibility
    query_budget: Optional[int] = None,  # unused, for compatibility
    nes_samples: int = 0,               # unused, for compatibility
    nes_sigma: float = 0.0,             # unused, for compatibility
    device: Optional[str] = None,
    random_seed: Optional[int] = None,
    align_to_budget: bool = False,      # unused, for compatibility
    source_image_tensor=None,
    init_image_tensor=None,
    attack_mode: str = "evasion",
    target_image_path: Optional[str] = None,
    target_image_tensor=None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    PGD wrapper with the same outer calling style as the NES wrapper.

    Returns:
      {
        "adv_image": uint8 HWC numpy array,
        "best_distance": int,
        "queries": 0,
        "final_l2": float,
      }
    """
    del score_mode, query_budget, nes_samples, nes_sigma, align_to_budget  # compatibility only

    torch_device = _resolve_device(device)
    _set_global_seed(random_seed)

    x0_color = _resolve_source_tensor(
        source_image_path,
        source_image_tensor=source_image_tensor,
        device=torch_device,
    )

    if output_path is None:
        tmpdir_obj = tempfile.TemporaryDirectory()
        output_path = os.path.join(tmpdir_obj.name, f"pgd_{hash_type}_{attack_mode}.png")
    else:
        tmpdir_obj = None
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    result = run_attack(
        source_image_path=source_image_path,
        source_image_tensor=source_image_tensor,
        hash_type=hash_type,
        output_path=output_path,
        attack_goal=attack_mode,
        epsilon=float(epsilon),
        threshold=threshold,
        steps=int(steps),
        alpha=float(alpha),
        device=torch_device,
        random_seed=random_seed,
        target_image_path=target_image_path,
        target_image_tensor=target_image_tensor,
        reference_bits=reference_bits,
        reference_image_path=reference_image_path,
        reference_image_tensor=reference_image_tensor,
        init_image_path=init_image_path,
        init_image_tensor=init_image_tensor,
    )

    if progress_callback is not None:
        progress_callback(steps, steps)

    adv_image = np.array(Image.open(output_path).convert("RGB"))
    final_l2 = l2_norm(_tensor_bchw_to_uint8_hwc(x0_color), adv_image)

    out = {
        "adv_image": adv_image,
        "best_distance": int(result.final_distance),
        "queries": int(result.queries),
        "final_l2": float(final_l2),
        "success": bool(result.success),
        "output_path": output_path,
    }

    if tmpdir_obj is not None:
        out["tmp_output_path"] = output_path

    return out