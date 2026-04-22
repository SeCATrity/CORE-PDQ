from __future__ import annotations

from typing import Dict, Optional, Any
from abc import ABC, abstractmethod
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import cv2
import torch
from PIL import Image

from hash_wrapper import UnifiedHashWrapper, hamming_distance

from .config import QUERY_BUDGET
from .norms import l2_norm

import deep_hash_wrapper as hash_utils


class ProposalStrategy(ABC):
    @abstractmethod
    def propose(self, state: Dict) -> np.ndarray:
        raise NotImplementedError

    def query_cost(self) -> int:
        return 1


# ============================================================
# Shared image helpers
# ============================================================
def _load_image_uint8(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB")).astype(np.uint8)


def _ensure_uint8_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float64)
    if arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(arr, 0.0, 255.0).round().astype(np.uint8)


def _ensure_low_uint8(image_low: np.ndarray) -> np.ndarray:
    arr = np.asarray(image_low)
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float64)
    if arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(arr, 0.0, 255.0).round().astype(np.uint8)


def _resolve_source_image(source_image_path: Optional[str], *, source_image_tensor=None) -> np.ndarray:
    if source_image_tensor is not None:
        return _ensure_uint8_image(source_image_tensor)
    if source_image_path is None:
        raise ValueError("Either source_image_tensor or source_image_path must be provided.")
    return _load_image_uint8(source_image_path)


def _resolve_target_image(target_image_path: Optional[str], *, target_image_tensor=None) -> np.ndarray:
    if target_image_tensor is not None:
        return _ensure_uint8_image(target_image_tensor)
    if target_image_path is None:
        raise ValueError("Either target_image_tensor or target_image_path must be provided for collision.")
    return _load_image_uint8(target_image_path)


def _match_shape(original_img: np.ndarray, image_low: np.ndarray, attacked_low: np.ndarray) -> np.ndarray:
    h, w = original_img.shape[:2]

    x_orig_float = original_img.astype(np.float64) / 255.0
    noise_low = (attacked_low.astype(np.float64) - image_low.astype(np.float64)) / 255.0

    noise_gray_full = cv2.resize(noise_low, (w, h), interpolation=cv2.INTER_NEAREST)
    noise_gray_3d = noise_gray_full[..., np.newaxis]

    channel_means = np.mean(x_orig_float, axis=(0, 1), keepdims=True)
    eps_safe = 1e-8

    delta_neg = noise_gray_3d * (x_orig_float / (channel_means + eps_safe))
    delta_pos = noise_gray_3d * ((1.0 - x_orig_float) / (1.0 - channel_means + eps_safe))
    delta_rgb = np.where(noise_gray_3d <= 0, delta_neg, delta_pos)

    attacked_full = np.clip(x_orig_float + delta_rgb, 0.0, 1.0)
    return (attacked_full * 255.0).round().astype(np.uint8)


# ============================================================
# UnifiedHashWrapper path (PDQ / pHash family)
# ============================================================
def _compute_low_hash(hash_wrapper: UnifiedHashWrapper, image_low: np.ndarray):
    digest = hash_wrapper.engine.compute_digest(_ensure_low_uint8(image_low))
    if isinstance(digest, tuple):
        return digest[0]
    return digest


def _resolve_reference_hash(hash_wrapper: UnifiedHashWrapper, *, reference_hash=None, reference_image=None):
    if reference_hash is not None:
        return reference_hash
    if reference_image is None:
        raise ValueError("Need either reference_hash or reference_image.")
    resolved_hash, _ = hash_wrapper.get_hash(reference_image)
    return resolved_hash


def _compute_objective_distance_wrapper(attack_mode: str, candidate_hash, *, source_hash, target_hash=None) -> int:
    if attack_mode == "evasion":
        return int(hamming_distance(source_hash, candidate_hash))
    if attack_mode == "collision":
        if target_hash is None:
            raise ValueError("target_hash is required for collision mode.")
        return int(hamming_distance(target_hash, candidate_hash))
    raise ValueError(f"Unsupported attack_mode: {attack_mode}")


def _is_better(attack_mode: str, candidate_value: int, best_value: Optional[int]) -> bool:
    if best_value is None:
        return True
    if attack_mode == "evasion":
        return candidate_value > best_value
    if attack_mode == "collision":
        return candidate_value < best_value
    raise ValueError(f"Unsupported attack_mode: {attack_mode}")


class NESProposer(ProposalStrategy):
    def __init__(self, epsilon: float, sigma: float = 0.1, eta: float = 0.2, sample_size: int = 20):
        self.epsilon = float(epsilon)
        self.sigma = float(sigma)
        self.eta = float(eta)
        self.sample_size = int(sample_size)

    def propose(self, state: Dict) -> np.ndarray:
        original_low = state["original_attack_res"].astype(np.float64)
        current_low = state["current_candidate_res"].astype(np.float64)
        source_hash = state["source_hash"]
        hash_wrapper = state["hash_wrapper"]
        attack_mode = state["attack_mode"]
        target_hash = state.get("target_hash")

        grad_estimate = np.zeros_like(current_low, dtype=np.float64)

        for _ in range(self.sample_size):
            noise = np.random.normal(size=current_low.shape)

            for direction in (1, -1):
                cand_low = np.clip(
                    current_low + direction * self.sigma * noise * 255.0,
                    0.0,
                    255.0,
                ).astype(np.uint8)

                cand_hash = _compute_low_hash(hash_wrapper, cand_low)
                obj_dist = _compute_objective_distance_wrapper(
                    attack_mode,
                    cand_hash,
                    source_hash=source_hash,
                    target_hash=target_hash,
                )

                score = float(obj_dist) if attack_mode == "evasion" else float(-obj_dist)
                grad_estimate += direction * score * noise

        grad_norm = np.linalg.norm(grad_estimate)
        if grad_norm > 1e-10:
            grad_estimate /= (grad_norm + 1e-10)

        proposed_update = np.clip(
            current_low + self.eta * grad_estimate * 255.0,
            0.0,
            255.0,
        )

        delta = proposed_update - original_low
        l2_val = np.linalg.norm(delta)
        eps_scaled = self.epsilon * 255.0

        if l2_val > eps_scaled:
            delta = delta * (eps_scaled / (l2_val + 1e-10))

        return np.clip(original_low + delta, 0.0, 255.0).round().astype(np.uint8)


def _run_nes_wrapper_attack(
    *,
    source_image: np.ndarray,
    output_path: Optional[str],
    hash_type: str,
    epsilon: float,
    steps: int,
    alpha: float,
    progress_callback,
    attack_mode: str,
    model_type: str,
    Q_path: Optional[str],
    target_image: Optional[np.ndarray],
    target_hash,
    sigma: float,
    sample_size: int,
    query_budget: Optional[int],
) -> Dict[str, Any]:
    resolved_model_type = "core" if hash_type.startswith("core") else model_type
    resolved_hash_type = hash_type[4:] if hash_type.startswith("core") else hash_type

    hash_wrapper = UnifiedHashWrapper(
        method=resolved_hash_type,
        mode=resolved_model_type,
        Q_path=Q_path,
    )

    source_hash, _ = hash_wrapper.get_hash(source_image)

    if attack_mode == "collision":
        target_hash = _resolve_reference_hash(
            hash_wrapper,
            reference_hash=target_hash,
            reference_image=target_image,
        )
    else:
        target_hash = None

    image_low = _ensure_low_uint8(hash_wrapper.engine.downsample(source_image))

    if float(epsilon) <= 0.0:
        final_img_result = source_image.copy()
        final_hash, _ = hash_wrapper.get_hash(final_img_result)
        source_distance = int(hamming_distance(source_hash, final_hash))

        result = {
            "adv_image": final_img_result,
            "queries": 0,
            "final_l2": float(l2_norm(source_image, final_img_result)),
            "success": False,
            "source_distance": source_distance,
        }

        if attack_mode == "evasion":
            result["best_distance"] = source_distance
        else:
            target_distance = int(hamming_distance(target_hash, final_hash))
            result["target_distance"] = target_distance
            result["best_distance"] = target_distance

        if output_path is not None:
            Image.fromarray(final_img_result).save(output_path)

        return result

    proposer = NESProposer(
        epsilon=float(epsilon),
        sigma=float(sigma),
        eta=float(alpha),
        sample_size=int(sample_size),
    )

    current_candidate_low = image_low.copy()
    best_candidate_low = image_low.copy()
    best_objective_value = None
    queries = 0
    max_steps = int(steps)
    budget = QUERY_BUDGET if query_budget is None else int(query_budget)
    step_cost = 2 * proposer.sample_size + 1

    for step_idx in range(max_steps):
        if budget is not None and queries + step_cost > budget:
            break

        candidate_low = proposer.propose({
            "original_attack_res": image_low,
            "current_candidate_res": current_candidate_low,
            "source_hash": source_hash,
            "target_hash": target_hash,
            "hash_wrapper": hash_wrapper,
            "attack_mode": attack_mode,
        })
        queries += 2 * proposer.sample_size
        current_candidate_low = candidate_low

        candidate_hash = _compute_low_hash(hash_wrapper, current_candidate_low)
        queries += 1

        objective_value = _compute_objective_distance_wrapper(
            attack_mode,
            candidate_hash,
            source_hash=source_hash,
            target_hash=target_hash,
        )

        if _is_better(attack_mode, objective_value, best_objective_value):
            best_objective_value = objective_value
            best_candidate_low = current_candidate_low.copy()

        if progress_callback is not None:
            progress_callback(step_idx + 1, max_steps)

    final_img_result = _match_shape(source_image, image_low, best_candidate_low)
    final_hash, _ = hash_wrapper.get_hash(final_img_result)

    source_distance = int(hamming_distance(source_hash, final_hash))
    final_l2 = float(l2_norm(source_image, final_img_result))

    if attack_mode == "evasion":
        best_distance = source_distance
        success = bool(best_distance > 0)
        result = {
            "adv_image": final_img_result,
            "best_distance": best_distance,
            "source_distance": source_distance,
            "queries": int(queries),
            "final_l2": final_l2,
            "success": success,
        }
    else:
        target_distance = int(hamming_distance(target_hash, final_hash))
        success = bool(target_distance == 0)
        result = {
            "adv_image": final_img_result,
            "best_distance": target_distance,
            "source_distance": source_distance,
            "target_distance": target_distance,
            "queries": int(queries),
            "final_l2": final_l2,
            "success": success,
        }

    if output_path is not None:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        Image.fromarray(final_img_result).save(output_path)

    return result


# ============================================================
# hash_utils path (non-PDQ / non-pHash family)
# ============================================================
def _normalize_input_tensor_01(x, device="cpu"):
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


def _resolve_source_tensor(source_image_path: Optional[str], *, source_image_tensor, device):
    if source_image_tensor is not None:
        return _normalize_input_tensor_01(source_image_tensor, device=device)
    if source_image_path is None:
        raise ValueError("Either source_image_tensor or source_image_path must be provided.")
    return _load_rgb_tensor_01(source_image_path, device=device)


def _load_rgb(path: str) -> np.ndarray:
    return hash_utils.load_rgb_array(path, normalize=False, dtype=np.float32)


def _load_rgb_tensor_01(path: str, device):
    src_rgb = _load_rgb(path)
    return torch.tensor(src_rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)


def _resolve_init_tensor(*, init_image_path: Optional[str], init_image_tensor, device):
    if init_image_tensor is not None:
        return _normalize_input_tensor_01(init_image_tensor, device=device)
    if init_image_path is not None:
        return _load_rgb_tensor_01(init_image_path, device=device)
    return None


def _resolve_reference_bits(
    reference_bits,
    *,
    reference_image_path: Optional[str],
    reference_image_tensor,
    hash_type: str,
    device,
):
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

    with torch.no_grad():
        embedding = hash_utils.embed_tensor(ref_tensor.to("cpu"), hash_type)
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
        bits = logits > 0

    return bits.to(device=device, dtype=torch.bool)


def _to_gray64(image_rgb_01):
    import torch.nn.functional as F

    r = image_rgb_01[:, 0:1]
    g = image_rgb_01[:, 1:2]
    b = image_rgb_01[:, 2:3]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    return F.interpolate(gray, size=(64, 64), mode="bilinear", align_corners=False)


def _apply_gray64_delta_to_color(base_color_01, delta_gray_64):
    import torch.nn.functional as F

    h, w = base_color_01.shape[-2:]
    delta_up = F.interpolate(delta_gray_64, size=(h, w), mode="bilinear", align_corners=False)
    delta_rgb = delta_up.repeat(1, 3, 1, 1)
    return torch.clamp(base_color_01 + delta_rgb, 0.0, 1.0)


def _project_gray64_l2(x_gray: torch.Tensor, x0_gray: torch.Tensor, epsilon_l2: float) -> torch.Tensor:
    delta = x_gray - x0_gray
    norm = torch.linalg.vector_norm(delta.reshape(-1), ord=2)

    if norm > epsilon_l2:
        delta = delta * (epsilon_l2 / (norm + 1e-12))

    return torch.clamp(x0_gray + delta, 0.0, 1.0)


def _compute_gray64_l2_01(x0: torch.Tensor, x1: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm((x1 - x0).reshape(-1), ord=2))


def _project_gray_candidate_in_processed_space(
    x_gray_candidate: torch.Tensor,
    x0_gray_64: torch.Tensor,
    x0_color: torch.Tensor,
    epsilon_l2: float,
):
    x_gray_proj = _project_gray64_l2(
        x_gray=x_gray_candidate,
        x0_gray=x0_gray_64,
        epsilon_l2=epsilon_l2,
    )
    x_color_proj = _apply_gray64_delta_to_color(
        x0_color,
        x_gray_proj - x0_gray_64,
    )
    return x_gray_proj, x_color_proj


def _compute_hash_bits_and_logits(x_color_01: torch.Tensor, hash_type: str, projection_tensor=None):
    with torch.no_grad():
        x_color_01 = x_color_01.detach().to("cpu")
        embedding = hash_utils.embed_tensor(x_color_01, hash_type)

        if projection_tensor is None:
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
        bits = logits > 0

    return bits.to(dtype=torch.bool), logits, projection_tensor


def _hamming_distance_bits(bits_a: torch.Tensor, bits_b: torch.Tensor) -> int:
    return int(torch.logical_xor(bits_a.to(dtype=torch.bool), bits_b.to(dtype=torch.bool)).sum().item())


def _make_black_box_evaluator(hash_type: str, reference_bits, *, score_mode: str, attack_mode: str):
    projection_tensor = None
    reference_bits = reference_bits.detach().clone().to(device="cpu", dtype=torch.bool)
    reference_sign = None

    def evaluate(x_color_01):
        nonlocal projection_tensor, reference_sign

        bits, logits, projection_tensor = _compute_hash_bits_and_logits(
            x_color_01,
            hash_type,
            projection_tensor=projection_tensor,
        )
        hard_distance = _hamming_distance_bits(bits, reference_bits)

        if score_mode in ("distance",):
            score = float(hard_distance) if attack_mode == "evasion" else float(-hard_distance)
        else:
            if reference_sign is None:
                reference_sign = torch.where(
                    reference_bits,
                    torch.ones_like(logits),
                    -torch.ones_like(logits),
                )
            signed_margin = float((-reference_sign * logits).mean().item())
            score = signed_margin if attack_mode == "evasion" else -signed_margin

        return score, hard_distance, bits

    return evaluate


def _run_black_box_nes_hashutils(
    source_image_path: Optional[str],
    output_path: Optional[str],
    hash_type: str,
    epsilon: float,
    steps: int,
    alpha: float,
    progress_callback,
    *,
    attack_mode: str,
    reference_bits=None,
    reference_image_path: Optional[str] = None,
    reference_image_tensor=None,
    init_image_path: Optional[str] = None,
    score_mode: str = "distance",
    query_budget: Optional[int] = None,
    nes_samples: int = 20,
    nes_sigma: float = 0.1,
    device: Optional[str] = None,
    random_seed: Optional[int] = None,
    align_to_budget: bool = False,
    source_image_tensor=None,
    init_image_tensor=None,
) -> Dict[str, Any]:
    torch_device = torch.device("cpu")
    rng = np.random.default_rng(int(random_seed) if random_seed is not None else None)

    x0_color = _resolve_source_tensor(
        source_image_path,
        source_image_tensor=source_image_tensor,
        device=torch_device,
    )
    x0_gray_64 = _to_gray64(x0_color)

    x_init_color = _resolve_init_tensor(
        init_image_path=init_image_path,
        init_image_tensor=init_image_tensor,
        device=torch_device,
    )

    if x_init_color is not None:
        x_gray_64 = _to_gray64(x_init_color)
    else:
        x_gray_64 = x0_gray_64.clone().detach()

    epsilon_l2 = float(epsilon)
    alpha_01 = float(alpha)
    sigma_01 = max(float(nes_sigma), 1e-12)

    x_gray_64, x_current_color = _project_gray_candidate_in_processed_space(
        x_gray_candidate=x_gray_64,
        x0_gray_64=x0_gray_64,
        x0_color=x0_color,
        epsilon_l2=epsilon_l2,
    )

    ref_bits = _resolve_reference_bits(
        reference_bits,
        reference_image_path=reference_image_path,
        reference_image_tensor=reference_image_tensor,
        hash_type=hash_type,
        device=torch_device,
    )

    evaluate_fn = _make_black_box_evaluator(
        hash_type,
        ref_bits,
        score_mode=score_mode,
        attack_mode=attack_mode,
    )

    _, current_obj_distance, current_bits = evaluate_fn(x_current_color)
    used_queries = 1

    best_color = x_current_color.clone().detach()
    best_gray = x_gray_64.clone().detach()
    best_objective = int(current_obj_distance)
    best_bits = current_bits.clone().detach()
    budget = QUERY_BUDGET if query_budget is None else int(query_budget)

    for step_idx in range(1, steps + 1):
        max_samples = int(max(1, nes_samples))

        if budget is not None:
            remaining = budget - used_queries
            max_samples = min(max_samples, max(0, (remaining - 1) // 2))
            if max_samples <= 0:
                break

        grad_est = torch.zeros_like(x_gray_64)
        informative_direction = False

        for _ in range(max_samples):
            noise = torch.from_numpy(
                rng.standard_normal(size=tuple(x_gray_64.shape)).astype(np.float32)
            ).to(device=torch_device, dtype=x_gray_64.dtype)

            noise = noise / (torch.linalg.vector_norm(noise.reshape(-1), ord=2) + 1e-12)

            x_pos_gray_cand = x_gray_64 + sigma_01 * noise
            x_neg_gray_cand = x_gray_64 - sigma_01 * noise

            x_pos_gray, x_pos_color = _project_gray_candidate_in_processed_space(
                x_gray_candidate=x_pos_gray_cand,
                x0_gray_64=x0_gray_64,
                x0_color=x0_color,
                epsilon_l2=epsilon_l2,
            )
            x_neg_gray, x_neg_color = _project_gray_candidate_in_processed_space(
                x_gray_candidate=x_neg_gray_cand,
                x0_gray_64=x0_gray_64,
                x0_color=x0_color,
                epsilon_l2=epsilon_l2,
            )

            score_pos, dist_pos, bits_pos = evaluate_fn(x_pos_color)
            score_neg, dist_neg, bits_neg = evaluate_fn(x_neg_color)

            grad_est = grad_est + ((float(score_pos) - float(score_neg)) / (2.0 * sigma_01)) * noise

            if abs(float(score_pos) - float(score_neg)) > 1e-12:
                informative_direction = True

            if _is_better(attack_mode, int(dist_pos), best_objective):
                best_objective = int(dist_pos)
                best_color = x_pos_color.clone().detach()
                best_gray = x_pos_gray.clone().detach()
                best_bits = bits_pos.clone().detach()

            if _is_better(attack_mode, int(dist_neg), best_objective):
                best_objective = int(dist_neg)
                best_color = x_neg_color.clone().detach()
                best_gray = x_neg_gray.clone().detach()
                best_bits = bits_neg.clone().detach()

        used_queries += 2 * max_samples

        if not informative_direction:
            grad_est = torch.from_numpy(
                rng.standard_normal(size=tuple(x_gray_64.shape)).astype(np.float32)
            ).to(device=torch_device, dtype=x_gray_64.dtype)

        x_gray_candidate = x_gray_64 + alpha_01 * torch.sign(grad_est)

        x_gray_64, x_current_color = _project_gray_candidate_in_processed_space(
            x_gray_candidate=x_gray_candidate,
            x0_gray_64=x0_gray_64,
            x0_color=x0_color,
            epsilon_l2=epsilon_l2,
        )

        _, current_obj_distance, current_bits = evaluate_fn(x_current_color)
        used_queries += 1

        if _is_better(attack_mode, int(current_obj_distance), best_objective):
            best_objective = int(current_obj_distance)
            best_color = x_current_color.clone().detach()
            best_gray = x_gray_64.clone().detach()
            best_bits = current_bits.clone().detach()

        if progress_callback is not None:
            progress_callback(step_idx, steps)

        if budget is not None and used_queries >= budget:
            break

    if align_to_budget:
        best_gray = _project_gray64_l2(
            x_gray=best_gray,
            x0_gray=x0_gray_64,
            epsilon_l2=epsilon_l2,
        )
        best_color = _apply_gray64_delta_to_color(
            x0_color,
            best_gray - x0_gray_64,
        )

        if budget is None or used_queries < budget:
            _, aligned_obj_distance, aligned_bits = evaluate_fn(best_color)
            used_queries += 1
            if _is_better(attack_mode, int(aligned_obj_distance), best_objective):
                best_objective = int(aligned_obj_distance)
                best_bits = aligned_bits.clone().detach()

    final_color = best_color
    adv_image_u8 = _tensor_bchw_to_uint8_hwc(final_color)
    final_l2_processed = _compute_gray64_l2_01(x0_gray_64, best_gray)

    final_bits, _, _ = _compute_hash_bits_and_logits(final_color, hash_type)
    source_bits_resolved, _, _ = _compute_hash_bits_and_logits(x0_color, hash_type)

    source_distance = _hamming_distance_bits(source_bits_resolved, final_bits)

    result = {
        "adv_image": adv_image_u8,
        "queries": int(used_queries),
        "final_l2": float(final_l2_processed),
        "final_l2_processed": float(final_l2_processed),
        "source_distance": int(source_distance),
    }

    if attack_mode == "evasion":
        best_distance = int(source_distance)
        result["best_distance"] = best_distance
        result["success"] = bool(best_distance > 0)
    else:
        target_distance = _hamming_distance_bits(ref_bits, final_bits)
        result["target_distance"] = int(target_distance)
        result["best_distance"] = int(target_distance)
        result["success"] = bool(target_distance == 0)

    if output_path is not None:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        Image.fromarray(adv_image_u8).save(output_path)

    return result


# ============================================================
# Public entry point
# ============================================================
def run_nes_attack(
    source_image_path: Optional[str] = None,
    output_path: Optional[str] = None,
    hash_type: str = "pdq",
    epsilon: float = 0.0,
    steps: int = 20,
    alpha: float = 0.2,
    progress_callback=None,
    *,
    attack_mode: str = "evasion",
    model_type: str = "basic",
    Q_path: Optional[str] = None,
    source_image_tensor=None,
    target_image_path: Optional[str] = None,
    target_image_tensor=None,
    target_hash=None,
    query_budget: Optional[int] = None,
    sigma: float = 0.1,
    sample_size: int = 20,
    random_seed: Optional[int] = None,
    reference_bits=None,
    reference_image_path: Optional[str] = None,
    reference_image_tensor=None,
    init_image_path: Optional[str] = None,
    init_image_tensor=None,
    score_mode: str = "distance",
    device: Optional[str] = None,
    align_to_budget: bool = False,
) -> Dict[str, Any]:
    attack_mode = attack_mode.lower()
    if attack_mode not in {"evasion", "collision"}:
        raise ValueError(f"Unsupported attack_mode: {attack_mode}")

    if query_budget is None:
        query_budget = QUERY_BUDGET

    source_image = _resolve_source_image(
        source_image_path,
        source_image_tensor=source_image_tensor,
    )

    hash_type_lower = hash_type.lower()
    use_wrapper = ("phash" in hash_type_lower) or ("pdq" in hash_type_lower)

    if use_wrapper:
        target_image = None
        if attack_mode == "collision":
            target_image = _resolve_target_image(
                target_image_path,
                target_image_tensor=target_image_tensor,
            )

        return _run_nes_wrapper_attack(
            source_image=source_image,
            output_path=output_path,
            hash_type=hash_type_lower,
            epsilon=epsilon,
            steps=steps,
            alpha=alpha,
            progress_callback=progress_callback,
            attack_mode=attack_mode,
            model_type=model_type,
            Q_path=Q_path,
            target_image=target_image,
            target_hash=target_hash,
            sigma=sigma,
            sample_size=sample_size,
            query_budget=query_budget,
        )

    if attack_mode == "collision":
        if reference_bits is None and reference_image_path is None and reference_image_tensor is None:
            if target_image_tensor is not None:
                reference_image_tensor = target_image_tensor
            elif target_image_path is not None:
                reference_image_path = target_image_path
            else:
                raise ValueError("Collision mode requires target_image_tensor, target_image_path, or reference_bits.")
    else:
        if reference_bits is None and reference_image_path is None and reference_image_tensor is None:
            reference_image_tensor = source_image

    return _run_black_box_nes_hashutils(
        source_image_path=source_image_path,
        output_path=output_path,
        hash_type=hash_type_lower,
        epsilon=epsilon,
        steps=steps,
        alpha=alpha,
        progress_callback=progress_callback,
        attack_mode=attack_mode,
        reference_bits=reference_bits,
        reference_image_path=reference_image_path,
        reference_image_tensor=reference_image_tensor,
        init_image_path=init_image_path,
        score_mode=score_mode,
        query_budget=query_budget,
        nes_samples=sample_size,
        nes_sigma=sigma,
        device=device,
        random_seed=random_seed,
        align_to_budget=align_to_budget,
        source_image_tensor=source_image,
        init_image_tensor=init_image_tensor,
    )
