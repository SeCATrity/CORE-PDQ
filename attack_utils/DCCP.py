from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
from typing import Any, Dict, Optional, Tuple
from .norms import l2_norm

import cv2
import cvxpy as cp
import numpy as np
import sys
sys.path.append('../')
from hash_wrapper import UnifiedHashWrapper, hamming_distance


# -------------------------------------------------------------------------
# External dccp-package import helper
# -------------------------------------------------------------------------
# This file is named dccp.py, which clashes with the pip package name `dccp`.
# We therefore import the external package manually from paths excluding the
# directory of this file, so `prob.solve(method="dccp")` can still work.
def _import_external_dccp_package():
    current_dir = os.path.abspath(os.path.dirname(__file__))
    filtered_paths = []
    for p in sys.path:
        abs_p = os.path.abspath(p or os.getcwd())
        if abs_p != current_dir:
            filtered_paths.append(p)

    spec = importlib.machinery.PathFinder.find_spec("dccp", filtered_paths)
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("_external_dccp", module)
    spec.loader.exec_module(module)
    return module


_EXTERNAL_DCCP = _import_external_dccp_package()


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------
def _ensure_attack_resolution(image_low: np.ndarray, W: np.ndarray) -> np.ndarray:
    target_n = int(np.sqrt(W.shape[1]))
    if image_low.shape[0] != target_n or image_low.shape[1] != target_n:
        return cv2.resize(image_low, (target_n, target_n), interpolation=cv2.INTER_AREA)
    return image_low


def _infer_threshold(coeffs: np.ndarray) -> float:
    # Keep the same convention as the existing code.
    return float(np.median(coeffs[1:])) if len(coeffs) > 1024 else float(np.median(coeffs))


def _bits_from_coeffs(coeffs: np.ndarray) -> np.ndarray:
    thr = _infer_threshold(coeffs)
    return coeffs > thr


def _hash_to_bool_array(hash_value) -> np.ndarray:
    arr = np.asarray(hash_value)
    if arr.dtype == np.bool_:
        return arr.astype(bool).reshape(-1)
    if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating):
        return (arr > 0).astype(bool).reshape(-1)
    return arr.astype(bool).reshape(-1)


# -------------------------------------------------------------------------
# White-box DCCP proposer
# -------------------------------------------------------------------------
class DCCPProposer:
    def __init__(self, l2_threshold: float, hash_wrapper: UnifiedHashWrapper):
        self.l2_threshold = float(l2_threshold)
        self.W = hash_wrapper.engine.W
        if hasattr(self.W, "toarray"):
            self.W = self.W.toarray()

    def _build_evasion_objective(self, x_orig: np.ndarray, delta_vec) -> cp.Expression:
        orig_coeffs = self.W @ x_orig.flatten()
        avg_val = _infer_threshold(orig_coeffs)
        flip_weights = np.where(orig_coeffs > avg_val, -1.0, 1.0)
        return cp.Maximize(flip_weights @ (self.W @ delta_vec))

    def _build_collision_objective(
        self,
        x_orig: np.ndarray,
        delta_vec,
        target_bits: np.ndarray,
    ) -> cp.Expression:
        orig_coeffs = self.W @ x_orig.flatten()
        source_thr = _infer_threshold(orig_coeffs)

        source_bits = orig_coeffs > source_thr
        target_bits = target_bits.astype(bool)
        desired_sign = np.where(target_bits, 1.0, -1.0)

        disagree_mask = source_bits != target_bits
        if not np.any(disagree_mask):
            return cp.Maximize(0)

        margins = np.abs(orig_coeffs - source_thr)
        eps = 1e-6

        weights = np.zeros_like(orig_coeffs, dtype=np.float64)
        weights[disagree_mask] = 1.0 / (margins[disagree_mask] + eps)
        weights[disagree_mask] /= weights[disagree_mask].sum()

        coeff_shift = self.W @ delta_vec
        relative_coeffs = coeff_shift + (orig_coeffs - source_thr)

        signed_score = cp.multiply(desired_sign, relative_coeffs)

        # Safer than weights @ signed_score when mixing NumPy and CVXPY
        objective_expr = cp.sum(cp.multiply(weights, signed_score))
        return cp.Maximize(objective_expr)

    def propose(self, state: Dict[str, Any]) -> np.ndarray:
        x_orig_raw = state["original_attack_res"]
        attack_goal = state.get("attack_goal", "evasion").lower()
        target_hash = state.get("target_hash")

        x_orig_u8 = _ensure_attack_resolution(x_orig_raw, self.W)
        x_orig = x_orig_u8.astype(np.float64) / 255.0
        n = x_orig.shape[0]

        delta = cp.Variable((n, n))
        delta_vec = cp.reshape(delta, (n * n,))

        if attack_goal == "collision":
            if target_hash is None:
                raise ValueError("target_hash is required for DCCP collision.")
            target_bits = _hash_to_bool_array(target_hash)
            objective = self._build_collision_objective(x_orig, delta_vec, target_bits)
        else:
            objective = self._build_evasion_objective(x_orig, delta_vec)

        constraints = [
            cp.norm(delta, "fro") <= self.l2_threshold,
            x_orig + delta >= 0,
            x_orig + delta <= 1,
        ]

        prob = cp.Problem(objective, constraints)

        try:
            if _EXTERNAL_DCCP is None:
                raise ImportError(
                    "The external `dccp` package could not be imported. "
                    "Because this file is named dccp.py, importing the pip package "
                    "requires the manual loader above."
                )

            delta.value = np.zeros((n, n), dtype=np.float64)
            prob.solve(method="dccp", tau=0.01, max_iter=100)

            if delta.value is None:
                return x_orig_u8

            attacked_u8 = np.clip((x_orig + delta.value) * 255.0, 0, 255).round().astype(np.uint8)
            return attacked_u8
        except Exception as e:
            print(f"[DCCP] Critical Error during solve: {e}")
            return x_orig_u8


# -------------------------------------------------------------------------
# Resolution matching helper
# -------------------------------------------------------------------------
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


# -------------------------------------------------------------------------
# DCCP attack API
# -------------------------------------------------------------------------
def run_dccp_attack(
    source_image_path: Optional[str],
    output_path: Optional[str],
    hash_type: str,
    epsilon: float,
    steps: int,
    alpha: float,
    progress_callback,
    *,
    source_image_tensor=None,
    reference_bits=None,
    reference_image_path: Optional[str] = None,
    reference_image_tensor=None,
    target_image_tensor=None,
    attack_mode: str = "evasion",
    restarts: int = 10,
    model_type: str = "basic",
    Q_path: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    del source_image_path, output_path, steps, alpha, progress_callback, reference_bits, reference_image_path, kwargs

    if source_image_tensor is None:
        raise ValueError("run_dccp_attack currently requires source_image_tensor.")

    attack_mode = attack_mode.lower()
    if attack_mode not in {"evasion", "collision"}:
        raise ValueError(f"Unsupported attack_mode={attack_mode}")

    image = np.asarray(source_image_tensor)
    hash_type = str(hash_type).lower()

    if hash_type.startswith("core"):
        model_type = "core"
        hash_method = hash_type[4:]
    elif hash_type.startswith("rd"):
        # Backward compatibility with older naming.
        model_type = "core"
        hash_method = hash_type[2:]
    else:
        model_type = "basic"
        hash_method = hash_type

    hash_wrapper = UnifiedHashWrapper(method=hash_method, mode=model_type, Q_path=Q_path)

    original_hash, _ = hash_wrapper.get_hash(image)
    image_low = hash_wrapper.engine.downsample(image)

    if epsilon <= 0:
        final_img_result = image.copy()
        final_hash, _ = hash_wrapper.get_hash(final_img_result)
        if attack_mode == "collision":
            if target_image_tensor is None and reference_image_tensor is None:
                raise ValueError("Collision attack requires target_image_tensor or reference_image_tensor.")
            target_image = np.asarray(target_image_tensor if target_image_tensor is not None else reference_image_tensor)
            target_hash, _ = hash_wrapper.get_hash(target_image)
            target_distance = hamming_distance(target_hash, final_hash)
            return {
                "adv_image": final_img_result,
                "best_distance": int(target_distance),
                "target_distance": int(target_distance),
                "source_distance": int(hamming_distance(original_hash, final_hash)),
                "queries": 0,
                "final_l2": float(l2_norm(image, final_img_result)),
                "final_l2_processed": 0.0,
                "success": bool(target_distance == 0),
            }

        source_distance = hamming_distance(original_hash, final_hash)
        return {
            "adv_image": final_img_result,
            "best_distance": int(source_distance),
            "source_distance": int(source_distance),
            "queries": 0,
            "final_l2": float(l2_norm(image, final_img_result)),
            "final_l2_processed": 0.0,
            "success": bool(source_distance > 0),
        }

    if attack_mode == "collision":
        if target_image_tensor is None and reference_image_tensor is None:
            raise ValueError("Collision attack requires target_image_tensor or reference_image_tensor.")
        target_image = np.asarray(target_image_tensor if target_image_tensor is not None else reference_image_tensor)
        target_hash, _ = hash_wrapper.get_hash(target_image)
        original_target_distance = hamming_distance(target_hash, original_hash)
    else:
        target_hash = None

    proposer = DCCPProposer(l2_threshold=epsilon, hash_wrapper=hash_wrapper)

    if attack_mode == "evasion":
        best_metric = -1
    else:
        # Use the unmodified source image as the collision baseline so we never
        # accept a restart candidate that is already worse than the original.
        best_metric = int(original_target_distance)

    best_candidate_low = image_low.copy()

    for _ in range(int(max(1, restarts))):
        candidate_low = proposer.propose(
            {
                "original_attack_res": image_low,
                "original_hash": original_hash,
                "target_hash": target_hash,
                "attack_goal": attack_mode,
            }
        )

        low_res_hash, _ = hash_wrapper.get_hash_low(candidate_low)

        if attack_mode == "evasion":
            metric = hamming_distance(original_hash, low_res_hash)
            if metric > best_metric:
                best_metric = metric
                best_candidate_low = candidate_low
        else:
            metric = hamming_distance(target_hash, low_res_hash)
            if metric < best_metric:
                best_metric = metric
                best_candidate_low = candidate_low

    final_img_result = _match_shape(image, image_low, best_candidate_low)
    final_hash, _ = hash_wrapper.get_hash(final_img_result)
    final_l2_full = float(l2_norm(image, final_img_result))
    final_l2_processed = float(l2_norm(image_low, best_candidate_low))

    if attack_mode == "evasion":
        source_distance = hamming_distance(original_hash, final_hash)
        return {
            "adv_image": final_img_result,
            "best_distance": int(source_distance),
            "source_distance": int(source_distance),
            "queries": int(max(1, restarts)),
            "final_l2": final_l2_full,
            "final_l2_processed": final_l2_processed,
            "success": bool(source_distance > 0),
        }

    target_distance = hamming_distance(target_hash, final_hash)
    if target_distance > original_target_distance:
        # The low-resolution candidate can look better during optimization but
        # degrade after shape matching back to the full-resolution image. Fall
        # back to the original source image rather than returning a regression.
        final_img_result = image.copy()
        final_hash = original_hash
        target_distance = int(original_target_distance)
        source_distance = 0
        final_l2_full = 0.0
        final_l2_processed = 0.0
    else:
        source_distance = hamming_distance(original_hash, final_hash)
    return {
        "adv_image": final_img_result,
        "best_distance": int(target_distance),
        "target_distance": int(target_distance),
        "source_distance": int(source_distance),
        "queries": int(max(1, restarts)),
        "final_l2": final_l2_full,
        "final_l2_processed": final_l2_processed,
        "success": bool(target_distance == 0),
    }
