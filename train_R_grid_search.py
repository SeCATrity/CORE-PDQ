import argparse
import math
import os
import json
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from typing import Optional, Tuple

import torch
from torch import Tensor

import numpy as np
from PIL import Image


# -----------------------------
# Utilities
# -----------------------------

def sym(A: Tensor) -> Tensor:
    """Symmetric part of a square matrix."""
    return 0.5 * (A + A.T)


def qr_retraction(M: Tensor) -> Tensor:
    """
    Retract an unconstrained matrix back to the orthogonal group using QR.
    """
    Q, R = torch.linalg.qr(M)
    diag = torch.sign(torch.diag(R))
    diag[diag == 0] = 1.0
    Q = Q @ torch.diag(diag)
    return Q


def build_block_frozen_matrix(R_sub: Tensor) -> Tensor:
    """
    Build a full orthonormal matrix with first row/column frozen as e1.
    """
    m_sub = R_sub.shape[0]
    m = m_sub + 1
    R = torch.eye(m, device=R_sub.device, dtype=R_sub.dtype)
    R[1:, 1:] = R_sub
    return R


def extract_free_block(R: Tensor) -> Tensor:
    """
    Extract the trainable bottom-right block from a full matrix.
    """
    return R[1:, 1:].clone()


def sample_random_orthonormal_matrix(
    m: int,
    *,
    device: str,
    dtype: torch.dtype,
    seed: int,
    freeze_first_coord: bool = False,
) -> Tensor:
    """
    Sample one random orthonormal matrix using a dedicated generator so the
    same start matrix can be reused across runs.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    if not freeze_first_coord:
        M = torch.randn((m, m), generator=generator, dtype=dtype)
        return qr_retraction(M.to(device=device, dtype=dtype))

    if m < 2:
        raise ValueError("freeze_first_coord=True requires m >= 2")

    M_sub = torch.randn((m - 1, m - 1), generator=generator, dtype=dtype)
    R_sub = qr_retraction(M_sub.to(device=device, dtype=dtype))
    return build_block_frozen_matrix(R_sub)


def initialize_orthonormal_matrix(
    m: int,
    cfg: "TrainConfig",
    init_R: Optional[Tensor] = None,
) -> Tensor:
    """
    Build the training start matrix, optionally from a fixed pre-sampled matrix.
    """
    if init_R is not None:
        R = init_R.detach().clone().to(device=cfg.device, dtype=cfg.dtype)
        if R.shape != (m, m):
            raise ValueError(
                f"Expected init_R to have shape {(m, m)}, got {tuple(R.shape)}"
            )
        return R

    if cfg.init == "identity":
        if not cfg.freeze_first_coord:
            return torch.eye(m, device=cfg.device, dtype=cfg.dtype)
        if m < 2:
            raise ValueError("freeze_first_coord=True requires m >= 2")
        R_sub = torch.eye(m - 1, device=cfg.device, dtype=cfg.dtype)
        return build_block_frozen_matrix(R_sub)

    if cfg.init == "random":
        return sample_random_orthonormal_matrix(
            m,
            device=cfg.device,
            dtype=cfg.dtype,
            seed=cfg.seed,
            freeze_first_coord=cfg.freeze_first_coord,
        )

    raise ValueError(f"Unknown init='{cfg.init}'")


# -----------------------------
# Differentiable order surrogate
# -----------------------------

def soft_rank(x: Tensor, tau: float) -> Tensor:
    """
    Differentiable approximation of ascending rank for each entry in x.
    """
    diff = x.unsqueeze(-1) - x.unsqueeze(-2)
    P = torch.sigmoid(diff / tau)
    return 1.0 + P.sum(dim=-1) - 0.5


def soft_order_statistic(x: Tensor, k: int, tau_rank: float, tau_select: float) -> Tensor:
    """
    Differentiable approximation of the k-th smallest element of x.
    """
    r = soft_rank(x, tau=tau_rank)
    logits = -((r - float(k)) ** 2) / tau_select
    w = torch.softmax(logits, dim=-1)
    return (w * x).sum(dim=-1)


def soft_median(x: Tensor, tau_rank: float, tau_select: float) -> Tensor:
    """
    Differentiable approximation of the median.

    For odd m: middle order statistic.
    For even m: average of the two middle order statistics.
    """
    m = x.shape[-1]
    if m % 2 == 1:
        k = m // 2 + 1
        return soft_order_statistic(x, k, tau_rank=tau_rank, tau_select=tau_select)
    else:
        k1 = m // 2
        k2 = k1 + 1
        z1 = soft_order_statistic(x, k1, tau_rank=tau_rank, tau_select=tau_select)
        z2 = soft_order_statistic(x, k2, tau_rank=tau_rank, tau_select=tau_select)
        return 0.5 * (z1 + z2)


def soft_abs(x: Tensor, eps: float = 1e-8) -> Tensor:
    """Smooth approximation of absolute value."""
    return torch.sqrt(x * x + eps)


def soft_k_smallest_margin_mean(
    x: Tensor,
    k: int,
    tau_rank: float,
    tau_select: float,
    eps_abs: float = 1e-8,
) -> Tensor:
    """
    Differentiable approximation of:
        mean of the k smallest margins |x_i - median(x)|
    """
    m = x.shape[-1]
    if not (1 <= k <= m):
        raise ValueError(f"Expected 1 <= k <= {m}, got k={k}")

    med = soft_median(x, tau_rank=tau_rank, tau_select=tau_select)
    margins = soft_abs(x - med.unsqueeze(-1), eps=eps_abs)

    vals = [
        soft_order_statistic(margins, i, tau_rank=tau_rank, tau_select=tau_select)
        for i in range(1, k + 1)
    ]
    return torch.stack(vals, dim=0).mean(dim=0)


# -----------------------------
# Model / training config
# -----------------------------

@dataclass
class TrainConfig:
    steps: int = 2000
    batch_size: int = 128
    lr: float = 1e-1
    tau_rank: float = 0.1
    tau_select: float = 0.5
    objective_k: int = 1
    device: str = "cpu"
    dtype: torch.dtype = torch.float64
    init: str = "identity"   # "identity" or "random"
    seed: int = 0
    verbose_every: int = 100
    save_best_path: str = "best_R.npy"
    freeze_first_coord: bool = False


# -----------------------------
# Core objective
# -----------------------------

def batch_objective(
    R: Tensor,
    batch_z: Tensor,
    objective_k: int,
    tau_rank: float,
    tau_select: float,
) -> Tensor:
    """
    Average smoothed mean of the k smallest margins over a batch.
    """
    z_tilde = batch_z @ R.T
    scores = soft_k_smallest_margin_mean(
        z_tilde,
        k=objective_k,
        tau_rank=tau_rank,
        tau_select=tau_select,
    )
    return scores.mean()


# -----------------------------
# Evaluation helpers
# -----------------------------

@torch.no_grad()
def exact_median(z: Tensor) -> Tensor:
    """
    Exact median for each row.

    For odd m: middle value.
    For even m: average of the two middle values.
    """
    m = z.shape[-1]
    zs, _ = torch.sort(z, dim=-1)

    if m % 2 == 1:
        return zs[..., m // 2]
    else:
        k = m // 2
        return 0.5 * (zs[..., k - 1] + zs[..., k])


@torch.no_grad()
def exact_k_smallest_margin_mean(z: Tensor, k: int) -> Tensor:
    """
    Exact mean of the k smallest margins |z_i - median(z)| for each row.
    """
    m = z.shape[-1]
    if not (1 <= k <= m):
        raise ValueError(f"Expected 1 <= k <= {m}, got k={k}")

    med = exact_median(z)
    margins = torch.abs(z - med.unsqueeze(-1))
    margins_sorted, _ = torch.sort(margins, dim=-1)
    return margins_sorted[..., :k].sum(dim=-1)


@torch.no_grad()
def evaluate_matrix(R: Tensor, z: Tensor, k: int) -> dict:
    """
    Compare average exact mean of the k smallest margins before vs after transformation.
    """
    z = z.to(R.device, R.dtype)
    before = exact_k_smallest_margin_mean(z, k).mean().item()
    after = exact_k_smallest_margin_mean(z @ R.T, k).mean().item()
    return {
        f"avg_mean_top{k}_smallest_margins_before": before,
        f"avg_mean_top{k}_smallest_margins_after": after,
        "improvement": after - before,
    }


@torch.no_grad()
def orthogonality_error(R: Tensor) -> float:
    """Frobenius norm of R^T R - I."""
    m = R.shape[0]
    err = torch.linalg.norm(R.T @ R - torch.eye(m, device=R.device, dtype=R.dtype))
    return float(err.item())


@torch.no_grad()
def score_matrix_on_dataset(R: Tensor, z: Tensor, k: int) -> float:
    """
    Exact evaluation score used for selection.
    """
    z = z.to(R.device, R.dtype)
    return exact_k_smallest_margin_mean(z @ R.T, k).mean().item()


# -----------------------------
# Data loading
# -----------------------------

def load_config(config_path: str):
    with open(config_path, "r") as f:
        return json.load(f)


def available_hash_types(config: dict):
    reserved_keys = {"data", "train", "train_params_by_img_size"}
    return sorted(
        key for key, value in config.items()
        if key not in reserved_keys and isinstance(value, dict)
    )


def resolve_hash_type(config: dict, hash_type: str) -> str:
    requested = str(hash_type).strip().lower()
    matches = {
        key.lower(): key
        for key in available_hash_types(config)
    }
    if requested not in matches:
        supported = ", ".join(available_hash_types(config)) or "(none found in config)"
        raise ValueError(
            f"Unsupported hash_type '{hash_type}'. Available hash types in config: {supported}"
        )
    return matches[requested]


def build_hasher(hash_type: str, img_size, hash_cfg: dict, device: Optional[str] = None):
    from hash_wrapper import PDQ, pHash

    if hash_type == "phash":
        return pHash(
            img_size,
            redistribute=False,
            key=hash_cfg["key"],
            drop_DC=hash_cfg["drop_DC"],
            device=device,
        )
    else:
        return PDQ(
            img_size,
            redistribute=False,
            key=hash_cfg["key"],
            drop_DC=hash_cfg["drop_DC"],
            device=device,
        )


def compute_coeff_matrix(img_dir: str, max_images: int, img_size, hasher) -> Tensor:
    img_paths = [
        os.path.join(img_dir, f)
        for f in os.listdir(img_dir)
        if not f.startswith(".")
    ][:max_images]

    coeff_list = []
    print(f"Loading coefficients from: {img_dir}")
    for img_path in img_paths:
        with Image.open(img_path).resize(img_size) as img:
            if img.mode != "RGB":
                continue
            # img = Image.open(img_path).convert('RGB')
            arr_img = np.array(img)
            processed_img = hasher.downsample(arr_img, use_matrix=False)
            _, coeffs = hasher.compute_digest(processed_img, use_matrix=False)
            coeff_list.append(coeffs)

    Z = np.stack(coeff_list, axis=0)
    if isinstance(Z, np.ndarray):
        Z = torch.from_numpy(Z).float()
    else:
        Z = Z.float()

    assert Z.ndim == 2, f"Expected shape (N, m), got {tuple(Z.shape)}"
    print(Z.shape)
    return Z


def resolve_data_splits(data_cfg: dict):
    train_dir = data_cfg["train_data_dir"]
    train_max_images = data_cfg["train_max_images"]

    val_dir = data_cfg.get("val_data_dir", data_cfg.get("test_data_dir"))
    val_max_images = data_cfg.get("val_max_images", data_cfg.get("test_max_images"))
    test_dir = data_cfg.get("test_data_dir", val_dir)
    test_max_images = data_cfg.get("test_max_images", val_max_images)

    if val_dir is None or val_max_images is None:
        raise KeyError(
            "Config data section must provide val_data_dir/val_max_images, "
            "or at least test_data_dir/test_max_images for backward compatibility."
        )
    if test_dir is None or test_max_images is None:
        raise KeyError(
            "Config data section must provide test_data_dir/test_max_images, "
            "or compatible fallback fields."
        )

    return {
        "train_dir": train_dir,
        "train_max_images": train_max_images,
        "val_dir": val_dir,
        "val_max_images": val_max_images,
        "test_dir": test_dir,
        "test_max_images": test_max_images,
    }


# -----------------------------
# Training
# -----------------------------

def learn_universal_orthonormal_matrix(
    train_z: Tensor,
    val_z: Tensor,
    cfg: TrainConfig,
    init_R: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, list, dict]:
    """
    Learn a universal orthonormal redistribution matrix.

    Returns:
        final_R: final iterate
        best_R: best matrix according to VALIDATION exact objective
        history: surrogate objective history
        best_info: dict with best step / best validation score / orthogonality error
    """
    torch.manual_seed(cfg.seed)

    train_z = train_z.to(device=cfg.device, dtype=cfg.dtype)
    val_z = val_z.to(device=cfg.device, dtype=cfg.dtype)
    N, m = train_z.shape

    R = initialize_orthonormal_matrix(m, cfg, init_R=init_R)

    history = []

    original_train_score = score_matrix_on_dataset(R, train_z, cfg.objective_k)
    original_val_score = score_matrix_on_dataset(R, val_z, cfg.objective_k)
    print(f"original train exact score = {original_train_score:.6f}")
    print(f"original val exact score   = {original_val_score:.6f}")

    best_R = R.detach().clone()
    best_val_score = original_val_score
    best_train_score_at_best_val = original_train_score
    best_step = -1

    np.save(cfg.save_best_path, best_R.detach().cpu().numpy())

    for step in range(cfg.steps):
        idx = torch.randint(0, N, (cfg.batch_size,), device=cfg.device)
        batch = train_z[idx]

        if not cfg.freeze_first_coord:
            R_var = R.detach().clone().requires_grad_(True)

            obj = batch_objective(
                R_var,
                batch,
                objective_k=cfg.objective_k,
                tau_rank=cfg.tau_rank,
                tau_select=cfg.tau_select,
            )

            obj.backward()
            G = R_var.grad

            with torch.no_grad():
                H = G - R @ sym(R.T @ G)
                R_new = R + cfg.lr * H
                R = qr_retraction(R_new)

        else:
            R_sub = extract_free_block(R).detach().clone().requires_grad_(True)
            R_full = build_block_frozen_matrix(R_sub)

            obj = batch_objective(
                R_full,
                batch,
                objective_k=cfg.objective_k,
                tau_rank=cfg.tau_rank,
                tau_select=cfg.tau_select,
            )

            obj.backward()
            G_sub = R_sub.grad

            with torch.no_grad():
                H_sub = G_sub - R_sub @ sym(R_sub.T @ G_sub)
                R_sub_new = R_sub + cfg.lr * H_sub
                R_sub = qr_retraction(R_sub_new)
                R = build_block_frozen_matrix(R_sub)

        history.append(float(obj.item()))

        if cfg.verbose_every > 0 and (step % cfg.verbose_every == 0 or step == cfg.steps - 1):
            with torch.no_grad():
                train_score = score_matrix_on_dataset(R, train_z, cfg.objective_k)
                val_score = score_matrix_on_dataset(R, val_z, cfg.objective_k)

                if val_score > best_val_score:
                    best_val_score = val_score
                    best_train_score_at_best_val = train_score
                    best_step = step
                    best_R = R.detach().clone()
                    np.save(cfg.save_best_path, best_R.detach().cpu().numpy())

    best_info = {
        "best_step": best_step,
        "best_val_score": best_val_score,
        "best_train_score_at_best_val": best_train_score_at_best_val,
        "best_orthogonality_error": orthogonality_error(best_R),
        "save_path": cfg.save_best_path,
    }

    print(
        f"best_val_score={best_val_score:.6f}, "
        f"best_train_score_at_best_val={best_train_score_at_best_val:.6f}, "
        f"best_orthogonality_error={orthogonality_error(best_R):.6f}"
    )

    return R, best_R, history, best_info


# -----------------------------
# Grid search using validation selection
# -----------------------------

def run_grid_search(
    train_z: Tensor,
    val_z: Tensor,
    base_cfg: TrainConfig,
    lr_grid,
    tau_rank_grid,
    tau_select_grid,
    batch_size_grid,
    save_dir: str = "grid_search_results",
    fixed_init_R: Optional[Tensor] = None,
):
    """
    Grid search hyperparameters. Each run is trained on train_z, and both the
    within-run best_R and the across-run best hyperparameters are selected by
    VALIDATION score.
    """
    os.makedirs(save_dir, exist_ok=True)

    global_best_val_score = -float("inf")
    global_best_cfg = None
    global_best_final_R = None
    global_best_R = None
    global_best_info = None
    all_results = []

    fixed_init_path = None
    if fixed_init_R is not None:
        fixed_init_path = os.path.join(save_dir, "fixed_init_R.npy")
        np.save(fixed_init_path, fixed_init_R.detach().cpu().numpy())
        print(f"Shared initialization matrix saved to: {fixed_init_path}")

    run_id = 0

    for lr, tau_rank, tau_select, batch_size in product(
        lr_grid, tau_rank_grid, tau_select_grid, batch_size_grid
    ):
        run_id += 1

        cfg = deepcopy(base_cfg)
        cfg.lr = lr
        cfg.tau_rank = tau_rank
        cfg.tau_select = tau_select
        cfg.batch_size = batch_size
        cfg.save_best_path = os.path.join(save_dir, f"best_R_run_{run_id}.npy")

        print("\n" + "=" * 80)
        print(f"[Grid Search] Run {run_id}")
        print(f"lr={lr}, tau_rank={tau_rank}, tau_select={tau_select}, batch_size={batch_size}")
        print("=" * 80)

        final_R, best_R, hist, best_info = learn_universal_orthonormal_matrix(
            train_z=train_z,
            val_z=val_z,
            cfg=cfg,
            init_R=fixed_init_R,
        )

        final_train_score = score_matrix_on_dataset(final_R, train_z, cfg.objective_k)
        final_val_score = score_matrix_on_dataset(final_R, val_z, cfg.objective_k)
        best_train_score = score_matrix_on_dataset(best_R, train_z, cfg.objective_k)
        best_val_score = score_matrix_on_dataset(best_R, val_z, cfg.objective_k)

        result = {
            "run_id": run_id,
            "lr": lr,
            "tau_rank": tau_rank,
            "tau_select": tau_select,
            "batch_size": batch_size,
            "final_train_score": final_train_score,
            "final_val_score": final_val_score,
            "best_train_score": best_train_score,
            "best_val_score": best_val_score,
            "selected_orthogonality_error": orthogonality_error(best_R),
            "best_step": best_info["best_step"],
            "best_R_path": best_info["save_path"],
        }
        all_results.append(result)

        print(
            f"selected best_R | "
            f"train_score={best_train_score:.6f}, "
            f"val_score={best_val_score:.6f}, "
            f"orth_err={orthogonality_error(best_R):.6e}"
        )

        if best_val_score > global_best_val_score:
            global_best_val_score = best_val_score
            global_best_cfg = deepcopy(cfg)
            global_best_final_R = final_R.detach().clone()
            global_best_R = best_R.detach().clone()

            global_best_path = os.path.join(save_dir, "global_best_R.npy")
            np.save(global_best_path, global_best_R.detach().cpu().numpy())

            global_best_info = {
                "best_step": best_info["best_step"],
                "best_train_score": best_train_score,
                "best_val_score": best_val_score,
                "best_orthogonality_error": orthogonality_error(best_R),
                "global_best_R_path": global_best_path,
                "per_run_best_R_path": best_info["save_path"],
            }

    summary = {
        "best_lr": global_best_cfg.lr,
        "best_tau_rank": global_best_cfg.tau_rank,
        "best_tau_select": global_best_cfg.tau_select,
        "best_batch_size": global_best_cfg.batch_size,
        "best_train_score": global_best_info["best_train_score"],
        "best_val_score": global_best_info["best_val_score"],
        "best_orthogonality_error": global_best_info["best_orthogonality_error"],
        "best_step": global_best_info["best_step"],
        "best_R_path": global_best_info["global_best_R_path"],
        "fixed_init_R_path": fixed_init_path,
        "all_results": all_results,
    }

    with open(os.path.join(save_dir, "grid_search_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return global_best_cfg, global_best_final_R, global_best_R, global_best_info, all_results


# -----------------------------
# Main
# -----------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a redistribution matrix with grid search for a selected hash type.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to the JSON config file.",
    )
    parser.add_argument(
        "--hash_type",
        default="pdq",
        help="Hash type to train, e.g. 'pdq' or 'phash'.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = os.path.abspath(args.config)

    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    config = load_config(config_path)
    hash_type = resolve_hash_type(config, args.hash_type)

    img_size = (512, 512)
    hash_cfg = config[hash_type]
    data_cfg = config["data"]
    runtime_cfg = config["train"]
    train_params = config["train_params_by_img_size"][f"{str(img_size[0])}x{str(img_size[0])}"]
    data_splits = resolve_data_splits(data_cfg)

    print(f"Using config: {config_path}")
    print(f"Using hash_type: {hash_type}")

    hasher = build_hasher(
        hash_type,
        img_size,
        hash_cfg,
        device=runtime_cfg["device"],
    )

    train_dir = data_splits["train_dir"]
    train_max_images = data_splits["train_max_images"]
    val_dir = data_splits["val_dir"]
    val_max_images = data_splits["val_max_images"]
    test_dir = data_splits["test_dir"]
    test_max_images = data_splits["test_max_images"]

    print("%%%%%%%%%%%%%%% Prepare training data %%%%%%%%%%%%%%%%%")
    Z_train = compute_coeff_matrix(train_dir, train_max_images, img_size, hasher)

    print("%%%%%%%%%%%%%%% Prepare validation data %%%%%%%%%%%%%%%%%")
    Z_val = compute_coeff_matrix(val_dir, val_max_images, img_size, hasher)

    print("%%%%%%%%%%%%%%% Prepare test data %%%%%%%%%%%%%%%%%")
    Z_test = compute_coeff_matrix(test_dir, test_max_images, img_size, hasher)

    assert Z_train.ndim == 2, f"Expected train shape (N, m), got {tuple(Z_train.shape)}"
    assert Z_val.ndim == 2, f"Expected val shape (N, m), got {tuple(Z_val.shape)}"
    assert Z_test.ndim == 2, f"Expected test shape (N, m), got {tuple(Z_test.shape)}"
    assert Z_train.shape[1] == Z_val.shape[1], (
        f"Train/val feature dimensions differ: {Z_train.shape[1]} vs {Z_val.shape[1]}"
    )
    assert Z_train.shape[1] == Z_test.shape[1], (
        f"Train/test feature dimensions differ: {Z_train.shape[1]} vs {Z_test.shape[1]}"
    )

    print("%%%%%%%%%%%%%%% Grid Search Training... %%%%%%%%%%%%%%%%%")

    requested_init = runtime_cfg.get("init", "random")

    base_cfg = TrainConfig(
        steps=train_params["steps"],
        batch_size=runtime_cfg.get("batch_size", Z_train.shape[0]),
        lr=1e-3,                 # overwritten by grid
        tau_rank=0.1,            # overwritten by grid
        tau_select=0.5,          # overwritten by grid
        objective_k=hash_cfg["topk_smallest_k"],
        device=runtime_cfg["device"],
        init=requested_init,
        seed=runtime_cfg.get("seed", 0),
        verbose_every=runtime_cfg["verbose_every"],
        save_best_path=runtime_cfg["save_best_path"],
        freeze_first_coord=hash_cfg["drop_DC"],
    )

    fixed_init_R = None
    if requested_init == "random":
        fixed_init_R = sample_random_orthonormal_matrix(
            Z_train.shape[1],
            device=base_cfg.device,
            dtype=base_cfg.dtype,
            seed=base_cfg.seed,
            freeze_first_coord=base_cfg.freeze_first_coord,
        )
        print("Using one fixed random orthonormal matrix as the shared initialization.")
    elif requested_init == "identity":
        print("Using identity initialization from config.")

    lr_grid = [5e-4, 1e-3, 5e-3, 1e-2, 5e-2]
    tau_rank_grid = [0.05, 0.1, 0.5, 1.0]
    tau_select_grid = [0.1, 0.5, 1.0, 2.0]
    batch_size_grid = [1, 4]

    best_cfg, final_R, best_R, best_info, all_results = run_grid_search(
        train_z=Z_train,
        val_z=Z_val,
        base_cfg=base_cfg,
        lr_grid=lr_grid,
        tau_rank_grid=tau_rank_grid,
        tau_select_grid=tau_select_grid,
        batch_size_grid=batch_size_grid,
        save_dir="grid_search_results_v1",
        fixed_init_R=fixed_init_R,
    )

    print("\nBest hyperparameters selected by validation score:")
    print(f"lr = {best_cfg.lr}")
    print(f"tau_rank = {best_cfg.tau_rank}")
    print(f"tau_select = {best_cfg.tau_select}")
    print(f"batch_size = {best_cfg.batch_size}")
    return best_cfg, final_R, best_R, best_info, Z_train, Z_val, Z_test


if __name__ == "__main__":
    best_cfg, final_R, best_R, best_info, Z_train, Z_val, Z_test = main()

    print("\nEvaluation of final R from best run on TRAIN:")
    final_train_stats = evaluate_matrix(final_R, Z_train, k=best_cfg.objective_k)
    for key, value in final_train_stats.items():
        print(f"{key}: {value:.6f}")
    print(f"final ||R^T R - I||_F = {orthogonality_error(final_R):.6e}")

    print("\nEvaluation of selected best R on TRAIN:")
    best_train_stats = evaluate_matrix(best_R, Z_train, k=best_cfg.objective_k)
    for key, value in best_train_stats.items():
        print(f"{key}: {value:.6f}")
    print(f"selected ||R^T R - I||_F = {orthogonality_error(best_R):.6e}")

    print("\nEvaluation of selected best R on VALIDATION:")
    best_val_stats = evaluate_matrix(best_R, Z_val, k=best_cfg.objective_k)
    for key, value in best_val_stats.items():
        print(f"{key}: {value:.6f}")
    print(f"best_step = {best_info['best_step']}")
    print(f"best_train_score = {best_info['best_train_score']:.6f}")
    print(f"best_val_score = {best_info['best_val_score']:.6f}")
    print(f"selected ||R^T R - I||_F = {best_info['best_orthogonality_error']:.6e}")
    print(f"best R saved to: {best_info['global_best_R_path']}")

    print("\nEvaluation of selected best R on TEST:")
    best_test_stats = evaluate_matrix(best_R, Z_test, k=best_cfg.objective_k)
    for key, value in best_test_stats.items():
        print(f"{key}: {value:.6f}")
