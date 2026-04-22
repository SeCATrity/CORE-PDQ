import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

import random
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from PIL import Image

from attack_utils.dataset import load_dataset
from attack_utils.metrics import MetricsLogger
from attack_utils.config import EPSILONS

from attack_utils.PGD import run_pgd_attack
from attack_utils.DCCP import run_dccp_attack
from attack_utils.NES import run_nes_attack


THRESHOLD = {"hybridhash": 48, "neuralhash": 74, "dinohash": 62, "kalahash": 73, "corepdq": 88, "rdpdq": 88, "pdq": 90}
SQUINT_STEPS = {"hybridhash": 100, "corepdq": 100, "rdpdq": 100, "pdq": 100, "neuralhash": 100, "dinohash": 100, "kalahash": 100}
DCCP_Q_PATH = {
    "corepdq": "hashes/CORE-PHash/PDQ_redistribution.npy",
    "rdpdq": "hashes/CORE-PHash/PDQ_redistribution.npy",
    "rdphash": "hashes/CORE-PHash/pHash_redistribution.npy",
    "pdq": None,
    "phash": None,
}


def _to_hwc_float01(x):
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
    a = _to_hwc_float01(image_a)
    b = _to_hwc_float01(image_b)

    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in l2_norm: {tuple(a.shape)} vs {tuple(b.shape)}")

    return float(torch.linalg.vector_norm((a - b).reshape(-1), ord=2))


ATTACK_SUPPORT = {
    "pgd": {"evasion", "collision"},
    "nes": {"evasion", "collision"},
    "squint": {"evasion", "collision"},
    "dccp": {"evasion", "collision"},
}


def _check_attack_goal_supported(method_name: str, attack_goal: str):
    method_name = method_name.lower()
    attack_goal = attack_goal.lower()

    if method_name not in ATTACK_SUPPORT:
        raise ValueError(f"Unknown method_name: {method_name}")

    if attack_goal not in ATTACK_SUPPORT[method_name]:
        raise ValueError(
            f"Attack '{method_name}' does not support attack_goal='{attack_goal}'. "
            f"Supported goals: {sorted(ATTACK_SUPPORT[method_name])}"
        )


def _sample_collision_targets(dataset, source_image_id, num_targets=2):
    valid = []
    for idx in range(len(dataset)):
        tgt_id, tgt_img = dataset.__get_item__(idx)
        if tgt_id != source_image_id:
            valid.append((tgt_id, tgt_img))

    if not valid:
        return []

    k = min(num_targets, len(valid))
    return random.sample(valid, k)


def _resolve_hash_method_for_backend(method_name: str, hash_method: str) -> str:
    method_name = method_name.lower()
    hash_method = hash_method.lower()

    if method_name == "squint":
        # The current SQUINT backend still uses the legacy CORE-PHash naming.
        if hash_method == "corepdq":
            return "rdpdq"
        if hash_method == "corephash":
            return "rdphash"

    return hash_method


def _run_attack(
    *,
    method_name: str,
    attack_goal: str,
    hash_method: str,
    epsilon: float,
    image,
    target_image=None,
):
    method_name = method_name.lower()
    attack_goal = attack_goal.lower()
    backend_hash_method = _resolve_hash_method_for_backend(method_name, hash_method)

    _check_attack_goal_supported(method_name, attack_goal)

    common_kwargs = dict(
        source_image_path=None,
        output_path=None,
        hash_type=backend_hash_method,
        epsilon=epsilon,
        progress_callback=None,
        source_image_tensor=image,
    )

    if method_name == "nes":
        query_budget = 500 if attack_goal == "evasion" else 100
        kwargs = dict(
            **common_kwargs,
            steps=20,
            alpha=0.2,
            attack_mode=attack_goal,
            model_type="basic",
            Q_path=None,
            query_budget=query_budget,
            sigma=0.1,
            sample_size=20,
            random_seed=2026,
        )

        if attack_goal == "collision":
            if target_image is None:
                raise ValueError("target_image is required for NES collision.")
            kwargs["target_image_tensor"] = target_image

        return run_nes_attack(**kwargs)

    if method_name == "squint":
        if attack_goal == "evasion":
            from attack_utils.squint_evasion_attack import squint_attack
            return squint_attack(
                **common_kwargs,
                steps=SQUINT_STEPS[hash_method],
                alpha=0.0,
                init_image_path=None,
                reference_bits=None,
                reference_image_path=None,
                attack_mode="evasion",
            )

        if attack_goal == "collision":
            if target_image is None:
                raise ValueError("target_image is required for SQUINT collision.")

            from attack_utils.squint_collision_attack import squint_attack
            return squint_attack(
                **common_kwargs,
                steps=SQUINT_STEPS[hash_method],
                alpha=0.0,
                init_image_path=None,
                reference_bits=None,
                reference_image_path=None,
                target_image_tensor=target_image,
            )

        raise ValueError(f"Unsupported attack_goal for squint: {attack_goal}")

    if method_name == "pgd":
        if hash_method.lower() in {"pdq", "corepdq", "phash", "corephash", "rdpdq", "rdphash"}:
            raise ValueError(
                f"PGD in rq2 does not support hash_method='{hash_method}'. "
                "Supported rq2 PGD hash methods are deep hashes such as neuralhash, kalahash, dinohash, and hybridhash."
            )

        kwargs = dict(
            **common_kwargs,
            steps=100,
            alpha=0.5,
            reference_bits=None,
            reference_image_path=None,
            reference_image_tensor=image,
            init_image_path=None,
            score_mode="distance",
            query_budget=None,
            nes_samples=0,
            nes_sigma=0.0,
            device="cuda:1",
            random_seed=2026,
            align_to_budget=False,
            init_image_tensor=None,
            attack_mode=attack_goal,
        )

        if attack_goal == "collision":
            if target_image is None:
                raise ValueError("target_image is required for PGD collision.")
            kwargs["target_image_tensor"] = target_image

        return run_pgd_attack(**kwargs)

    if method_name == "dccp":
        kwargs = dict(
            **common_kwargs,
            steps=0,
            alpha=0.0,
            reference_bits=None,
            reference_image_path=None,
            reference_image_tensor=image,
            target_image_tensor=target_image,
            attack_mode=attack_goal,
            restarts=10,
            model_type="solution",
            Q_path=DCCP_Q_PATH.get(hash_method.lower()),
        )

        if attack_goal == "collision" and target_image is None:
            raise ValueError("target_image is required for DCCP collision.")

        return run_dccp_attack(**kwargs)

    raise ValueError(f"Unsupported method_name: {method_name}")


def _build_output_dir(results_dir: Path, method_name: str, hash_method: str, attack_goal: str, epsilon: float) -> Path:
    return results_dir / f"{method_name}_{hash_method}_{attack_goal}_eps_{epsilon}"


def _save_adv_image(output_dir: Path, image_id: str, adv_image: np.ndarray):
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = os.path.basename(str(image_id))
    Image.fromarray(adv_image).save(output_dir / filename)


def _log_result(
    logger,
    *,
    dataset_name: str,
    hash_method: str,
    method_name: str,
    attack_goal: str,
    epsilon: float,
    image_id: str,
    attack_result: Dict[str, object],
    source_image,
    target_image_id=None,
):
    adv_img = attack_result["adv_image"]

    row = {
        "dataset": dataset_name,
        "model_type": hash_method,
        "attack_method": method_name,
        "attack_goal": attack_goal,
        "epsilon": epsilon,
        "image_id": image_id,
        "best_distance": attack_result.get("best_distance"),
        "final_l2": l2_norm(source_image, adv_img),
        "queries": attack_result.get("queries"),
        "success": attack_result.get("success"),
    }

    if "final_l2_processed" in attack_result:
        row["final_l2_processed"] = attack_result["final_l2_processed"]
    elif "final_l2" in attack_result and method_name == "nes":
        row["final_l2_processed"] = attack_result["final_l2"]

    if "source_distance" in attack_result:
        row["source_distance"] = attack_result["source_distance"]
    if "target_distance" in attack_result:
        row["target_distance"] = attack_result["target_distance"]

    if target_image_id is not None:
        row["target_image_id"] = target_image_id

    logger.log(row)


def _load_processed_image_epsilon_pairs(csv_path) -> set:
    csv_path = str(csv_path)

    if not os.path.exists(csv_path):
        return set()

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Warning: failed to read existing CSV '{csv_path}': {e}")
        return set()

    required_cols = {"image_id", "epsilon"}
    if not required_cols.issubset(df.columns):
        print(f"Warning: CSV '{csv_path}' missing columns {sorted(required_cols)}.")
        return set()

    processed_pairs = set(
        zip(
            df["image_id"].dropna().astype(str),
            df["epsilon"].astype(float),
        )
    )

    print(f"Loaded {len(processed_pairs)} processed (image_id, epsilon) pairs from {csv_path}")
    return processed_pairs


def _is_processed(image_id: str, epsilon: float, processed_pairs: set) -> bool:
    return (str(image_id), float(epsilon)) in processed_pairs


def _get_epsilons(method_name: str, hash_method: str):
    if method_name.lower() == "squint":
        if hash_method not in THRESHOLD:
            raise KeyError(f"Missing threshold for hash_method={hash_method}")
        return [THRESHOLD[hash_method]]
    return EPSILONS


def evaluate(
    dataset,
    method_name,
    attack_goal,
    results_dir,
    hash_method="neuralhash",
    output_file="evasion_logs.csv",
):
    method_name = method_name.lower()
    attack_goal = attack_goal.lower()
    _check_attack_goal_supported(method_name, attack_goal)

    results_dir = Path(results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / output_file
    processed_pairs = _load_processed_image_epsilon_pairs(csv_path)

    logger = MetricsLogger(csv_path=Path(csv_path), summary_path=Path(f"{results_dir}/summary.json"))
    epsilons = _get_epsilons(method_name, hash_method)
    dataset_name = getattr(dataset, "name", "unknown")

    for eps in epsilons:
        eps_float = float(eps)

        for image_id, image in dataset:
            image_id_str = str(image_id)

            if _is_processed(image_id_str, eps_float, processed_pairs):
                print(f"Skipping already processed image: {image_id_str} at eps={eps_float}")
                continue

            if attack_goal == "collision":
                num_targets = 1 if method_name == "squint" else 20
                target_pairs = _sample_collision_targets(dataset, image_id, num_targets=num_targets)
                if not target_pairs:
                    continue
            else:
                target_pairs = [(None, None)]

            for target_image_id, target_image in target_pairs:
                attack_result = _run_attack(
                    method_name=method_name,
                    attack_goal=attack_goal,
                    hash_method=hash_method,
                    epsilon=eps,
                    image=image,
                    target_image=target_image,
                )

                output_dir = _build_output_dir(results_dir, method_name, hash_method, attack_goal, eps)
                _save_adv_image(output_dir, image_id_str, attack_result["adv_image"])

                _log_result(
                    logger,
                    dataset_name=dataset_name,
                    hash_method=hash_method,
                    method_name=method_name,
                    attack_goal=attack_goal,
                    epsilon=eps,
                    image_id=image_id_str,
                    attack_result=attack_result,
                    source_image=image,
                    target_image_id=target_image_id,
                )

            processed_pairs.add((image_id_str, eps_float))

        logger.save_summary()


import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run evaluation on one dataset.")

    parser.add_argument(
        "--datasets",
        type=str,
        help="Dataset directory path",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results/",
        help="Directory for saving CSV logs and adversarial images",
    )
    parser.add_argument(
        "--method_name",
        type=str,
        default="nes",
        help="Attack method name",
    )
    parser.add_argument(
        "--attack_goal",
        type=str,
        default="collision",
        help="Attack goal",
    )
    parser.add_argument(
        "--hash_method",
        type=str,
        default="corepdq",
        help="Hash method",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="evasion_logs.csv",
        help="Output CSV file name",
    )

    args = parser.parse_args()

    dataset_path = Path(args.datasets).resolve()
    subset = dataset_path.name
    results_dir = Path(args.results_dir).resolve()

    dataset = load_dataset(dataset_path)
    dataset.name = subset

    evaluate(
        dataset,
        method_name=args.method_name,
        attack_goal=args.attack_goal,
        results_dir=results_dir,
        hash_method=args.hash_method,
        output_file=args.output_file,
    )
