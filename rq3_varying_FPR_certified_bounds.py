from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image
import scipy.sparse as sp
import scipy.sparse.linalg as spla


SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = SCRIPT_DIR
DEFAULT_THRESHOLD_CONFIG = ARTIFACT_DIR / "migration_thresholds.json"
DEFAULT_IMAGE_DIR = ARTIFACT_DIR / "toydataset" / "ImageNet_dataset" / "imagenet_val"
DEFAULT_COREPDQ_MATRIX = ARTIFACT_DIR / "hashes" / "CORE-PDQ" / "PDQ_redistribution.npy"
DEFAULT_EVASION_CSV = SCRIPT_DIR / "certified_evasion_bounds.csv"
DEFAULT_COLLISION_CSV = SCRIPT_DIR / "certified_targeted_collision_bounds.csv"
DEFAULT_SUMMARY_JSON = SCRIPT_DIR / "certified_bounds_summary.json"
DEFAULT_IMAGE_SIZE = (256, 256)
DEFAULT_MAX_IMAGES = 100
SCHEME_ORDER = ("pdq", "rdpdq", "corepdq")
NORM_ORDER = ("l2", "linf")
SUMMARY_SCHEMES = ("corepdq", "pdq")
SUMMARY_FPRS = ("0.01%", "0.05%", "0.1%")
SUMMARY_NORM = "l2"
FPR_ORDER = ("0.01%", "0.05%", "0.1%", "0.4%")
RDPDQ_SEED = 2026
RDPDQ_TRIALS = 10
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute analytical certified evasion and targeted-collision bounds "
            "for PDQ, random-redistribution PDQ, and CORE-PDQ at every FPR "
            "threshold in migration_thresholds.json."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--threshold_config",
        "--threshold_file",
        dest="threshold_config",
        default=str(DEFAULT_THRESHOLD_CONFIG),
        help="JSON config containing PDQ, RDPDQ, and CORE-PDQ thresholds.",
    )
    parser.add_argument(
        "--image_dir",
        default=str(DEFAULT_IMAGE_DIR),
        help="Evaluation-image directory.",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=DEFAULT_MAX_IMAGES,
        help="Maximum number of sorted evaluation images; use 0 for all images.",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        nargs=2,
        default=DEFAULT_IMAGE_SIZE,
        metavar=("WIDTH", "HEIGHT"),
        help="Fixed RGB resize used by the certified linear preprocessing model.",
    )
    parser.add_argument(
        "--corepdq_matrix",
        default=str(DEFAULT_COREPDQ_MATRIX),
        help="Learned CORE-PDQ redistribution matrix.",
    )
    parser.add_argument(
        "--evasion_csv",
        default=str(DEFAULT_EVASION_CSV),
        help="Detailed per-image evasion-bound CSV.",
    )
    parser.add_argument(
        "--collision_csv",
        default=str(DEFAULT_COLLISION_CSV),
        help="Detailed ordered-pair targeted-collision-bound CSV.",
    )
    parser.add_argument(
        "--summary_json",
        default=str(DEFAULT_SUMMARY_JSON),
        help="Aggregate certified-bound JSON report.",
    )
    return parser.parse_args(argv)


def resolve_path(value: str, *, must_exist: bool = False) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def load_thresholds(path: Path) -> dict[str, dict[str, int]]:
    config = json.loads(path.read_text(encoding="utf-8"))
    thresholds: dict[str, dict[str, int]] = {}
    for scheme in SCHEME_ORDER:
        if scheme not in config:
            raise KeyError(f"Threshold config does not contain scheme '{scheme}'")
        raw_thresholds = config[scheme]
        parsed: dict[str, int] = {}
        for fpr in FPR_ORDER:
            if fpr not in raw_thresholds:
                raise KeyError(f"Threshold config is missing {scheme}/{fpr}")
            threshold = raw_thresholds[fpr]
            if isinstance(threshold, bool) or not isinstance(threshold, int):
                raise TypeError(
                    f"Expected integer threshold for {scheme}/{fpr}, got {threshold!r}"
                )
            if not 0 <= threshold < 256:
                raise ValueError(
                    f"Threshold for {scheme}/{fpr} lies outside [0, 255]: {threshold}"
                )
            parsed[str(fpr)] = threshold
        thresholds[scheme] = parsed
    return thresholds


def sample_random_redistribution_matrix(
    rng: np.random.Generator, dimension: int = 256
) -> np.ndarray:
    gaussian = rng.standard_normal((dimension - 1, dimension - 1))
    orthogonal, triangular = np.linalg.qr(gaussian)
    signs = np.sign(np.diag(triangular))
    signs[signs == 0] = 1.0
    orthogonal *= signs
    matrix = np.eye(dimension, dtype=np.float64)
    matrix[1:, 1:] = orthogonal
    return matrix


def matrix_to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def spectral_norm(matrix) -> float:
    return float(spla.svds(matrix, k=1, return_singular_vectors=False)[0])


def induced_inf_norm(matrix) -> float:
    if sp.issparse(matrix):
        row_sums = np.asarray(np.abs(matrix).sum(axis=1)).reshape(-1)
    else:
        row_sums = np.sum(np.abs(np.asarray(matrix)), axis=1)
    return float(np.max(row_sums))


def max_pairwise_row_norms(rows: np.ndarray, ord_value: int) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float64)
    result = np.empty(rows.shape[0], dtype=np.float64)
    for index, row in enumerate(rows):
        result[index] = np.max(np.linalg.norm(rows - row, ord=ord_value, axis=1))
    return result


def build_norm_data(weight_matrix: np.ndarray, p_norms: dict[str, float]):
    return {
        "l2": {
            "relative_row_norms": max_pairwise_row_norms(weight_matrix, 2),
            "p_norm": p_norms["l2"],
        },
        "linf": {
            "relative_row_norms": max_pairwise_row_norms(weight_matrix, 1),
            "p_norm": p_norms["linf"],
        },
    }


def prepare_schemes(
    image_size: tuple[int, int],
    corepdq_matrix_path: Path,
    rdpdq_seed: int,
    rdpdq_trials: int,
):
    artifact_path = str(ARTIFACT_DIR)
    if artifact_path not in sys.path:
        sys.path.insert(0, artifact_path)
    from hash_wrapper import PDQ

    evaluator = PDQ(
        image_size,
        redistribute=False,
        key=" ",
        drop_DC=False,
        Q_path=None,
        device="cpu",
    )
    base_weight = np.asarray(matrix_to_dense(evaluator.W), dtype=np.float64)
    core_matrix = np.asarray(np.load(corepdq_matrix_path), dtype=np.float64)
    if core_matrix.shape != (256, 256):
        raise ValueError(f"CORE-PDQ matrix has unexpected shape {core_matrix.shape}")

    rng = np.random.default_rng(rdpdq_seed)
    random_matrices = [
        sample_random_redistribution_matrix(rng) for _ in range(rdpdq_trials)
    ]
    p_norms = {
        "l2": spectral_norm(evaluator.P),
        "linf": induced_inf_norm(evaluator.P),
    }

    matrices = {
        "pdq": [np.eye(256, dtype=np.float64)],
        "rdpdq": random_matrices,
        "corepdq": [core_matrix],
    }
    norm_data = {}
    for scheme, redistribution_matrices in matrices.items():
        print(f"Preparing certificate norms for {scheme}")
        norm_data[scheme] = [
            build_norm_data(matrix @ base_weight, p_norms)
            for matrix in redistribution_matrices
        ]
    return evaluator, matrices, norm_data, p_norms


def list_image_paths(image_dir: Path, max_images: int) -> list[Path]:
    paths = sorted(
        path.resolve()
        for path in image_dir.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in VALID_EXTENSIONS
    )
    return paths if max_images == 0 else paths[:max_images]


def load_images(paths: Sequence[Path], image_size: tuple[int, int]):
    images: list[tuple[str, np.ndarray]] = []
    skipped = []
    for path in paths:
        try:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB").resize(image_size))
            images.append((path.name, rgb))
        except Exception as exc:
            skipped.append(f"{path}: {exc}")
    return images, skipped


def digest_from_coefficients(coefficients: np.ndarray) -> np.ndarray:
    coefficients = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    return coefficients > np.median(coefficients)


def precompute_outputs(images, evaluator, matrices):
    outputs = []
    for index, (image_name, rgb) in enumerate(images, start=1):
        processed = evaluator.downsample(rgb, use_matrix=False)
        _digest, base_coefficients = evaluator.compute_digest(processed, use_matrix=False)
        base_coefficients = np.asarray(base_coefficients, dtype=np.float64).reshape(-1)
        scheme_outputs = {}
        for scheme, redistribution_matrices in matrices.items():
            trials = []
            for matrix in redistribution_matrices:
                coefficients = matrix @ base_coefficients
                trials.append((digest_from_coefficients(coefficients), coefficients))
            scheme_outputs[scheme] = trials
        outputs.append((image_name, scheme_outputs))
        if index % 10 == 0 or index == len(images):
            print(f"Hashed {index}/{len(images)} evaluation images")
    return outputs


def per_bit_bounds(coefficients: np.ndarray, norm: str, norm_data) -> np.ndarray:
    coefficients = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    margins = np.abs(coefficients - np.median(coefficients))
    denominator = (
        np.asarray(norm_data["relative_row_norms"], dtype=np.float64)
        * float(norm_data["p_norm"])
    )
    if coefficients.shape != denominator.shape or np.any(denominator <= 0):
        raise ValueError("Invalid coefficient or certificate-norm dimensions")
    bounds = margins / denominator
    if norm == "linf":
        bounds *= 255.0
    return bounds


def evasion_bound(bit_bounds: np.ndarray, threshold: int) -> float:
    ordered = np.sort(bit_bounds)
    return float(ordered[threshold])


def targeted_collision_bound(
    source_digest: np.ndarray,
    target_digest: np.ndarray,
    source_bit_bounds: np.ndarray,
    threshold: int,
) -> float:
    differing = np.flatnonzero(source_digest != target_digest)
    if len(differing) <= threshold:
        return 0.0
    flips_required = len(differing) - threshold
    candidate_bounds = np.sort(source_bit_bounds[differing])
    return float(candidate_bounds[flips_required - 1])


def precompute_bit_bounds(outputs, norm_data):
    cache = {}
    for image_name, scheme_outputs in outputs:
        cache[image_name] = {}
        for scheme in SCHEME_ORDER:
            cache[image_name][scheme] = []
            for trial_index, (_digest, coefficients) in enumerate(scheme_outputs[scheme]):
                cache[image_name][scheme].append({
                    norm: per_bit_bounds(
                        coefficients,
                        norm,
                        norm_data[scheme][trial_index][norm],
                    )
                    for norm in NORM_ORDER
                })
    return cache


def mean_trial_bound(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def thresholds_for_trials(
    scheme: str,
    reported_threshold: int,
    trial_count: int,
) -> list[int]:
    # Repeat the scheme's configured threshold for every random-matrix trial.
    return [reported_threshold] * trial_count


def write_evasion_bounds(path, outputs, bit_bound_cache, thresholds):
    aggregates = defaultdict(list)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "image", "scheme", "fpr", "threshold", "norm",
            "certified_bound", "num_random_matrices", "threshold_policy",
        ])
        for image_name, scheme_outputs in outputs:
            for scheme in SCHEME_ORDER:
                trial_count = len(scheme_outputs[scheme])
                for fpr, threshold in thresholds[scheme].items():
                    trial_thresholds = thresholds_for_trials(
                        scheme,
                        threshold,
                        trial_count,
                    )
                    for norm in NORM_ORDER:
                        bound = mean_trial_bound([
                            evasion_bound(
                                bit_bound_cache[image_name][scheme][trial_index][norm],
                                trial_thresholds[trial_index],
                            )
                            for trial_index in range(trial_count)
                        ])
                        writer.writerow([
                            image_name, scheme, fpr, threshold, norm,
                            f"{bound:.17g}", trial_count,
                            (
                                "configured_rdpdq_threshold_all_random_matrices"
                                if scheme == "rdpdq"
                                else "reported_threshold"
                            ),
                        ])
                        aggregates[(scheme, fpr, norm)].append(bound)
    return aggregates


def write_collision_bounds(path, outputs, bit_bound_cache, thresholds):
    aggregates = defaultdict(list)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "source_image", "target_image", "scheme", "fpr", "threshold",
            "norm", "certified_bound", "clean_hamming_distance",
            "num_random_matrices", "threshold_policy",
        ])
        for source_index, (source_name, source_outputs) in enumerate(outputs):
            for target_index, (target_name, target_outputs) in enumerate(outputs):
                if source_index == target_index:
                    continue
                for scheme in SCHEME_ORDER:
                    trial_count = len(source_outputs[scheme])
                    clean_distances = [
                        int(np.count_nonzero(
                            source_outputs[scheme][trial_index][0]
                            != target_outputs[scheme][trial_index][0]
                        ))
                        for trial_index in range(trial_count)
                    ]
                    for fpr, threshold in thresholds[scheme].items():
                        trial_thresholds = thresholds_for_trials(
                            scheme,
                            threshold,
                            trial_count,
                        )
                        for norm in NORM_ORDER:
                            bound = mean_trial_bound([
                                targeted_collision_bound(
                                    source_outputs[scheme][trial_index][0],
                                    target_outputs[scheme][trial_index][0],
                                    bit_bound_cache[source_name][scheme][trial_index][norm],
                                    trial_thresholds[trial_index],
                                )
                                for trial_index in range(trial_count)
                            ])
                            writer.writerow([
                                source_name, target_name, scheme, fpr, threshold,
                                norm, f"{bound:.17g}",
                                f"{float(np.mean(clean_distances)):.17g}", trial_count,
                                (
                                    "configured_rdpdq_threshold_all_random_matrices"
                                    if scheme == "rdpdq"
                                    else "reported_threshold"
                                ),
                            ])
                            aggregates[(scheme, fpr, norm)].append(bound)
            if (source_index + 1) % 10 == 0 or source_index + 1 == len(outputs):
                print(
                    f"Computed targeted-collision bounds for "
                    f"{source_index + 1}/{len(outputs)} source images"
                )
    return aggregates


def summarize(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
    }


def nested_summaries(aggregates, thresholds):
    result = {}
    for scheme in SUMMARY_SCHEMES:
        result[scheme] = {}
        for fpr in SUMMARY_FPRS:
            threshold = thresholds[scheme][fpr]
            result[scheme][fpr] = {
                "threshold": threshold,
                "bounds": {
                    SUMMARY_NORM: summarize(
                        aggregates[(scheme, fpr, SUMMARY_NORM)]
                    )
                },
            }
    return result


def print_summary(goal: str, summaries) -> None:
    print(f"\n{goal.replace('_', ' ').title()} certified L2 bounds (mean)")
    for scheme in SUMMARY_SCHEMES:
        for fpr, record in summaries[scheme].items():
            l2 = record["bounds"]["l2"]
            print(
                f"{scheme:8s} FPR={fpr:>5s} threshold={record['threshold']:3d} "
                f"L2={l2['mean']:.6g}"
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    threshold_path = resolve_path(args.threshold_config, must_exist=True)
    image_dir = resolve_path(args.image_dir, must_exist=True)
    core_matrix_path = resolve_path(args.corepdq_matrix, must_exist=True)
    evasion_path = resolve_path(args.evasion_csv)
    collision_path = resolve_path(args.collision_csv)
    summary_path = resolve_path(args.summary_json)
    for output_path in (evasion_path, collision_path, summary_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.max_images < 0:
        raise ValueError("--max_images must be nonnegative")
    image_size = tuple(args.image_size)
    if any(value <= 0 for value in image_size):
        raise ValueError("--image_size values must be positive")

    thresholds = load_thresholds(threshold_path)
    rdpdq_seed = RDPDQ_SEED
    rdpdq_trials = RDPDQ_TRIALS
    if rdpdq_trials <= 0:
        raise ValueError("RDPDQ random-matrix count must be positive")
    evaluator, matrices, norm_data, _p_norms = prepare_schemes(
        image_size,
        core_matrix_path,
        rdpdq_seed,
        rdpdq_trials,
    )
    image_paths = list_image_paths(image_dir, args.max_images)
    if len(image_paths) < 2:
        raise ValueError("At least two evaluation images are required")
    images, _skipped = load_images(image_paths, image_size)
    if len(images) < 2:
        raise ValueError("Fewer than two images loaded successfully")

    outputs = precompute_outputs(images, evaluator, matrices)
    bit_bound_cache = precompute_bit_bounds(outputs, norm_data)
    evasion_aggregates = write_evasion_bounds(
        evasion_path,
        outputs,
        bit_bound_cache,
        thresholds,
    )
    collision_aggregates = write_collision_bounds(
        collision_path,
        outputs,
        bit_bound_cache,
        thresholds,
    )
    evasion_summaries = nested_summaries(evasion_aggregates, thresholds)
    collision_summaries = nested_summaries(collision_aggregates, thresholds)

    report = {
        "evasion": evasion_summaries,
        "targeted_collision": collision_summaries,
    }
    summary_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print_summary("evasion", evasion_summaries)
    print_summary("targeted_collision", collision_summaries)
    print(f"\nSaved evasion details to {evasion_path}")
    print(f"Saved targeted-collision details to {collision_path}")
    print(f"Saved aggregate report to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
