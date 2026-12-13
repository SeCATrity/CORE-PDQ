from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = SCRIPT_DIR.parent
DEFAULT_TRAIN_DIR = (
    SCRIPT_DIR / "../../../diffusion/dataset_COCO/imagenet_train"
).resolve()
DEFAULT_EVAL_DIR = ARTIFACT_DIR / "results" / "imagenet_val"
DEFAULT_MATRIX = ARTIFACT_DIR / "hashes" / "CORE-PDQ" / "PDQ_redistribution.npy"
DEFAULT_OUTPUT_JSON = (
    SCRIPT_DIR / "results" / "RQ3" / "digest_migration" / "migration_utility.json"
)
DEFAULT_THRESHOLD_CONFIG = SCRIPT_DIR / "migration_thresholds.json"
FPR_OPERATING_POINTS = ("0.01%", "0.05%", "0.1%", "0.4%")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate migration from ordinary PDQ digests to CORE-PDQ digests "
            "using operating-point thresholds loaded from a config file."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train_dir", default=str(DEFAULT_TRAIN_DIR))
    parser.add_argument("--eval_dir", default=str(DEFAULT_EVAL_DIR))
    parser.add_argument("--matrix", default=str(DEFAULT_MATRIX))
    parser.add_argument(
        "--output_json",
        default=str(DEFAULT_OUTPUT_JSON),
        help=(
            "Single compact JSON containing the operating point, detected "
            "fraction, and migration TPR."
        ),
    )
    parser.add_argument(
        "--threshold_config", default=str(DEFAULT_THRESHOLD_CONFIG),
        help="JSON file containing CORE-PDQ FPR and EER thresholds.",
    )
    parser.add_argument(
        "--threshold_mode",
        choices=("fpr", "eer", "both"),
        default="both",
        help="Evaluate configured t@FPR thresholds, t@EER, or both.",
    )
    parser.add_argument(
        "--samples", type=int, default=512,
        help="Monte Carlo coefficient samples per migrated digest.",
    )
    parser.add_argument(
        "--migration_seed", type=int, default=0,
        help="Digest-conditioned Monte Carlo seed, matching the estimator default.",
    )
    parser.add_argument("--min_std", type=float, default=1e-6)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def resolve_path(value: str, *, must_exist: bool = False) -> Path:
    path = Path(value).expanduser()
    path = (Path.cwd() / path).resolve() if not path.is_absolute() else path.resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def list_image_paths(directory: Path, maximum: int = 0) -> list[Path]:
    paths = sorted(
        path.resolve()
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    )
    return paths if maximum == 0 else paths[:maximum]


def load_threshold_config(
    path: Path, threshold_mode: str,
) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    try:
        configured = config["corepdq"]
    except (KeyError, TypeError) as exc:
        raise KeyError(f"{path} must contain a 'corepdq' object") from exc

    requested = []
    if threshold_mode in {"fpr", "both"}:
        requested.extend(FPR_OPERATING_POINTS)
    if threshold_mode in {"eer", "both"}:
        requested.append("EER")

    thresholds = {}
    for operating_point in requested:
        try:
            threshold = configured[operating_point]
        except (KeyError, TypeError) as exc:
            raise KeyError(
                f"Missing CORE-PDQ threshold for {operating_point} in {path}"
            ) from exc
        if isinstance(threshold, bool) or not isinstance(threshold, int):
            raise TypeError(
                f"Threshold for {operating_point} must be an integer, "
                f"got {threshold!r}"
            )
        if not 0 <= threshold <= 256:
            raise ValueError(
                f"Threshold for {operating_point} must be in [0, 256]"
            )
        thresholds[operating_point] = {
            "threshold": threshold,
            "threshold_source": str(path),
        }
    return thresholds


def hamming(left: np.ndarray, right: np.ndarray) -> int:
    left = np.asarray(left).reshape(-1)
    right = np.asarray(right).reshape(-1)
    if left.shape != right.shape:
        raise ValueError(f"Digest shape mismatch: {left.shape} vs {right.shape}")
    return int(np.count_nonzero(left != right))


def collect_migration_records(estimator, image_paths: Sequence[Path], label: str):
    records = []
    skipped = []
    for index, image_path in enumerate(image_paths, start=1):
        try:
            image = estimator_module.load_rgb_image(image_path)
            ordinary, coefficients = estimator.get_original_hash_and_coefficients(image)
            migrated, probabilities, confidence = estimator.predict_from_digest(ordinary)
            exact = estimator_module.exact_redistributed_digest(
                coefficients, estimator.matrix
            )
            records.append({
                "path": image_path,
                "ordinary": ordinary,
                "migrated": migrated,
                "exact": exact,
                "distance": hamming(migrated, exact),
                "bit_accuracy": float(np.mean(migrated == exact)),
                "mean_confidence": float(np.mean(confidence)),
                "mean_probability": float(np.mean(probabilities)),
            })
        except Exception as exc:
            skipped.append(f"{image_path}: {type(exc).__name__}: {exc}")
        if index % 100 == 0 or index == len(image_paths):
            print(f"[{label}] Migrated {index}/{len(image_paths)} images")
    return records, skipped


def summarize_evaluation(records, thresholds):
    distances = np.asarray([record["distance"] for record in records], dtype=np.int64)
    result = {}
    for fpr, threshold_record in thresholds.items():
        threshold = int(threshold_record["threshold"])
        detected = distances <= threshold
        record = {
            "threshold": threshold,
            "tpr": float(np.mean(detected)),
            "num_detected": int(np.count_nonzero(detected)),
            "num_evaluated": int(len(distances)),
            "threshold_source": threshold_record["threshold_source"],
        }
        if "empirical_fpr_percent" in threshold_record:
            record["calibration_empirical_fpr_percent"] = float(
                threshold_record["empirical_fpr_percent"]
            )
        if "target_fpr_percent" in threshold_record:
            record["calibration_target_fpr_percent"] = float(
                threshold_record["target_fpr_percent"]
            )
        result[fpr] = record
    return result


def format_results_table(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return the compact JSON representation used by the result table."""
    rows = []
    for operating_point, record in results.items():
        detected = int(record["num_detected"])
        evaluated = int(record["num_evaluated"])
        tpr_percent = 100.0 * float(record["tpr"])
        rows.append({
            "operating_point": (
                "EER"
                if operating_point == "EER"
                else f"FPR {operating_point}"
            ),
            "detected": f"{detected}/{evaluated}",
            "migration_tpr": f"{tpr_percent:.10g}%",
        })
    return {"results": rows}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.samples < 1 or args.min_std <= 0:
        raise ValueError("samples must be positive and min_std must exceed zero")

    train_dir = resolve_path(args.train_dir, must_exist=True)
    eval_dir = resolve_path(args.eval_dir, must_exist=True)
    matrix_path = resolve_path(args.matrix, must_exist=True)
    threshold_config_path = resolve_path(args.threshold_config, must_exist=True)
    output_path = resolve_path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    global estimator_module
    for import_path in (ARTIFACT_DIR, SCRIPT_DIR):
        if str(import_path) not in sys.path:
            sys.path.insert(0, str(import_path))
    import rq3_pdq_digest_estimator as estimator_module

    estimator = estimator_module.AggregatedPDQDigestWrapper(
        matrix_path=str(matrix_path),
        samples=args.samples,
        seed=args.migration_seed,
        min_std=args.min_std,
        device=args.device,
    )
    print(f"Fitting migration model on {train_dir}")
    estimator.fit(str(train_dir))

    thresholds = load_threshold_config(
        threshold_config_path, args.threshold_mode
    )

    eval_paths = list_image_paths(eval_dir)
    if not eval_paths:
        raise ValueError(f"No supported ImageNet validation images found in {eval_dir}")
    eval_records, eval_skipped = collect_migration_records(
        estimator, eval_paths, "ImageNet validation"
    )
    if not eval_records:
        raise ValueError("No ImageNet validation images were evaluated successfully")

    results = summarize_evaluation(eval_records, thresholds)
    output_path.write_text(
        json.dumps(format_results_table(results), indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nMigration TPR by operating point")
    for operating_point, record in results.items():
        print(
            f"{operating_point:>5s} threshold={record['threshold']:3d} "
            f"TPR={record['tpr']:.6f} "
            f"({record['num_detected']}/{record['num_evaluated']})"
        )
    print(f"\nMigration utility results: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
