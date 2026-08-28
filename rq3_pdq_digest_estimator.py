from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple
import warnings

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import scipy.fftpack 
from PIL import Image

with warnings.catch_warnings(), redirect_stdout(io.StringIO()), redirect_stderr(
    io.StringIO()
):
    warnings.simplefilter("ignore")
    from hash_wrapper import UnifiedHashWrapper


DEFAULT_MATRIX_PATH = SCRIPT_DIR / "hashes" / "CORE-PDQ" / "PDQ_redistribution.npy"
DEFAULT_OUTPUT_PATH = SCRIPT_DIR / "results" / "pdq_digest_estimation_metrics.json"
DEFAULT_DETECTION_THRESHOLDS = tuple(range(50, 91, 5))
DEFAULT_IMAGE_PAIRS = 10_000
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate redistributed PDQ hashes from ordinary PDQ digests and "
            "evaluate them against exact redistributed hashes."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--estimation_dataset",
        required=True,
        help=(
            "Dataset used to estimate conditional coefficient moments."
        ),
    )
    parser.add_argument(
        "--prediction_dataset",
        required=True,
        help=(
            "Entire dataset used for TPR, FPR, bit-accuracy, and confidence "
            "evaluation."
        ),
    )
    parser.add_argument(
        "--matrix-path",
        default=str(DEFAULT_MATRIX_PATH),
        help="Path to the fixed PDQ redistribution matrix (.npy).",
    )
    parser.add_argument(
        "--output-json",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path for aggregate evaluation metrics.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=512,
        help="Monte Carlo coefficient samples per predicted digest.",
    )
    parser.add_argument(
        "--detection-thresholds",
        "--detection-threshold",
        dest="detection_thresholds",
        type=int,
        nargs="+",
        default=list(DEFAULT_DETECTION_THRESHOLDS),
        help=(
            "Inclusive Hamming-distance thresholds at which to report "
            "TPR and FPR."
        ),
    )
    parser.add_argument(
        "--num-image-pairs",
        type=int,
        default=DEFAULT_IMAGE_PAIRS,
        help="Number of unique different-image pairs used to estimate FPR.",
    )
    parser.add_argument(
        "--max-estimation-images",
        "--num-estimation-images",
        dest="max_estimation_images",
        type=int,
        default=None,
        help=(
            "Maximum number of valid, sorted images used to estimate the "
            "per-position conditional means and variances. Uses all images "
            "when omitted."
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed.")
    parser.add_argument(
        "--min-std",
        type=float,
        default=1e-6,
        help="Minimum conditional coefficient standard deviation.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device passed to UnifiedHashWrapper, for example cpu or cuda.",
    )
    return parser.parse_args()


def list_image_paths(dataset_path: Path) -> List[Path]:
    if not dataset_path.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist: {dataset_path}")
    return sorted(
        path
        for path in dataset_path.rglob("*")
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    )


def load_rgb_image(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


class RunningConditionalMoments:

    def __init__(self, dimension: int):
        self.dimension = int(dimension)
        self.count = np.zeros((2, dimension), dtype=np.int64)
        self.mean = np.zeros((2, dimension), dtype=np.float64)
        self.m2 = np.zeros((2, dimension), dtype=np.float64)
        self.global_count = 0
        self.global_mean = np.zeros(dimension, dtype=np.float64)
        self.global_m2 = np.zeros(dimension, dtype=np.float64)

    def update(self, digest: np.ndarray, coefficients: np.ndarray) -> None:
        digest = np.asarray(digest, dtype=np.uint8).reshape(-1)
        coefficients = np.asarray(coefficients, dtype=np.float64).reshape(-1)
        if digest.size != self.dimension or coefficients.size != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} bits and coefficients, got "
                f"{digest.size} and {coefficients.size}."
            )
        if not set(np.unique(digest).tolist()).issubset({0, 1}):
            raise ValueError("PDQ digest must contain only 0 and 1.")

        self.global_count += 1
        delta = coefficients - self.global_mean
        self.global_mean += delta / self.global_count
        self.global_m2 += delta * (coefficients - self.global_mean)

        positions = np.arange(self.dimension)
        old_count = self.count[digest, positions]
        new_count = old_count + 1
        old_mean = self.mean[digest, positions]
        conditional_delta = coefficients - old_mean
        new_mean = old_mean + conditional_delta / new_count

        self.count[digest, positions] = new_count
        self.mean[digest, positions] = new_mean
        self.m2[digest, positions] += conditional_delta * (coefficients - new_mean)

    def finalize(self, min_std: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.global_count < 2:
            raise ValueError("At least two valid estimation images are required.")

        global_variance = self.global_m2 / (self.global_count - 1)
        means = self.mean.copy()
        variances = np.empty_like(self.mean)
        fallback = self.count < 2

        for bit in (0, 1):
            valid = ~fallback[bit]
            variances[bit, valid] = (
                self.m2[bit, valid] / (self.count[bit, valid] - 1)
            )
            means[bit, fallback[bit]] = self.global_mean[fallback[bit]]
            variances[bit, fallback[bit]] = global_variance[fallback[bit]]

        standard_deviations = np.sqrt(np.maximum(variances, float(min_std) ** 2))
        return means, standard_deviations, fallback


class AggregatedPDQDigestWrapper:

    def __init__(
        self,
        matrix_path: str,
        samples: int = 512,
        seed: int = 0,
        min_std: float = 1e-6,
        device: str = "cpu",
    ):
        if samples <= 0:
            raise ValueError("samples must be positive.")
        if min_std <= 0:
            raise ValueError("min_std must be positive.")

        self.matrix_path = Path(matrix_path).expanduser().resolve()
        self.matrix = np.asarray(np.load(self.matrix_path), dtype=np.float64)
        if self.matrix.ndim != 2 or self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError(f"Expected a square matrix, got {self.matrix.shape}.")

        self.dimension = self.matrix.shape[0]
        self.samples = int(samples)
        self.seed = int(seed)
        self.min_std = float(min_std)
        self.pdq = UnifiedHashWrapper(method="pdq", mode="basic", device=device)
        if str(device).strip().lower() == "cpu":
            self.pdq.engine.device = None
        self.means: Optional[np.ndarray] = None
        self.standard_deviations: Optional[np.ndarray] = None
        self.fallback_mask: Optional[np.ndarray] = None
        self.estimation_count = 0
        self.estimation_skipped = 0

    def _get_original_hash(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        digest, coefficients = self.pdq.get_hash(image)
        return (
            np.asarray(digest, dtype=np.uint8).reshape(-1),
            np.asarray(coefficients, dtype=np.float64).reshape(-1),
        )

    def fit(
        self, dataset_path: str, max_images: Optional[int] = None
    ) -> Dict[str, object]:
        if max_images is not None and max_images < 2:
            raise ValueError("max_images must be at least 2 when specified.")

        image_paths = list_image_paths(Path(dataset_path).expanduser().resolve())
        if not image_paths:
            raise ValueError(f"No supported images found under {dataset_path}")

        moments = RunningConditionalMoments(self.dimension)
        skipped = 0
        scanned = 0
        for image_path in image_paths:
            if max_images is not None and moments.global_count >= max_images:
                break
            scanned += 1
            try:
                digest, coefficients = self._get_original_hash(load_rgb_image(image_path))
                moments.update(digest, coefficients)
            except Exception:
                skipped += 1

        self.means, self.standard_deviations, self.fallback_mask = moments.finalize(
            self.min_std
        )
        self.estimation_count = moments.global_count
        self.estimation_skipped = skipped
        return {
            "valid_images": self.estimation_count,
            "skipped_images": skipped,
            "scanned_images": scanned,
            "available_images": len(image_paths),
            "max_images": max_images,
            "fallback_bit_positions": int(self.fallback_mask.sum()),
        }

    def _rng_for_digest(self, digest: np.ndarray) -> np.random.Generator:
        packed = np.packbits(np.asarray(digest, dtype=np.uint8)).tobytes()
        digest_seed = int.from_bytes(
            hashlib.blake2b(packed, digest_size=8).digest(), "little"
        )
        return np.random.default_rng(digest_seed ^ self.seed)

    def predict_from_digest(
        self, digest: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.means is None or self.standard_deviations is None:
            raise RuntimeError("Call fit(estimation_dataset) before prediction.")

        digest = np.asarray(digest, dtype=np.uint8).reshape(-1)
        if digest.size != self.dimension:
            raise ValueError(f"Expected a {self.dimension}-bit digest, got {digest.size}.")

        positions = np.arange(self.dimension)
        means = self.means[digest, positions]
        standard_deviations = self.standard_deviations[digest, positions]
        rng = self._rng_for_digest(digest)
        coefficient_samples = rng.normal(
            loc=means,
            scale=standard_deviations,
            size=(self.samples, self.dimension),
        )

        transformed = coefficient_samples @ self.matrix.T
        medians = np.median(transformed, axis=1, keepdims=True)
        sampled_digests = transformed > medians

        ones = sampled_digests.sum(axis=0)
        bit_probabilities = (ones + 1.0) / (self.samples + 2.0)

        predicted_digest = np.zeros(self.dimension, dtype=np.uint8)
        predicted_digest[np.argsort(bit_probabilities)[-(self.dimension // 2):]] = 1
        bit_confidences = np.where(
            predicted_digest == 1,
            bit_probabilities,
            1.0 - bit_probabilities,
        )
        return predicted_digest, bit_probabilities, bit_confidences

    def get_hash(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        original_digest, _coefficients = self._get_original_hash(image)
        return self.predict_from_digest(original_digest)

    def get_original_hash_and_coefficients(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self._get_original_hash(image)


def exact_redistributed_digest(coefficients: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    transformed = matrix @ np.asarray(coefficients, dtype=np.float64).reshape(-1)
    return (transformed > np.median(transformed)).astype(np.uint8)


class ReferenceDigestRecord(NamedTuple):

    path: Path
    estimated_digest: np.ndarray
    exact_digest: np.ndarray


def evaluate_and_build_reference_database(
    estimator: AggregatedPDQDigestWrapper,
    dataset_path: str,
    detection_thresholds: Sequence[int] = DEFAULT_DETECTION_THRESHOLDS,
    num_image_pairs: int = DEFAULT_IMAGE_PAIRS,
    seed: int = 0,
) -> Tuple[Dict[str, object], List[ReferenceDigestRecord]]:
    image_paths = list_image_paths(Path(dataset_path).expanduser().resolve())
    if not image_paths:
        raise ValueError(f"No supported images found under {dataset_path}")

    dimension = estimator.dimension
    thresholds = [int(threshold) for threshold in detection_thresholds]
    if not thresholds:
        raise ValueError("At least one detection threshold is required.")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("Detection thresholds must be unique.")
    invalid_thresholds = [
        threshold
        for threshold in thresholds
        if threshold < 0 or threshold > dimension
    ]
    if invalid_thresholds:
        raise ValueError(
            f"Detection thresholds must be between 0 and {dimension}, got "
            f"{invalid_thresholds}."
        )
    if num_image_pairs <= 0:
        raise ValueError("num_image_pairs must be positive.")

    hamming_distances: List[int] = []
    total_confidence = 0.0
    correct_count = 0
    reference_database: List[ReferenceDigestRecord] = []

    for image_path in image_paths:
        try:
            image = load_rgb_image(image_path)
            original_digest, coefficients = estimator.get_original_hash_and_coefficients(image)
            predicted, _probabilities, confidence = estimator.predict_from_digest(
                original_digest
            )
            target = exact_redistributed_digest(coefficients, estimator.matrix)
            reference_database.append(
                ReferenceDigestRecord(
                    path=image_path.resolve(),
                    estimated_digest=predicted.copy(),
                    exact_digest=target.copy(),
                )
            )

            correct = predicted == target
            hamming = int(np.count_nonzero(~correct))
            hamming_distances.append(hamming)
            total_confidence += float(confidence.sum())
            correct_count += int(correct.sum())
        except Exception:
            pass

    valid_images = len(hamming_distances)
    if valid_images == 0:
        raise ValueError("No prediction images could be evaluated.")

    possible_pairs = valid_images * (valid_images - 1) // 2
    if num_image_pairs > possible_pairs:
        raise ValueError(
            f"Requested {num_image_pairs} unique different-image pairs, but "
            f"only {possible_pairs} are available from {valid_images} images."
        )

    rng = np.random.default_rng(seed)
    seen_pairs = set()
    selected_pairs: List[Tuple[int, int]] = []
    while len(selected_pairs) < num_image_pairs:
        remaining = num_image_pairs - len(selected_pairs)
        candidates = rng.integers(
            0, valid_images, size=(max(32, 2 * remaining), 2)
        )
        for first, second in candidates:
            first = int(first)
            second = int(second)
            if first == second:
                continue
            unordered_pair = (min(first, second), max(first, second))
            if unordered_pair in seen_pairs:
                continue
            seen_pairs.add(unordered_pair)
            selected_pairs.append((first, second))
            if len(selected_pairs) == num_image_pairs:
                break
    pair_indices = np.asarray(selected_pairs, dtype=np.int64)
    exact_indices = pair_indices[:, 0]
    estimated_indices = pair_indices[:, 1]

    exact_digests = np.stack(
        [record.exact_digest for record in reference_database]
    )
    estimated_digests = np.stack(
        [record.estimated_digest for record in reference_database]
    )
    estimated_negative_distances = np.count_nonzero(
        exact_digests[exact_indices] != estimated_digests[estimated_indices], axis=1
    )
    exact_negative_distances = np.count_nonzero(
        exact_digests[exact_indices] != exact_digests[estimated_indices], axis=1
    )

    total_bits = valid_images * dimension
    estimated_positive_distances = np.asarray(hamming_distances, dtype=np.float64)
    exact_positive_distances = np.zeros(valid_images, dtype=np.float64)
    metrics = {
        "threshold_metrics": {
            str(threshold): {
                "TPR": float(np.mean(estimated_positive_distances <= threshold)),
                "FPR": float(np.mean(estimated_negative_distances <= threshold)),
                "exact_digest_TPR": float(
                    np.mean(exact_positive_distances <= threshold)
                ),
                "exact_digest_FPR": float(
                    np.mean(exact_negative_distances <= threshold)
                ),
            }
            for threshold in thresholds
        },
        "overall_estimation_bit_accuracy": correct_count / total_bits,
        "average_bit_estimation_confidence": total_confidence / total_bits,
    }
    return metrics, reference_database


def evaluate(
    estimator: AggregatedPDQDigestWrapper,
    dataset_path: str,
    detection_thresholds: Sequence[int] = DEFAULT_DETECTION_THRESHOLDS,
    num_image_pairs: int = DEFAULT_IMAGE_PAIRS,
    seed: int = 0,
) -> Dict[str, object]:
    metrics, _reference_database = evaluate_and_build_reference_database(
        estimator,
        dataset_path,
        detection_thresholds=detection_thresholds,
        num_image_pairs=num_image_pairs,
        seed=seed,
    )
    return metrics


def auc_from_distances(
    positive_distances: Sequence[int], negative_distances: Sequence[int]
) -> float:
    positive = np.asarray(positive_distances, dtype=np.int64)
    negative = np.sort(np.asarray(negative_distances, dtype=np.int64))
    if positive.size == 0 or negative.size == 0:
        raise ValueError("Both positive and negative distances are required for AUC.")

    # Tie-aware equivalent of roc_auc_score(labels, -distance), as used by RQ3.
    negative_below = np.searchsorted(negative, positive, side="left")
    negative_at_or_below = np.searchsorted(negative, positive, side="right")
    negative_equal = negative_at_or_below - negative_below
    negative_above = negative.size - negative_at_or_below
    return float(
        (negative_above.sum() + 0.5 * negative_equal.sum())
        / (positive.size * negative.size)
    )


def evaluate_transformation_auc(
    estimator: AggregatedPDQDigestWrapper,
    query_dataset_path: str,
    reference_database: Sequence[ReferenceDigestRecord],
) -> Dict[str, object]:
    query_paths = list_image_paths(Path(query_dataset_path).expanduser().resolve())
    if not query_paths:
        raise ValueError(f"No supported images found under {query_dataset_path}")
    if not reference_database:
        raise ValueError("The migrated reference digest database is empty.")

    reference_paths = [record.path.resolve() for record in reference_database]
    estimated_reference_digests = np.stack(
        [
            np.asarray(record.estimated_digest, dtype=np.uint8)
            for record in reference_database
        ]
    )
    exact_reference_digests = np.stack(
        [np.asarray(record.exact_digest, dtype=np.uint8) for record in reference_database]
    )
    manipulations = get_manipulations(np.random.default_rng(estimator.seed))
    transformations_per_image = sum(len(intensities) for _, _, intensities in manipulations)
    exact_positive_distances: List[int] = []
    exact_negative_distances: List[int] = []
    estimated_positive_distances: List[int] = []
    estimated_negative_distances: List[int] = []
    migrated_digest_cache: Dict[bytes, np.ndarray] = {}
    valid_images = skipped = 0

    for index, query_path in enumerate(query_paths, start=1):
        try:
            with Image.open(query_path) as opened_image:
                image = opened_image.convert("RGB").copy()

            ordinary_digest, coefficients = estimator.get_original_hash_and_coefficients(
                np.asarray(image, dtype=np.uint8)
            )
            exact_query_digest = exact_redistributed_digest(
                coefficients, estimator.matrix
            )
            estimated_query_digest, _probabilities, _confidence = (
                estimator.predict_from_digest(ordinary_digest)
            )

            candidate_mask = np.fromiter(
                (path != query_path.resolve() for path in reference_paths),
                dtype=bool,
                count=len(reference_paths),
            )
            if not candidate_mask.any():
                raise ValueError("No unrelated reference digest remains for this query.")
            exact_negative_distance = int(
                np.count_nonzero(
                    exact_reference_digests[candidate_mask] != exact_query_digest,
                    axis=1,
                ).min()
            )
            estimated_negative_distance = int(
                np.count_nonzero(
                    estimated_reference_digests[candidate_mask]
                    != estimated_query_digest,
                    axis=1,
                ).min()
            )

            image_exact_positive_distances: List[int] = []
            image_estimated_positive_distances: List[int] = []
            for _name, manipulation, intensities in manipulations:
                for intensity in intensities:
                    transformed_image = manipulation(image, intensity)
                    transformed_ordinary_digest, transformed_coefficients = (
                        estimator.get_original_hash_and_coefficients(
                            np.asarray(transformed_image.convert("RGB"), dtype=np.uint8)
                        )
                    )
                    exact_transformed_digest = exact_redistributed_digest(
                        transformed_coefficients, estimator.matrix
                    )
                    cache_key = np.packbits(transformed_ordinary_digest).tobytes()
                    migrated_digest = migrated_digest_cache.get(cache_key)
                    if migrated_digest is None:
                        migrated_digest, _probabilities, _confidence = (
                            estimator.predict_from_digest(transformed_ordinary_digest)
                        )
                        migrated_digest_cache[cache_key] = migrated_digest
                    exact_transformed_distance = int(
                        np.count_nonzero(
                            exact_transformed_digest != exact_query_digest
                        )
                    )
                    estimated_transformed_distance = int(
                        np.count_nonzero(
                            migrated_digest != estimated_query_digest
                        )
                    )
                    image_exact_positive_distances.append(
                        min(exact_negative_distance, exact_transformed_distance)
                    )
                    image_estimated_positive_distances.append(
                        min(
                            estimated_negative_distance,
                            estimated_transformed_distance,
                        )
                    )
            exact_positive_distances.extend(image_exact_positive_distances)
            exact_negative_distances.extend(
                [exact_negative_distance] * len(image_exact_positive_distances)
            )
            estimated_positive_distances.extend(image_estimated_positive_distances)
            estimated_negative_distances.extend(
                [estimated_negative_distance]
                * len(image_estimated_positive_distances)
            )
            valid_images += 1
        except Exception:
            skipped += 1

    if valid_images == 0:
        raise ValueError("No estimation-dataset query images could be evaluated for AUC.")

    exact_positive_array = np.asarray(exact_positive_distances, dtype=np.float64)
    exact_negative_array = np.asarray(exact_negative_distances, dtype=np.float64)
    estimated_positive_array = np.asarray(
        estimated_positive_distances, dtype=np.float64
    )
    estimated_negative_array = np.asarray(
        estimated_negative_distances, dtype=np.float64
    )
    exact_auc = auc_from_distances(
        exact_positive_distances, exact_negative_distances
    )
    estimated_auc = auc_from_distances(
        estimated_positive_distances, estimated_negative_distances
    )
    return {
        "auc": estimated_auc,
        "exact_digest_auc": exact_auc,
        "estimated_digest_auc": estimated_auc,
        "valid_query_images": valid_images,
        "skipped_query_images": skipped,
        "reference_digests": len(reference_database),
        "transformations_per_image": transformations_per_image,
        "positive_samples": len(estimated_positive_distances),
        "negative_samples": len(estimated_negative_distances),
        "positive_samples_per_scenario": len(exact_positive_distances),
        "negative_samples_per_scenario": len(exact_negative_distances),
        "unique_migrated_query_digests": len(migrated_digest_cache),
        "mean_positive_distance": float(estimated_positive_array.mean()),
        "mean_negative_distance": float(estimated_negative_array.mean()),
        "exact_digest": {
            "query_digest": "exact",
            "reference_and_transformed_digests": "exact",
            "auc": exact_auc,
            "mean_positive_distance": float(exact_positive_array.mean()),
            "mean_negative_distance": float(exact_negative_array.mean()),
        },
        "estimated_digest": {
            "query_digest": "estimated",
            "reference_and_transformed_digests": "estimated",
            "auc": estimated_auc,
            "mean_positive_distance": float(estimated_positive_array.mean()),
            "mean_negative_distance": float(estimated_negative_array.mean()),
        },
    }


def print_metrics(metrics: Dict[str, object]) -> None:
    for threshold, rates in metrics["threshold_metrics"].items():
        print(
            f"Threshold {threshold}: TPR={rates['TPR']:.6f}, "
            f"FPR={rates['FPR']:.6f}"
        )
        print(
            f"Threshold {threshold} (all exact digests): "
            f"TPR={rates['exact_digest_TPR']:.6f}, "
            f"FPR={rates['exact_digest_FPR']:.6f}"
        )
    print(
        "Overall estimation bit accuracy: "
        f"{metrics['overall_estimation_bit_accuracy']:.6f}"
    )
    print(
        "Average bit estimation confidence: "
        f"{metrics['average_bit_estimation_confidence']:.6f}"
    )


def main() -> None:
    args = parse_args()
    estimation_dataset = str(Path(args.estimation_dataset).expanduser().resolve())
    prediction_dataset = str(Path(args.prediction_dataset).expanduser().resolve())
    output_path = Path(args.output_json).expanduser().resolve()

    estimator = AggregatedPDQDigestWrapper(
        matrix_path=args.matrix_path,
        samples=args.samples,
        seed=args.seed,
        min_std=args.min_std,
        device=args.device,
    )

    estimator.fit(
        estimation_dataset, max_images=args.max_estimation_images
    )
    metrics, _reference_database = evaluate_and_build_reference_database(
        estimator,
        prediction_dataset,
        detection_thresholds=args.detection_thresholds,
        num_image_pairs=args.num_image_pairs,
        seed=args.seed,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(metrics, output_file, indent=2)
        output_file.write("\n")
    print_metrics(metrics)


if __name__ == "__main__":
    main()
