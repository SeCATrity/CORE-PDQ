import argparse
import io
import math
import os
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from hash_wrapper import PDQ, hamming_distance


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGE_DIR = os.path.join(REPO_ROOT, "toydataset", "COCO_dataset", "coco_test")
DEFAULT_IMG_SIZE = (128, 128)
DEFAULT_KEY = "This is the key!"

if hasattr(Image, "Resampling"):
    BICUBIC = Image.Resampling.BICUBIC
else:
    BICUBIC = Image.BICUBIC


def list_image_paths(img_dir: str) -> List[str]:
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    image_paths: List[str] = []

    for root, _, files in os.walk(img_dir):
        for name in files:
            if name.startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in valid_exts:
                image_paths.append(os.path.join(root, name))

    return sorted(image_paths)


def compress_image(image: Image.Image, quality: float) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(round(float(quality))))
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB").copy()


def adjust_brightness(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(image).enhance(float(factor))


def adjust_contrast(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Contrast(image).enhance(float(factor))


def add_gaussian_noise(image: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    sigma = float(sigma)
    if sigma <= 0.0:
        return image.copy()

    arr = np.asarray(image, dtype=np.float32)
    noisy = np.clip(arr + rng.normal(0.0, sigma, arr.shape), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(noisy)


def apply_gaussian_blur(image: Image.Image, radius: float) -> Image.Image:
    radius = float(radius)
    if radius <= 0.0:
        return image.copy()
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def rotate(image: Image.Image, angle: float) -> Image.Image:
    return image.rotate(float(angle), resample=BICUBIC)


def center_crop(image: Image.Image, keep_ratio: float) -> Image.Image:
    keep_ratio = float(keep_ratio)
    if keep_ratio >= 1.0:
        return image.copy()

    width, height = image.size
    crop_width = max(1, int(round(width * keep_ratio)))
    crop_height = max(1, int(round(height * keep_ratio)))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    cropped = image.crop((left, top, left + crop_width, top + crop_height))
    return cropped.resize((width, height), resample=BICUBIC)


def build_manipulations(
    noise_rng: np.random.Generator,
) -> List[Tuple[str, Callable[[Image.Image, float], Image.Image], Sequence[float]]]:
    return [
        ("jpeg", compress_image, list(range(100, 0, -10))),
        ("brightness", adjust_brightness, list(np.arange(1, 3, 0.2))),
        ("contrast", adjust_contrast, list(np.arange(1, 3, 0.2))),
        ("noise", lambda image, sigma: add_gaussian_noise(image, sigma, noise_rng), list(range(0, 100, 10))),
        ("gaus_blur", apply_gaussian_blur, list(np.arange(1, 3, 0.2))),
        ("rotate", rotate, list(range(0, 60, 5))),
        ("crop", center_crop, list(np.arange(1, 0, -0.1))),
    ]


def compute_digest(hasher: PDQ, image: Image.Image) -> np.ndarray:
    arr = np.asarray(image, dtype=np.uint8)
    downsampled = hasher.downsample(arr, use_matrix=False)
    digest, _ = hasher.compute_digest(downsampled, use_matrix=False)
    return np.asarray(digest, dtype=np.uint8).reshape(-1)


def compute_manipulation_digests(
    hasher: PDQ,
    image_paths: Sequence[str],
    manipulations: Sequence[Tuple[str, Callable[[Image.Image, float], Image.Image], Sequence[float]]],
) -> Dict[str, List[List[np.ndarray]]]:
    digests_by_manip = {name: [] for name, _, _ in manipulations}

    for path in image_paths:
        with Image.open(path) as image:
            rgb_image = image.convert("RGB")

            for manip_name, manip_fn, intensities in manipulations:
                per_image_digests = []
                for intensity in intensities:
                    processed_image = manip_fn(rgb_image, intensity)
                    per_image_digests.append(compute_digest(hasher, processed_image))
                digests_by_manip[manip_name].append(per_image_digests)

    return digests_by_manip


def randint_excluding(rng: random.Random, low: int, high: int, exclude: int) -> int:
    if high - low <= 1:
        raise ValueError("Need at least two indices to sample while excluding one value.")

    sampled = rng.randrange(low, high - 1)
    if sampled >= exclude:
        sampled += 1
    return sampled


def get_smallest_intensities(num_intensity: int, fraction: float = 0.2) -> List[int]:
    num_manipulated = num_intensity - 1
    num_keep = max(1, math.ceil(fraction * num_manipulated))
    return list(range(1, 1 + num_keep))


def auc_from_hamming(
    positive_dist: Sequence[int],
    negative_dist: Sequence[int],
) -> Tuple[float, np.ndarray, np.ndarray, float, float]:
    positive_arr = np.asarray(positive_dist, dtype=np.float64)
    negative_arr = np.asarray(negative_dist, dtype=np.float64)

    if positive_arr.size == 0 or negative_arr.size == 0:
        raise ValueError("Both positive and negative distance lists must be non-empty.")

    min_threshold = int(min(positive_arr.min(), negative_arr.min())) - 1
    max_threshold = int(max(positive_arr.max(), negative_arr.max())) + 1
    thresholds = np.arange(min_threshold, max_threshold + 1, dtype=np.float64)

    tpr = np.array([(positive_arr <= threshold).mean() for threshold in thresholds], dtype=np.float64)
    fpr = np.array([(negative_arr <= threshold).mean() for threshold in thresholds], dtype=np.float64)
    auc = float(np.trapz(tpr, fpr))

    fnr = 1.0 - tpr
    eer_index = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_index] + fnr[eer_index]) / 2.0)
    eer_threshold = float(thresholds[eer_index])

    return auc, fpr, tpr, eer, eer_threshold


def evaluate_digests_for_eer(
    digests_by_manip: Dict[str, List[List[np.ndarray]]],
    *,
    seed: int = 0,
    fraction: float = 0.2,
) -> Dict[str, object]:
    manip_names = tuple(digests_by_manip.keys())
    image_count = len(next(iter(digests_by_manip.values())))

    if image_count < 2:
        raise ValueError("Need at least two images to compute negative pairs.")

    rng = random.Random(seed)
    positive_dist: List[int] = []
    negative_dist: List[int] = []

    for img_i in range(image_count):
        for manip_name in manip_names:
            rows = digests_by_manip[manip_name][img_i]
            ref_digest = rows[0]
            selected_intensities = get_smallest_intensities(len(rows), fraction=fraction)

            for intensity_idx in selected_intensities:
                pos_digest = rows[intensity_idx]
                positive_dist.append(hamming_distance(ref_digest, pos_digest))

                neg_i = randint_excluding(rng, 0, image_count, img_i)
                neg_manip = rng.choice(manip_names)
                neg_rows = digests_by_manip[neg_manip][neg_i]
                neg_intensity = rng.randrange(0, len(neg_rows))
                neg_digest = neg_rows[neg_intensity]
                negative_dist.append(hamming_distance(ref_digest, neg_digest))

    auc, fpr, tpr, eer, eer_threshold = auc_from_hamming(positive_dist, negative_dist)

    if float(eer_threshold).is_integer():
        eer_threshold = int(eer_threshold)

    return {
        "combo": manip_names,
        "positive_dist": positive_dist,
        "negative_dist": negative_dist,
        "positive_samples": len(positive_dist),
        "negative_samples": len(negative_dist),
        "auc": auc,
        "fpr": fpr,
        "tpr": tpr,
        "eer": eer,
        "eer_threshold": eer_threshold,
    }


def evaluate_saved_redistribution(
    matrix_path: str,
    *,
    img_dir: str = DEFAULT_IMAGE_DIR,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    key: str = DEFAULT_KEY,
    drop_dc: bool = True,
    device: Optional[str] = None,
    seed: int = 0,
    image_limit: Optional[int] = None,
    fraction: float = 0.2,
) -> Dict[str, object]:
    if not os.path.isfile(matrix_path):
        raise FileNotFoundError(f"Redistribution matrix not found: {matrix_path}")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    image_paths = list_image_paths(img_dir)
    if image_limit is not None:
        image_paths = image_paths[:image_limit]
    if len(image_paths) < 2:
        raise ValueError(f"Need at least two images in {img_dir} to evaluate EER.")

    hasher = PDQ(
        img_size,
        redistribute=True,
        key=key,
        drop_DC=drop_dc,
        Q_path=matrix_path,
        device=device,
    )

    manipulations = build_manipulations(np.random.default_rng(seed))
    digests_by_manip = compute_manipulation_digests(hasher, image_paths, manipulations)
    metrics = evaluate_digests_for_eer(digests_by_manip, seed=seed, fraction=fraction)

    metrics.update(
        {
            "matrix_path": matrix_path,
            "img_dir": img_dir,
            "img_size": img_size,
            "num_images": len(image_paths),
        }
    )
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved PDQ redistribution matrix and compute AUC/EER in memory."
    )
    parser.add_argument(
        "--matrix_path",
        required=True,
        help="Path to the saved redistribution .npy file.",
    )
    parser.add_argument(
        "--img_dir",
        default=DEFAULT_IMAGE_DIR,
        help="Directory containing evaluation images.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional runtime device passed to PDQ.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used for noise generation and negative-pair sampling.",
    )
    parser.add_argument(
        "--image_limit",
        type=int,
        default=None,
        help="Optional cap on the number of sorted images used for evaluation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    results = evaluate_saved_redistribution(
        args.matrix_path,
        img_dir=args.img_dir,
        device=args.device,
        seed=args.seed,
        image_limit=args.image_limit,
    )

    print(f"Matrix: {results['matrix_path']}")
    print(f"Images: {results['num_images']}")
    print(f"Positive pairs: {results['positive_samples']}")
    print(f"Negative pairs: {results['negative_samples']}")
    print(f"AUC: {results['auc']:.6f}")
    print(f"EER: {results['eer']:.6f}")
    print(f"Threshold at EER: {results['eer_threshold']}")


if __name__ == "__main__":
    main()
