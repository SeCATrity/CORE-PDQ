import argparse
import csv
import os
from typing import Optional

import numpy as np
from PIL import Image


DEFAULT_IMAGE_DIR = "../../diffusion/dataset_COCO/imagenet_val/"
DEFAULT_IMG_SIZE = (256, 256)
DEFAULT_THRESHOLDS = {"phash": 24, "rdphash": 20, "pdq": 90, "rdpdq": 88}
DEFAULT_Q_PATHS = {
    "rdphash": "hashes/CORE-PHash/pHash_redistribution.npy",
    "rdpdq": "hashes/CORE-PHash/PDQ_redistribution.npy",
}
SCHEME_ORDER = ["phash", "rdphash", "pdq", "rdpdq"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure RQ1 evasion or collision bounds for classical hashes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--bound_type",
        choices=["evasion", "collision"],
        required=True,
        help="Which bound to measure.",
    )
    parser.add_argument(
        "--image_dir",
        default=DEFAULT_IMAGE_DIR,
        help="Directory containing evaluation images.",
    )
    parser.add_argument(
        "--output_csv",
        default=None,
        help="Output CSV path. Defaults to results/<bound_type>_bounds.csv.",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Optional cap on the number of images after sorting.",
    )
    parser.add_argument(
        "--rdpdq_threshold",
        type=int,
        default=None,
        help="Optional threshold override for the redistributed PDQ scheme.",
    )
    parser.add_argument(
        "--rdpdq_q_path",
        default=None,
        help="Optional redistribution .npy path override for the redistributed PDQ scheme.",
    )
    return parser.parse_args()


def resolve_output_csv(bound_type: str, output_csv: Optional[str]) -> str:
    if output_csv is None:
        resolved = os.path.join("results", f"{bound_type}_bounds.csv")
    else:
        resolved = output_csv

    resolved = os.path.abspath(resolved)
    output_dir = os.path.dirname(resolved)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    return resolved


def spectral_norm(matrix) -> float:
    import scipy.sparse.linalg as spla

    singular_values = spla.svds(matrix, k=1, return_singular_vectors=False)
    return float(singular_values[0])


def resolve_thresholds(rdpdq_threshold: Optional[int] = None):
    thresholds = dict(DEFAULT_THRESHOLDS)
    if rdpdq_threshold is not None:
        thresholds["rdpdq"] = int(rdpdq_threshold)
    return thresholds


def resolve_q_paths(rdpdq_q_path: Optional[str] = None):
    q_paths = dict(DEFAULT_Q_PATHS)
    if rdpdq_q_path is not None:
        q_paths["rdpdq"] = rdpdq_q_path
    return q_paths


def build_schemes(img_size, q_paths):
    from hash_wrapper import PDQ, pHash

    phash = pHash(img_size, redistribute=False, key=" ", drop_DC=False, Q_path=None)
    rdphash = pHash(
        img_size,
        redistribute=True,
        key=" ",
        drop_DC=True,
        Q_path=DEFAULT_Q_PATHS["rdphash"],
    )

    pdq = PDQ(img_size, redistribute=False, key=" ", drop_DC=False, Q_path=None)
    rdpdq = PDQ(
        img_size,
        redistribute=True,
        key=" ",
        drop_DC=True,
        Q_path=q_paths["rdpdq"],
    )

    return {
        "phash": (phash, spectral_norm(phash.P)),
        "rdphash": (rdphash, spectral_norm(rdphash.P)),
        "pdq": (pdq, spectral_norm(pdq.P)),
        "rdpdq": (rdpdq, spectral_norm(rdpdq.P)),
    }


def list_eval_images(image_dir: str, max_images=None):
    eval_images = [name for name in os.listdir(image_dir) if not name.startswith(".")]
    eval_images.sort()
    if max_images is not None:
        eval_images = eval_images[:max_images]
    return eval_images


def load_resized_rgb_images(image_dir: str, image_names, img_size):
    images = {}
    for img_name in image_names:
        img_path = os.path.join(image_dir, img_name)
        try:
            # Intentionally resize first so every bound is computed for the same
            # fixed hash pipeline and runtime stays predictable.
            img = Image.open(img_path).convert("RGB").resize(img_size)
            images[img_name] = np.array(img)
        except Exception as exc:
            print(f"Skipping {img_name}: {exc}")
    return images


def precompute_hash_outputs(images, schemes):
    outputs = {}
    for img_name, img_arr in images.items():
        scheme_outputs = {}
        for scheme_name, (evaluator, _p_norm) in schemes.items():
            processed_img = evaluator.downsample(img_arr, use_matrix=False)
            digest, coefficients = evaluator.compute_digest(processed_img, use_matrix=False)
            scheme_outputs[scheme_name] = (
                np.asarray(digest).reshape(-1),
                np.asarray(coefficients).reshape(-1),
            )
        outputs[img_name] = scheme_outputs
    return outputs


def differing_indices(arr1, arr2):
    arr1 = np.asarray(arr1)
    arr2 = np.asarray(arr2)
    if arr1.shape != arr2.shape:
        raise ValueError("Arrays must have the same shape")
    return np.where(arr1 != arr2)[0]


def evasion_bound_from_coefficients(coefficients, threshold, p_norm):
    thresh = np.median(coefficients)
    margins = np.sort(np.abs(coefficients - thresh))

    # Matching is defined as Hamming distance <= threshold. Starting from
    # distance 0, evasion requires threshold + 1 flips, which is zero-based
    # index `threshold` in the sorted margin array.
    if threshold >= len(margins):
        raise ValueError(
            f"Threshold {threshold} exceeds the available digest length {len(margins)}."
        )
    return float(margins[threshold] / (2 * p_norm))


def collision_bound_from_coefficients(src_digest, tar_digest, src_coefficients, threshold, p_norm):
    different_bits = differing_indices(src_digest, tar_digest)

    if len(different_bits) <= threshold:
        return 0.0

    num_bits_to_flip = len(different_bits) - threshold

    src_thresh = np.median(src_coefficients)
    src_margins = np.abs(src_coefficients - src_thresh)
    src_margins_to_flip = np.sort(src_margins[different_bits])
    return float(src_margins_to_flip[num_bits_to_flip - 1] / (2 * p_norm))


def report_bound(scheme_name: str, bound: float) -> float:
    return float(bound)


def write_evasion_bounds(writer, image_names, outputs, schemes, thresholds):
    writer.writerow(["Image"] + SCHEME_ORDER)

    for img_name in image_names:
        if img_name not in outputs:
            continue

        row = [img_name]
        for scheme_name in SCHEME_ORDER:
            _digest, coefficients = outputs[img_name][scheme_name]
            _evaluator, p_norm = schemes[scheme_name]
            bound = evasion_bound_from_coefficients(
                coefficients=coefficients,
                threshold=thresholds[scheme_name],
                p_norm=p_norm,
            )
            row.append(report_bound(scheme_name, bound))

        writer.writerow(row)
        print("Saved:", img_name)


def write_collision_bounds(writer, image_names, outputs, schemes, thresholds):
    writer.writerow(["source image", "target image"] + SCHEME_ORDER)

    processed = set()
    for source_img in image_names:
        if source_img not in outputs:
            continue

        processed.add(source_img)

        for target_img in image_names:
            if target_img in processed or target_img not in outputs:
                continue

            row_forward = [source_img, target_img]
            row_backward = [target_img, source_img]

            for scheme_name in SCHEME_ORDER:
                src_digest, src_coefficients = outputs[source_img][scheme_name]
                tar_digest, tar_coefficients = outputs[target_img][scheme_name]
                _evaluator, p_norm = schemes[scheme_name]
                threshold = thresholds[scheme_name]

                row_forward.append(
                    report_bound(
                        scheme_name,
                        collision_bound_from_coefficients(
                        src_digest=src_digest,
                        tar_digest=tar_digest,
                        src_coefficients=src_coefficients,
                        threshold=threshold,
                        p_norm=p_norm,
                        ),
                    )
                )
                row_backward.append(
                    report_bound(
                        scheme_name,
                        collision_bound_from_coefficients(
                        src_digest=tar_digest,
                        tar_digest=src_digest,
                        src_coefficients=tar_coefficients,
                        threshold=threshold,
                        p_norm=p_norm,
                        ),
                    )
                )

            writer.writerow(row_forward)
            writer.writerow(row_backward)
            print("Saved:", source_img, target_img)


def main():
    args = parse_args()
    image_dir = os.path.abspath(args.image_dir)
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    if args.rdpdq_q_path is not None and not os.path.isfile(args.rdpdq_q_path):
        raise FileNotFoundError(f"Redistributed PDQ matrix not found: {args.rdpdq_q_path}")

    output_csv = resolve_output_csv(args.bound_type, args.output_csv)
    thresholds = resolve_thresholds(args.rdpdq_threshold)
    q_paths = resolve_q_paths(args.rdpdq_q_path)
    schemes = build_schemes(DEFAULT_IMG_SIZE, q_paths)

    image_names = list_eval_images(image_dir, max_images=args.max_images)
    images = load_resized_rgb_images(image_dir, image_names, DEFAULT_IMG_SIZE)

    if not images:
        raise ValueError(f"No valid images could be loaded from {image_dir}")

    outputs = precompute_hash_outputs(images, schemes)
    valid_image_names = [name for name in image_names if name in outputs]

    with open(output_csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        if args.bound_type == "evasion":
            write_evasion_bounds(writer, valid_image_names, outputs, schemes, thresholds)
        else:
            write_collision_bounds(writer, valid_image_names, outputs, schemes, thresholds)

    print(f"Saved {args.bound_type} bounds to {output_csv}")


if __name__ == "__main__":
    main()
