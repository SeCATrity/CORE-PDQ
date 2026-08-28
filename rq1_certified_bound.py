import argparse
import csv
import os
from typing import Optional

import numpy as np
from PIL import Image
import scipy.sparse as sp


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGE_DIR = os.path.join(REPO_ROOT, "toydataset", "ImageNet_dataset", "imagenet_val")
DEFAULT_IMG_SIZE = (256, 256)
DEFAULT_THRESHOLDS = {"pdq": 90, "corepdq": 88}
DEFAULT_Q_PATHS = {
    "corepdq": "hashes/CORE-PDQ/PDQ_redistribution.npy",
}
SCHEME_ORDER = ["pdq", "corepdq"]
BOUND_NORMS = ("l2", "linf")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure RQ1 evasion or collision bounds for PDQ and CORE-PDQ.",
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
        metavar="DIR",
        help="Evaluation-image directory.",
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


def induced_inf_norm(matrix) -> float:
    if sp.issparse(matrix):
        row_sums = np.asarray(np.abs(matrix).sum(axis=1)).reshape(-1)
    else:
        row_sums = np.sum(np.abs(np.asarray(matrix)), axis=1)
    return float(np.max(row_sums))


def max_pairwise_row_norms(matrix, ord_value) -> np.ndarray:
    rows = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
    rows = np.asarray(rows, dtype=np.float64)

    max_norms = np.empty(rows.shape[0], dtype=np.float64)
    for i, row in enumerate(rows):
        max_norms[i] = np.max(
            np.linalg.norm(rows - row, ord=ord_value, axis=1)
        )
    return max_norms


def build_norm_data(evaluator):
    return {
        "l2": {
            "relative_row_norms": max_pairwise_row_norms(evaluator.W, ord_value=2),
            "p_norm": spectral_norm(evaluator.P),
        },
        "linf": {
            "relative_row_norms": max_pairwise_row_norms(evaluator.W, ord_value=1),
            "p_norm": induced_inf_norm(evaluator.P),
        },
    }


def build_schemes(img_size):
    from hash_wrapper import PDQ

    pdq = PDQ(img_size, redistribute=False, key=" ", drop_DC=False, Q_path=None)
    corepdq = PDQ(
        img_size,
        redistribute=True,
        key=" ",
        drop_DC=True,
        Q_path=DEFAULT_Q_PATHS["corepdq"],
    )

    return {
        "pdq": (pdq, build_norm_data(pdq)),
        "corepdq": (corepdq, build_norm_data(corepdq)),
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
            img = Image.open(img_path).convert("RGB").resize(img_size)
            images[img_name] = np.array(img)
        except Exception as exc:
            print(f"Skipping {img_name}: {exc}")
    return images


def precompute_hash_outputs(images, schemes):
    outputs = {}
    for img_name, img_arr in images.items():
        scheme_outputs = {}
        for scheme_name, (evaluator, _norm_data) in schemes.items():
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


def per_bit_bounds(coefficients, lp_norm, norm_data=None):
    coefficients = np.asarray(coefficients).reshape(-1)
    thresh = np.median(coefficients)
    margins = np.abs(coefficients - thresh)

    if lp_norm not in BOUND_NORMS:
        raise ValueError(f"Unsupported lp norm: {lp_norm}")

    norm_data = dict(norm_data)
    relative_row_norms = np.asarray(
        norm_data["relative_row_norms"], dtype=np.float64
    ).reshape(-1)
    p_norm = float(norm_data["p_norm"])
    if coefficients.shape != relative_row_norms.shape:
        raise ValueError(
            f"Coefficient length {len(coefficients)} does not match row norm "
            f"length {len(relative_row_norms)}."
        )
    if p_norm <= 0:
        raise ValueError("Preprocessing operator norm must be positive.")

    denominator = relative_row_norms * p_norm
    if np.any(denominator <= 0):
        raise ValueError("Relative row norm denominator must be positive.")

    bounds = margins / denominator
    if lp_norm == "linf":
        bounds = 255.0 * bounds
    return bounds


def evasion_bound_from_coefficients(coefficients, threshold, lp_norm, norm_data=None):
    bounds = np.sort(per_bit_bounds(coefficients, lp_norm, norm_data))

    if threshold >= len(bounds):
        raise ValueError(
            f"Threshold {threshold} exceeds the available digest length {len(bounds)}."
        )
    return float(bounds[threshold])


def collision_bound_from_coefficients(
    src_digest,
    tar_digest,
    src_coefficients,
    threshold,
    lp_norm,
    norm_data=None,
):
    different_bits = differing_indices(src_digest, tar_digest)

    if len(different_bits) <= threshold:
        return 0.0

    num_bits_to_flip = len(different_bits) - threshold
    src_bounds = per_bit_bounds(src_coefficients, lp_norm, norm_data)
    src_bounds_to_flip = np.sort(src_bounds[different_bits])
    return float(src_bounds_to_flip[num_bits_to_flip - 1])


def report_bound(scheme_name: str, bound: float) -> float:
    return float(bound)


def scheme_bound_headers():
    headers = []
    for scheme_name in SCHEME_ORDER:
        headers.extend([scheme_name, f"{scheme_name}_linf"])
    return headers


def append_scheme_bounds(row, scheme_name, bound_fn):
    for lp_norm in BOUND_NORMS:
        row.append(report_bound(scheme_name, bound_fn(lp_norm)))


def write_evasion_bounds(writer, image_names, outputs, schemes):
    writer.writerow(["Image"] + scheme_bound_headers())

    for img_name in image_names:
        if img_name not in outputs:
            continue

        row = [os.path.basename(str(img_name))]
        for scheme_name in SCHEME_ORDER:
            _digest, coefficients = outputs[img_name][scheme_name]
            _evaluator, norm_data_by_lp = schemes[scheme_name]

            def bound_fn(lp_norm):
                return evasion_bound_from_coefficients(
                    coefficients=coefficients,
                    threshold=DEFAULT_THRESHOLDS[scheme_name],
                    lp_norm=lp_norm,
                    norm_data=norm_data_by_lp.get(lp_norm),
                )

            append_scheme_bounds(row, scheme_name, bound_fn)

        writer.writerow(row)
        print("Saved:", img_name)


def write_collision_bounds(writer, image_names, outputs, schemes):
    writer.writerow(["source image", "target image"] + scheme_bound_headers())

    processed = set()
    for source_img in image_names:
        if source_img not in outputs:
            continue

        processed.add(source_img)

        for target_img in image_names:
            if target_img in processed or target_img not in outputs:
                continue

            source_name = os.path.basename(str(source_img))
            target_name = os.path.basename(str(target_img))
            row_forward = [source_name, target_name]
            row_backward = [target_name, source_name]

            for scheme_name in SCHEME_ORDER:
                src_digest, src_coefficients = outputs[source_img][scheme_name]
                tar_digest, tar_coefficients = outputs[target_img][scheme_name]
                _evaluator, norm_data_by_lp = schemes[scheme_name]
                threshold = DEFAULT_THRESHOLDS[scheme_name]

                def forward_bound_fn(lp_norm):
                    return collision_bound_from_coefficients(
                        src_digest=src_digest,
                        tar_digest=tar_digest,
                        src_coefficients=src_coefficients,
                        threshold=threshold,
                        lp_norm=lp_norm,
                        norm_data=norm_data_by_lp.get(lp_norm),
                    )

                def backward_bound_fn(lp_norm):
                    return collision_bound_from_coefficients(
                        src_digest=tar_digest,
                        tar_digest=src_digest,
                        src_coefficients=tar_coefficients,
                        threshold=threshold,
                        lp_norm=lp_norm,
                        norm_data=norm_data_by_lp.get(lp_norm),
                    )

                append_scheme_bounds(row_forward, scheme_name, forward_bound_fn)
                append_scheme_bounds(row_backward, scheme_name, backward_bound_fn)

            writer.writerow(row_forward)
            writer.writerow(row_backward)
            print("Saved:", source_img, target_img)


def main():
    args = parse_args()
    image_dir = os.path.abspath(args.image_dir)
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    output_csv = resolve_output_csv(args.bound_type, args.output_csv)
    schemes = build_schemes(DEFAULT_IMG_SIZE)

    image_names = list_eval_images(image_dir, max_images=args.max_images)
    images = load_resized_rgb_images(image_dir, image_names, DEFAULT_IMG_SIZE)

    if not images:
        raise ValueError(f"No valid images could be loaded from {image_dir}")

    outputs = precompute_hash_outputs(images, schemes)
    valid_image_names = [name for name in image_names if name in outputs]

    with open(output_csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        if args.bound_type == "evasion":
            write_evasion_bounds(writer, valid_image_names, outputs, schemes)
        else:
            write_collision_bounds(writer, valid_image_names, outputs, schemes)

    print(f"Saved {args.bound_type} bounds to {output_csv}")


if __name__ == "__main__":
    main()
