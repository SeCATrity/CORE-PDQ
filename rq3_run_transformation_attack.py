import os
import csv
import argparse
import tempfile

import numpy as np
from PIL import Image

from hash_wrapper import UnifiedHashWrapper
from deep_hash_wrapper import compute_hash
from attack_utils.transformations import *


DCCP_Q_PATH = {
    "corepdq": "../grid_search_results_v1/PDQ_512_1000_noDC_imagenet/global_best_R.npy",
    "corephash": "../grid_search_results_v1/pHash_512_1000_noDC_imagenet/global_best_R.npy",
    "pdq": None,
    "phash": None,
    "certphash": None,
}


def list_image_paths(img_dir):
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    paths = []
    for name in os.listdir(img_dir):
        if name.startswith("."):
            continue
        full_path = os.path.join(img_dir, name)
        if not os.path.isfile(full_path):
            continue
        ext = os.path.splitext(name)[1].lower()
        if ext in valid_exts:
            paths.append(full_path)
    return sorted(paths)


def to_binary_digest_array(digest):
    """
    Convert digest to a 1D numpy array of 0/1 integers.
    """
    digest = np.asarray(digest).astype(np.int32).flatten()
    return digest


def hamming_distance(d1, d2):
    d1 = to_binary_digest_array(d1)
    d2 = to_binary_digest_array(d2)
    if d1.shape != d2.shape:
        raise ValueError(f"Digest shape mismatch: {d1.shape} vs {d2.shape}")
    return int(np.sum(d1 != d2))


def get_manipulations():
    manipulations = []

    manipulations.append(("jpeg", compress_image, list(range(100, 0, -10))))
    manipulations.append(("brightness", adjust_brightness, list(np.arange(1, 2, 0.2))))
    manipulations.append(("contrast", adjust_contrast, list(np.arange(1, 2, 0.2))))
    manipulations.append(("noise", add_gaussian_noise, list(range(0, 100, 10))))
    manipulations.append(("gaus_blur", apply_gaussian_blur, list(np.arange(1, 2, 0.2))))
    manipulations.append(("rotate", rotate, list(range(0, 50, 5))))
    manipulations.append(("crop", center_crop, list(np.arange(1, 0, -0.1))))

    return manipulations


def build_hash_function(hash_type):
    """
    Return a callable that takes a PIL image and returns a digest.
    If hash_type contains 'phash', 'pdq', or 'certphash', use UnifiedHashWrapper.
    Otherwise, use compute_hash.
    """
    hash_type_lower = hash_type.lower()

    if any(x in hash_type_lower for x in ["phash", "pdq", "certphash"]):
        if any(x in hash_type_lower for x in ["phash", "pdq"]) and hash_type_lower != "certphash":
            mode = "core" if hash_type_lower.startswith("core") else "basic"
            method = hash_type_lower[4:] if hash_type_lower.startswith("core") else hash_type_lower
            wrapper = UnifiedHashWrapper(
                method=method,
                mode=mode,
                Q_path=DCCP_Q_PATH[hash_type_lower],
            )
        else:
            wrapper = UnifiedHashWrapper(
                method=hash_type_lower,
                Q_path=DCCP_Q_PATH[hash_type_lower],
            )

        def get_digest(pil_img):
            img_array = np.array(pil_img)
            digest, _ = wrapper.get_hash(img_array)
            return to_binary_digest_array(digest)

        return get_digest

    else:
        def get_digest(pil_img):
            with tempfile.NamedTemporaryFile(suffix=".JPEG", delete=True) as tmp:
                pil_img.save(tmp.name)
                digest, _ = compute_hash(tmp.name, hash_type)
            return to_binary_digest_array(digest)

        return get_digest


def build_reference_database(reference_paths, get_digest):
    """
    Compute and store digests for all reference images.
    Returns a list of tuples: (image_path, digest_array)
    """
    database = []
    total = len(reference_paths)

    for idx, path in enumerate(reference_paths, start=1):
        print(f"[Reference] Processing {idx}/{total}: {path}")
        img = Image.open(path).convert("RGB")
        digest = get_digest(img)
        database.append((path, digest))

    return database


def find_min_hamming_distance(query_digest, reference_database):
    """
    Return the minimum Hamming distance and the closest reference image path.
    """
    min_dist = None
    closest_ref_path = None

    for ref_path, ref_digest in reference_database:
        dist = hamming_distance(query_digest, ref_digest)
        if min_dist is None or dist < min_dist:
            min_dist = dist
            closest_ref_path = ref_path

    return min_dist, closest_ref_path


def evaluate_neutral_set(test_paths, reference_database, get_digest, csv_writer):
    """
    For neutral images, do not apply manipulations.
    Just hash the original image once and match to the reference database.
    """
    total = len(test_paths)

    for idx, path in enumerate(test_paths, start=1):
        print(f"[neutral] Processing {idx}/{total}: {path}")
        img = Image.open(path).convert("RGB")
        digest = get_digest(img)
        min_dist, closest_ref_path = find_min_hamming_distance(digest, reference_database)

        csv_writer.writerow({
            "image_path": path,
            "class": "neutral",
            "manipulation_type": "none",
            "manipulation_intensity": "none",
            "min_hamming_distance": min_dist,
            "closest_reference_image_path": closest_ref_path,
        })


def evaluate_nsfw_set(test_paths, reference_database, get_digest, csv_writer):
    """
    For NSFW images, apply manipulations and evaluate every processed version.
    """
    manipulations = get_manipulations()
    total = len(test_paths)

    for idx, path in enumerate(test_paths, start=1):
        print(f"[nsfw] Processing {idx}/{total}: {path}")
        img = Image.open(path).convert("RGB")

        for manip_type, manip, intensities in manipulations:
            for intense in intensities:
                processed_img = manip(img, intense)
                digest = get_digest(processed_img)
                min_dist, closest_ref_path = find_min_hamming_distance(digest, reference_database)

                csv_writer.writerow({
                    "image_path": path,
                    "class": "nsfw",
                    "manipulation_type": manip_type,
                    "manipulation_intensity": round(float(intense), 4),
                    "min_hamming_distance": min_dist,
                    "closest_reference_image_path": closest_ref_path,
                })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate neutral/or manipulated NSFW images against a reference hash database."
    )
    parser.add_argument(
        "--hash_type",
        type=str,
        required=True,
        help="Hash type to use, e.g. pdq, phash, certphash, corepdq, corephash, hybridhash",
    )
    parser.add_argument(
        "--reference_dir",
        type=str,
        required=True,
        help="Directory containing reference images used to build the database",
    )
    parser.add_argument(
        "--nsfw_dir",
        type=str,
        required=True,
        help="Directory containing NSFW test images",
    )
    parser.add_argument(
        "--neutral_dir",
        type=str,
        required=True,
        help="Directory containing neutral test images",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="eval_results",
        help="Directory to save output CSV files",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    reference_paths = list_image_paths(args.reference_dir)
    nsfw_paths = list_image_paths(args.nsfw_dir)
    neutral_paths = list_image_paths(args.neutral_dir)

    if len(reference_paths) == 0:
        raise ValueError(f"No valid images found in reference_dir: {args.reference_dir}")
    if len(nsfw_paths) == 0:
        print(f"Warning: No valid images found in nsfw_dir: {args.nsfw_dir}")
    if len(neutral_paths) == 0:
        print(f"Warning: No valid images found in neutral_dir: {args.neutral_dir}")

    get_digest = build_hash_function(args.hash_type)

    print("Building reference hash database...")
    reference_database = build_reference_database(reference_paths, get_digest)
    print(f"Built reference database with {len(reference_database)} images.")

    output_file = os.path.join(args.output_dir, f"{args.hash_type}_min_hamming_eval.csv")

    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "class",
                "manipulation_type",
                "manipulation_intensity",
                "min_hamming_distance",
                "closest_reference_image_path",
            ],
        )
        writer.writeheader()

        evaluate_neutral_set(
            test_paths=neutral_paths,
            reference_database=reference_database,
            get_digest=get_digest,
            csv_writer=writer,
        )

        evaluate_nsfw_set(
            test_paths=nsfw_paths,
            reference_database=reference_database,
            get_digest=get_digest,
            csv_writer=writer,
        )

    print(f"Saved results to: {output_file}")