import os
import csv
import argparse
import tempfile

import numpy as np
from PIL import Image

from hash_wrapper import UnifiedHashWrapper
from deep_hash_wrapper import compute_hash
from transformations import *


DCCP_Q_PATH = {
    "corepdq": "hashes/CORE-PDQ/PDQ_redistribution.npy",
    "pdq": None,
    "certphash_pdq": "CertPhash/train_verify/saved_models/certphash_pdq.pth",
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
    digest = np.asarray(digest).astype(np.int32).flatten()
    return digest


def hamming_distance(d1, d2):
    d1 = to_binary_digest_array(d1)
    d2 = to_binary_digest_array(d2)
    if d1.shape != d2.shape:
        raise ValueError(f"Digest shape mismatch: {d1.shape} vs {d2.shape}")
    return int(np.sum(d1 != d2))


def photodna_l1_distance(d1, d2):
    d1 = to_binary_digest_array(d1)
    d2 = to_binary_digest_array(d2)
    if d1.shape != d2.shape:
        raise ValueError(f"Digest shape mismatch: {d1.shape} vs {d2.shape}")
    if d1.size % 8 != 0:
        raise ValueError(f"PhotoDNA bit digest length must be divisible by 8, got {d1.size}")
    if not np.all((d1 == 0) | (d1 == 1)) or not np.all((d2 == 0) | (d2 == 1)):
        raise ValueError("PhotoDNA digest must contain only unpacked binary values")

    values1 = np.packbits(d1.astype(np.uint8)).astype(np.int32)
    values2 = np.packbits(d2.astype(np.uint8)).astype(np.int32)
    return int(np.abs(values1 - values2).sum())


def build_distance_function(hash_type):
    if hash_type.lower() == "certphash_photodna":
        return photodna_l1_distance
    return hamming_distance


def get_manipulations():
    manipulations = []

    manipulations.append(("jpeg", compress_image, list(range(100, 0, -10))))
    manipulations.append(("brightness", adjust_brightness, list(np.arange(1, 2, 0.2))))
    manipulations.append(("contrast", adjust_contrast, list(np.arange(1, 2, 0.2))))
    manipulations.append(("noise", add_gaussian_noise, list(range(0, 50, 10))))
    manipulations.append(("gaus_blur", apply_gaussian_blur, list(np.arange(1, 2, 0.2))))
    manipulations.append(("rotate", rotate, list(range(0, 6, 1))))
    manipulations.append(("crop", center_crop, list(np.arange(1, 0.8, -0.05))))

    return manipulations


def build_hash_function(hash_type):
    hash_type_lower = hash_type.lower()

    if any(x in hash_type_lower for x in ["phash", "pdq", "certphash"]):
        if any(x in hash_type_lower for x in ["phash", "pdq"]) and hash_type_lower != "certphash":
            mode = "core" if hash_type_lower.startswith("core") else "basic"
            method = hash_type_lower[4:] if hash_type_lower.startswith("core") else hash_type_lower
            wrapper = UnifiedHashWrapper(
                method=method,
                mode=mode,
                Q_path=DCCP_Q_PATH[hash_type_lower]
            )
        else:
            wrapper = UnifiedHashWrapper(
                method=hash_type_lower,
                Q_path=DCCP_Q_PATH[hash_type_lower]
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
    database = []
    total = len(reference_paths)

    for idx, path in enumerate(reference_paths, start=1):
        print(f"[Reference] Processing {idx}/{total}: {path}")
        img = Image.open(path).convert("RGB")
        digest = get_digest(img)
        database.append((path, digest))

    return database


def find_min_hamming_distance(query_digest, reference_database, distance_fn=hamming_distance):
    min_dist = None
    closest_ref_path = None

    for ref_path, ref_digest in reference_database:
        dist = distance_fn(query_digest, ref_digest)
        if min_dist is None or dist < min_dist:
            min_dist = dist
            closest_ref_path = ref_path

    return min_dist, closest_ref_path


def find_min_hamming_distance_to_digest_set(
    query_digest,
    candidate_digests,
    distance_fn=hamming_distance,
):
    min_dist = None

    for candidate_digest in candidate_digests:
        dist = distance_fn(query_digest, candidate_digest)
        if min_dist is None or dist < min_dist:
            min_dist = dist

    return min_dist


def evaluate_query_set(query_paths, reference_database, get_digest, csv_writer, distance_fn=hamming_distance):
    manipulations = get_manipulations()
    total = len(query_paths)
    reference_digests = [ref_digest for _, ref_digest in reference_database]

    for idx, path in enumerate(query_paths, start=1):
        print(f"[query] Processing {idx}/{total}: {path}")
        img = Image.open(path).convert("RGB")
        clean_digest = get_digest(img)
        negative_dist, negative_ref_path = find_min_hamming_distance(
            clean_digest,
            reference_database,
            distance_fn=distance_fn,
        )

        for manip_type, manip, intensities in manipulations:
            for intense in intensities:
                processed_img = manip(img, intense)
                processed_digest = get_digest(processed_img)
                positive_dist = find_min_hamming_distance_to_digest_set(
                    clean_digest,
                    reference_digests + [processed_digest],
                    distance_fn=distance_fn,
                )

                csv_writer.writerow({
                    "image_path": path,
                    "manipulation_type": manip_type,
                    "manipulation_intensity": round(float(intense), 4),
                    "positive_distance": positive_dist,
                    "negative_distance": negative_dist,
                    "negative_reference_image_path": negative_ref_path,
                })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate clean and transformed query images against a reference hash database."
    )
    parser.add_argument(
        "--hash_type",
        type=str,
        required=True,
        help=(
            "Hash type to use, e.g. pdq, phash, certphash, "
            "certphash_photodna, corepdq, corephash, hybridhash"
        ),
    )
    parser.add_argument(
        "--reference_dir",
        type=str,
        required=True,
        help="Directory containing reference images used to build the database",
    )
    parser.add_argument(
        "--query_dir",
        type=str,
        required=True,
        help="Directory containing query images",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/RQ3/transformation",
        help="Directory to save output CSV files",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    reference_paths = list_image_paths(args.reference_dir)
    query_paths = list_image_paths(args.query_dir)[:100]

    if len(reference_paths) == 0:
        raise ValueError(f"No valid images found in reference_dir: {args.reference_dir}")
    if len(query_paths) == 0:
        raise ValueError(f"No valid images found in query_dir: {args.query_dir}")

    get_digest = build_hash_function(args.hash_type)
    distance_fn = build_distance_function(args.hash_type)

    print("Building reference hash database...")
    reference_database = build_reference_database(reference_paths, get_digest)
    print(f"Built reference database with {len(reference_database)} images.")

    output_file = os.path.join(args.output_dir, f"{args.hash_type}_positive_negative_eval.csv")

    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "manipulation_type",
                "manipulation_intensity",
                "positive_distance",
                "negative_distance",
                "negative_reference_image_path",
            ],
        )
        writer.writeheader()

        evaluate_query_set(
            query_paths=query_paths,
            reference_database=reference_database,
            get_digest=get_digest,
            csv_writer=writer,
            distance_fn=distance_fn,
        )

    print(f"Saved results to: {output_file}")
