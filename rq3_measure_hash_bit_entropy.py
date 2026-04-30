import argparse
import os
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


DCCP_Q_PATH = {
    "corepdq": "hashes/CORE-PHash/PDQ_redistribution.npy",
    "corephash": "hashes/CORE-PHash/pHash_redistribution.npy",
    "pdq": None,
    "phash": None,
    "certphash": None,
}

SUPPORTED_HASH_TYPES = tuple(sorted(DCCP_Q_PATH.keys()))
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure per-bit entropy for a binary classical hash over a dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--hash_type",
        required=True,
        help=f"Hash type to evaluate. Supported: {', '.join(SUPPORTED_HASH_TYPES)}.",
    )
    parser.add_argument(
        "--dataset_dir",
        required=True,
        help="Path to the dataset directory. Images are searched recursively.",
    )
    parser.add_argument(
        "--output_file",
        default=None,
        help="Output txt filename or path. Defaults to results/RQ3/bit_entropy/<hash_type>_bit_entropy.txt.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device passed to the hash wrapper.",
    )
    return parser.parse_args()


def resolve_output_path(hash_type: str, output_file: Optional[str]) -> str:
    if output_file is None:
        resolved = os.path.join("results", "RQ3", "bit_entropy", f"{hash_type}_bit_entropy.txt")
    elif os.path.isabs(output_file):
        resolved = output_file
    elif os.path.dirname(output_file):
        resolved = output_file
    else:
        resolved = os.path.join("results", "RQ3", "bit_entropy", output_file)

    resolved = os.path.abspath(resolved)
    os.makedirs(os.path.dirname(resolved), exist_ok=True)
    return resolved


def list_image_paths(dataset_dir: str) -> List[str]:
    image_paths = []
    for root, _dirs, files in os.walk(dataset_dir):
        for name in files:
            if name.startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in VALID_EXTS:
                image_paths.append(os.path.join(root, name))
    return sorted(image_paths)


def build_classical_wrapper(hash_type: str, device: str):
    from hash_wrapper import UnifiedHashWrapper

    hash_key = str(hash_type).strip().lower()
    if hash_key not in DCCP_Q_PATH:
        supported = ", ".join(SUPPORTED_HASH_TYPES)
        raise ValueError(f"Unsupported hash type '{hash_type}'. Supported: {supported}.")

    if hash_key == "certphash":
        return UnifiedHashWrapper(method="certphash", Q_path=DCCP_Q_PATH[hash_key], device=device)

    mode = "core" if hash_key.startswith("core") else "basic"
    method = hash_key[4:] if hash_key.startswith("core") else hash_key
    return UnifiedHashWrapper(
        method=method,
        mode=mode,
        Q_path=DCCP_Q_PATH[hash_key],
        device=device,
    )


def extract_binary_digest(hash_output) -> np.ndarray:
    digest = hash_output[0] if isinstance(hash_output, tuple) else hash_output
    bits = np.asarray(digest).reshape(-1)

    if bits.dtype == np.bool_:
        return bits.astype(np.uint8)

    if np.issubdtype(bits.dtype, np.integer):
        uniques = set(np.unique(bits).tolist())
        if uniques.issubset({0, 1}):
            return bits.astype(np.uint8)

    raise ValueError(
        f"Expected a binary digest with values in {{0,1}}, got dtype={bits.dtype} "
        f"and unique values={np.unique(bits)}"
    )


def compute_dataset_bit_matrix(image_paths: List[str], wrapper) -> Tuple[np.ndarray, List[str]]:
    bit_vectors = []
    skipped = []

    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                rgb = np.asarray(image.convert("RGB"))
            hash_output = wrapper.get_hash(rgb)
            bits = extract_binary_digest(hash_output)
            bit_vectors.append(bits)
        except Exception as exc:
            skipped.append(f"{image_path}: {exc}")

    if not bit_vectors:
        raise ValueError("No valid binary digests were computed from the dataset.")

    bit_lengths = {vec.shape[0] for vec in bit_vectors}
    if len(bit_lengths) != 1:
        raise ValueError(f"Inconsistent digest lengths encountered: {sorted(bit_lengths)}")

    return np.stack(bit_vectors, axis=0), skipped


def binary_entropy(prob_ones: np.ndarray) -> np.ndarray:
    prob_ones = np.asarray(prob_ones, dtype=np.float64)
    entropy = np.zeros_like(prob_ones, dtype=np.float64)
    valid = (prob_ones > 0.0) & (prob_ones < 1.0)
    p = prob_ones[valid]
    entropy[valid] = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    return entropy


def write_entropy_report(
    output_file: str,
    hash_type: str,
    dataset_dir: str,
    bit_matrix: np.ndarray,
    skipped: List[str],
):
    num_images, num_bits = bit_matrix.shape
    prob_ones = bit_matrix.mean(axis=0)
    entropies = binary_entropy(prob_ones)
    avg_entropy = float(entropies.mean())

    with open(output_file, "w", encoding="utf-8") as handle:
        handle.write(",".join(f"{float(entropy):.10f}" for entropy in entropies))
        handle.write("\n")

    return avg_entropy, entropies


def main():
    args = parse_args()
    hash_type = str(args.hash_type).strip().lower()
    dataset_dir = os.path.abspath(args.dataset_dir)

    if hash_type not in DCCP_Q_PATH:
        supported = ", ".join(SUPPORTED_HASH_TYPES)
        raise ValueError(f"Unsupported hash type '{args.hash_type}'. Supported: {supported}.")

    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    output_file = resolve_output_path(hash_type, args.output_file)

    image_paths = list_image_paths(dataset_dir)
    if not image_paths:
        raise ValueError(f"No valid images found under dataset_dir: {dataset_dir}")

    print(f"Found {len(image_paths)} images under {dataset_dir}")
    print(f"Using hash_type={hash_type}")

    wrapper = build_classical_wrapper(hash_type, device=args.device)
    bit_matrix, skipped = compute_dataset_bit_matrix(image_paths, wrapper)
    avg_entropy, entropies = write_entropy_report(
        output_file=output_file,
        hash_type=hash_type,
        dataset_dir=dataset_dir,
        bit_matrix=bit_matrix,
        skipped=skipped,
    )

    print(f"Computed entropy from {bit_matrix.shape[0]} images with {bit_matrix.shape[1]} bits each")
    print(f"Average per-bit entropy: {avg_entropy:.10f}")
    print(f"Min/Max bit entropy: {float(entropies.min()):.10f} / {float(entropies.max()):.10f}")
    if skipped:
        print(f"Skipped {len(skipped)} images. Details were written to {output_file}")
    print(f"Saved report to {output_file}")


if __name__ == "__main__":
    main()
