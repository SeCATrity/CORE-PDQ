from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image


CLASSICAL_HASH_PATHS = {
    "corepdq": "hashes/CORE-PHash/PDQ_redistribution.npy",
    "pdq": None,
    "certphash_pdq": "hashes/CertPhash/train_verify/saved_models/certphash_pdq.pth",
}
DEEP_HASH_TYPES = {"neuralhash", "kalahash", "dinohash", "hybridhash"}
SUPPORTED_HASH_TYPES = tuple(sorted(set(CLASSICAL_HASH_PATHS) | DEEP_HASH_TYPES))
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SCRIPT_DIR = Path(__file__).resolve().parent
MATCHING_PAIR_CHECKPOINTS = (0, 250_000, 500_000, 750_000, 1_000_000)


def estimate_effective_length(num_hashes: int, num_colliding: int) -> float:
    _validate_counts(num_hashes, num_colliding)
    if num_colliding == 0:
        return math.inf
    if num_colliding == num_hashes:
        return 0.0

    log_survival = math.log1p(-num_colliding / num_hashes) / (num_hashes - 1)
    single_match_probability = -math.expm1(log_survival)
    return -math.log2(single_match_probability)


def expected_colliding_hashes(num_hashes: int, effective_length: float) -> float:

    if num_hashes < 2:
        raise ValueError(f"num_hashes must be at least 2, got {num_hashes}")
    if math.isnan(effective_length) or effective_length < 0:
        raise ValueError("effective_length must be non-negative")
    if math.isinf(effective_length):
        return 0.0
    if effective_length == 0:
        return float(num_hashes)

    single_match_probability = 2.0 ** (-effective_length)
    log_no_match = math.log1p(-single_match_probability)
    return -num_hashes * math.expm1((num_hashes - 1) * log_no_match)


def _validate_counts(num_hashes: int, num_colliding: int) -> None:
    if isinstance(num_hashes, bool) or not isinstance(num_hashes, int):
        raise TypeError("num_hashes must be an integer")
    if isinstance(num_colliding, bool) or not isinstance(num_colliding, int):
        raise TypeError("num_colliding must be an integer")
    if num_hashes < 2:
        raise ValueError(f"num_hashes must be at least 2, got {num_hashes}")
    if not 0 <= num_colliding <= num_hashes:
        raise ValueError(
            f"num_colliding must lie in [0, {num_hashes}], got {num_colliding}"
        )
    if num_colliding == 1:
        raise ValueError(
            "num_colliding cannot be 1: a collision necessarily involves at least two observations"
        )


def list_image_paths(data_dirs: Sequence[str]) -> list[str]:

    paths: set[str] = set()
    for data_dir in data_dirs:
        for root, dirs, files in os.walk(data_dir):
            dirs[:] = [dirname for dirname in dirs if not dirname.startswith(".")]
            for filename in files:
                if filename.startswith("."):
                    continue
                if Path(filename).suffix.lower() in VALID_EXTENSIONS:
                    paths.add(os.path.realpath(os.path.join(root, filename)))
    return sorted(paths)


def load_excluded_paths(
    manifest_path: Optional[str], data_dirs: Sequence[str]
) -> set[str]:

    if manifest_path is None:
        return set()

    manifest = Path(manifest_path).resolve()
    excluded: set[str] = set()
    with manifest.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line)
            if path.is_absolute():
                excluded.add(str(path.resolve()))
            else:
                for data_dir in data_dirs:
                    excluded.add(str((Path(data_dir) / path).resolve()))
    return excluded


def build_classical_wrapper(hash_type: str, device: str):
    script_dir = str(SCRIPT_DIR)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from hash_wrapper import UnifiedHashWrapper

    q_path = CLASSICAL_HASH_PATHS[hash_type]
    if q_path is not None:
        q_path = str(SCRIPT_DIR / q_path)
    if hash_type.startswith("certphash"):
        return UnifiedHashWrapper(method=hash_type, Q_path=q_path, device=device)

    mode = "core" if hash_type.startswith("core") else "basic"
    method = hash_type[4:] if hash_type.startswith("core") else hash_type
    return UnifiedHashWrapper(method=method, mode=mode, Q_path=q_path, device=device)


def _bytes_to_bits(value: Any) -> Optional[np.ndarray]:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return np.unpackbits(np.frombuffer(value, dtype=np.uint8)).astype(np.uint8)
    array = np.asarray(value)
    if array.dtype.kind in {"S", "V"}:
        return np.unpackbits(np.frombuffer(array.tobytes(), dtype=np.uint8)).astype(np.uint8)
    return None


def extract_digest(hash_output: Any, hash_type: str) -> np.ndarray:
    digest = hash_output[0] if isinstance(hash_output, tuple) else hash_output
    if hash_type == "certphash_photodna":
        values = np.asarray(digest, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(values)):
            raise ValueError("PhotoDNA digest contains non-finite values")
        if np.any(values < 0) or not np.array_equal(values, np.round(values)):
            raise ValueError(
                "Expected rounded, nonnegative CertPHash-PhotoDNA components"
            )
        return values

    byte_bits = _bytes_to_bits(digest)
    if byte_bits is not None:
        return byte_bits

    bits = np.asarray(digest).reshape(-1)
    if bits.dtype == np.bool_:
        return bits.astype(np.uint8)
    if np.issubdtype(bits.dtype, np.integer):
        unique_values = set(np.unique(bits).tolist())
        if unique_values.issubset({0, 1}):
            return bits.astype(np.uint8)
        if hash_type.startswith("certphash") and bits.dtype == np.uint8:
            return np.unpackbits(bits).astype(np.uint8)

    raise ValueError(
        "Expected a binary or byte digest; "
        f"got dtype={bits.dtype} and values={np.unique(bits).tolist()}"
    )


def extract_binary_digest(hash_output: Any, hash_type: str) -> np.ndarray:

    return extract_digest(hash_output, hash_type)


def digest_key(digest: np.ndarray, hash_type: str = "pdq") -> tuple[int, bytes]:

    if hash_type == "certphash_photodna":
        normalized = np.asarray(digest, dtype=np.float32).reshape(-1)
        return int(normalized.size), normalized.tobytes()

    normalized = np.asarray(digest, dtype=np.uint8).reshape(-1)
    if not set(np.unique(normalized).tolist()).issubset({0, 1}):
        raise ValueError("Digest contains values other than 0 and 1")
    return int(normalized.size), np.packbits(normalized).tobytes()


def compute_collision_buckets(
    image_paths: Sequence[str], hash_type: str, device: str
) -> tuple[dict[tuple[int, bytes], list[str]], list[str], Optional[int]]:
    buckets: dict[tuple[int, bytes], list[str]] = defaultdict(list)
    skipped: list[str] = []
    digest_length: Optional[int] = None

    wrapper = None
    if hash_type in CLASSICAL_HASH_PATHS:
        wrapper = build_classical_wrapper(hash_type, device)

    for index, image_path in enumerate(image_paths, start=1):
        try:
            if wrapper is not None:
                with Image.open(image_path) as image:
                    rgb = np.asarray(image.convert("RGB"))
                if hash_type == "certphash_photodna":
                    import torch

                    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
                    tensor = torch.nn.functional.interpolate(
                        tensor.unsqueeze(0),
                        size=(64, 64),
                        mode="bilinear",
                        align_corners=False,
                    ).to(wrapper.engine.device)
                    with torch.inference_mode():
                        raw_digest = torch.relu(
                            torch.round(wrapper.engine.model(tensor))
                        ).squeeze(0).cpu().numpy().astype(np.float32)
                else:
                    raw_digest = wrapper.get_hash(rgb)
            else:
                script_dir = str(SCRIPT_DIR)
                if script_dir not in sys.path:
                    sys.path.insert(0, script_dir)
                from deep_hash_wrapper import compute_hash

                raw_digest = compute_hash(image_path, hash_type=hash_type, device=device)

            digest = extract_digest(raw_digest, hash_type)
            if digest_length is None:
                digest_length = int(digest.size)
            elif digest.size != digest_length:
                raise ValueError(
                    f"digest length {digest.size} differs from expected {digest_length}"
                )
            buckets[digest_key(digest, hash_type)].append(image_path)
        except Exception as exc: 
            skipped.append(f"{image_path}: {exc}")

        if index % 1000 == 0:
            print(f"Hashed {index}/{len(image_paths)} images")

    return dict(buckets), skipped, digest_length


def summarize_buckets(
    buckets: dict[tuple[int, bytes], list[str]]
) -> tuple[int, int, int, list[dict[str, Any]]]:
    collision_groups = [paths for paths in buckets.values() if len(paths) >= 2]
    collision_groups.sort(key=lambda paths: (-len(paths), paths))
    num_colliding = sum(len(paths) for paths in collision_groups)
    num_pairs = sum(len(paths) * (len(paths) - 1) // 2 for paths in collision_groups)
    serialized_groups = [
        {"size": len(paths), "image_paths": paths} for paths in collision_groups
    ]
    return num_colliding, len(collision_groups), num_pairs, serialized_groups


def _pair_from_rank(rank: int, num_hashes: int) -> tuple[int, int]:

    total_pairs = num_hashes * (num_hashes - 1) // 2
    if not 0 <= rank < total_pairs:
        raise ValueError(f"pair rank must lie in [0, {total_pairs}), got {rank}")

    low, high = 0, num_hashes - 1
    while low + 1 < high:
        midpoint = (low + high) // 2
        pairs_before_midpoint = midpoint * (2 * num_hashes - midpoint - 1) // 2
        if pairs_before_midpoint <= rank:
            low = midpoint
        else:
            high = midpoint

    i = low
    pairs_before_i = i * (2 * num_hashes - i - 1) // 2
    j = i + 1 + (rank - pairs_before_i)
    return i, j


def evaluate_matching_collisions(
    buckets: dict[tuple[int, bytes], list[str]],
    *,
    threshold: int,
    pair_seed: int,
    hash_type: str = "pdq",
) -> dict[str, Any]:

    use_photodna_l1 = hash_type == "certphash_photodna"
    records = sorted(
        (path, key[0], key[1])
        for key, paths in buckets.items()
        for path in paths
    )
    num_hashes = len(records)
    if num_hashes < 2:
        raise ValueError("At least two successfully hashed images are required")

    digest_lengths = {digest_length for _path, digest_length, _digest in records}
    if len(digest_lengths) != 1:
        raise ValueError(f"Digest lengths differ across records: {sorted(digest_lengths)}")
    digest_length = digest_lengths.pop()
    if threshold < 0 or (not use_photodna_l1 and threshold > digest_length):
        raise ValueError(
            f"matching threshold is invalid for digest length {digest_length}: {threshold}"
        )

    total_pairs = num_hashes * (num_hashes - 1) // 2
    evaluation_limit = min(MATCHING_PAIR_CHECKPOINTS[-1], total_pairs)
    if evaluation_limit == total_pairs:
        pair_ranks = range(total_pairs)
        sampling = "all_pairs"
    else:
        pair_ranks = random.Random(pair_seed).sample(
            range(total_pairs), evaluation_limit
        )
        sampling = "uniform_without_replacement"

    checkpoint_targets = {
        checkpoint
        for checkpoint in MATCHING_PAIR_CHECKPOINTS
        if checkpoint <= evaluation_limit
    }
    checkpoint_targets.add(evaluation_limit)
    checkpoints = [
        {
            "num_hash_pairs_evaluated": 0,
            "num_illegitimate_collisions": 0,
        }
    ]
    checkpoint_targets.discard(0)

    num_collisions = 0
    colliding_record_indices: set[int] = set()
    if use_photodna_l1:
        digests = [
            np.frombuffer(encoded, dtype=np.float32, count=digest_length)
            for _path, _length, encoded in records
        ]
        distance_metric = "rounded_relu_l1"
    else:
        digests = [
            int.from_bytes(encoded, byteorder="big")
            for _path, _length, encoded in records
        ]
        distance_metric = "hamming"

    for num_evaluated, pair_rank in enumerate(pair_ranks, start=1):
        i, j = _pair_from_rank(pair_rank, num_hashes)
        if use_photodna_l1:
            distance = float(np.abs(digests[i] - digests[j]).sum())
        else:
            # ``int.bit_count`` is unavailable on older supported Python runtimes.
            distance = bin(digests[i] ^ digests[j]).count("1")
        if distance <= threshold:
            num_collisions += 1
            colliding_record_indices.update((i, j))

        if num_evaluated in checkpoint_targets:
            checkpoints.append(
                {
                    "num_hash_pairs_evaluated": num_evaluated,
                    "num_illegitimate_collisions": num_collisions,
                }
            )
            print(
                f"Matching collisions: {num_collisions} / "
                f"{num_evaluated} evaluated pairs"
            )

    return {
        "matching_threshold": threshold,
        "digest_length": digest_length,
        "digest_unit": "components" if use_photodna_l1 else "bits",
        "distance_metric": distance_metric,
        "pair_sampling": sampling,
        "pair_seed": pair_seed,
        "total_possible_hash_pairs": total_pairs,
        "num_hash_pairs_evaluated": evaluation_limit,
        "num_illegitimate_collisions": num_collisions,
        "num_colliding_hashes_observed": len(colliding_record_indices),
        "illegitimate_collision_rate": (
            num_collisions / evaluation_limit if evaluation_limit else 0.0
        ),
        "checkpoints": checkpoints,
    }


def make_report(
    hash_type: str,
    num_hashes: int,
    num_colliding: int,
    collision_groups: Optional[list[dict[str, Any]]] = None,
    *,
    collision_mode: str = "exact",
    num_illegitimate_collisions: Optional[int] = None,
    num_hash_pairs_evaluated: Optional[int] = None,
    total_possible_hash_pairs: Optional[int] = None,
) -> dict[str, Any]:
    effective_length = estimate_effective_length(num_hashes, num_colliding)
    return {
        "hash_type": hash_type,
        "collision_mode": collision_mode,
        "num_hashes": num_hashes,
        "num_colliding_hashes": num_colliding,
        "num_illegitimate_collisions": num_illegitimate_collisions,
        "num_hash_pairs_evaluated": num_hash_pairs_evaluated,
        "total_possible_hash_pairs": total_possible_hash_pairs,
        "illegitimate_collision_rate": (
            num_illegitimate_collisions / num_hash_pairs_evaluated
            if num_illegitimate_collisions is not None
            and num_hash_pairs_evaluated
            else None
        ),
        "effective_binary_hash_length": (
            None if math.isinf(effective_length) else effective_length
        ),
        "collision_groups": collision_groups,
    }


def resolve_output_path(output_file: Optional[str], hash_type: Optional[str]) -> Optional[str]:
    if output_file is None:
        if hash_type is None:
            return None
        output_file = str(SCRIPT_DIR / "results" / f"{hash_type}_hash_capacity.json")
    elif not os.path.isabs(output_file) and not os.path.dirname(output_file):
        output_file = str(SCRIPT_DIR / "results" / output_file)

    resolved = os.path.abspath(output_file)
    os.makedirs(os.path.dirname(resolved), exist_ok=True)
    return resolved


def write_report(report: dict[str, Any], output_file: Optional[str]) -> None:
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if output_file is not None:
        with open(output_file, "w", encoding="utf-8") as handle:
            handle.write(rendered)
            handle.write("\n")
        print(f"Saved report to {output_file}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate effective hash length n' from observed collisions using "
            "Equation (3) of Leblanc-Albarel and Preneel (USENIX Security 2026)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--data_dir",
        "--dataset_dir",
        dest="data_dirs",
        nargs="+",
        metavar="PATH",
        help=(
            "One or more dataset directories. Their non-hidden image files are "
            "combined into one dataset for collision evaluation."
        ),
    )
    mode.add_argument(
        "--num_hashes",
        type=int,
        metavar="N",
        help="Direct-count mode: number of unique, perceptually distinct inputs.",
    )
    parser.add_argument(
        "--num_colliding",
        type=int,
        metavar="Q",
        help="Direct-count mode: inputs sharing a hash with at least one other input.",
    )
    parser.add_argument(
        "--hash_type",
        choices=SUPPORTED_HASH_TYPES,
        required=True,
        help="Hash function being evaluated.",
    )
    parser.add_argument(
        "--collision_mode",
        choices=("exact", "matching"),
        default="exact",
        help=(
            "Exact requires identical digests. Matching uses rounded-ReLU L1 "
            "distance for certphash_photodna and Hamming distance otherwise."
        ),
    )
    parser.add_argument(
        "--matching_threshold",
        type=int,
        metavar="DISTANCE",
        help=(
            "Inclusive matching-distance threshold: rounded-ReLU L1 for "
            "certphash_photodna, Hamming distance otherwise."
        ),
    )
    parser.add_argument(
        "--pair_seed",
        type=int,
        default=2026,
        help="Seed for matching-mode pair sampling without replacement.",
    )
    parser.add_argument(
        "--exclude_paths",
        help=(
            "Dataset mode only. Text file listing duplicate/perceptually identical image paths "
            "to exclude, one per line; relative paths are resolved under every data_dir."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Dataset mode only. Device passed to the repository hash implementation.",
    )
    parser.add_argument(
        "--output_file",
        help=(
            "JSON report path. Defaults to "
            "results/<hash_type>_hash_capacity.json."
        ),
    )
    args = parser.parse_args(argv)

    if args.data_dirs is not None:
        if args.num_colliding is not None:
            parser.error("--num_colliding is only valid with --num_hashes")
    else:
        if args.num_colliding is None:
            parser.error("--num_colliding is required with --num_hashes")
        if args.exclude_paths is not None:
            parser.error("--exclude_paths is only valid with --data_dir")
        if args.collision_mode != "exact":
            parser.error("--collision_mode matching requires --data_dir")

    if args.collision_mode == "matching":
        if args.matching_threshold is None:
            parser.error(
                "--matching_threshold is required with --collision_mode matching"
            )
        if args.matching_threshold < 0:
            parser.error("--matching_threshold must be non-negative")
    elif args.matching_threshold is not None:
        parser.error(
            "--matching_threshold is only valid with --collision_mode matching"
        )
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.data_dirs is None:
        total_pairs = args.num_hashes * (args.num_hashes - 1) // 2
        report = make_report(
            args.hash_type,
            args.num_hashes,
            args.num_colliding,
            collision_mode="exact",
            total_possible_hash_pairs=total_pairs,
        )
        output_file = resolve_output_path(args.output_file, args.hash_type)
        write_report(report, output_file)
        return 0

    data_dirs = [os.path.abspath(path) for path in args.data_dirs]
    missing_dirs = [path for path in data_dirs if not os.path.isdir(path)]
    if missing_dirs:
        raise FileNotFoundError(f"Dataset directories not found: {missing_dirs}")

    image_paths = list_image_paths(data_dirs)
    excluded = load_excluded_paths(args.exclude_paths, data_dirs)
    image_paths = [path for path in image_paths if path not in excluded]
    if len(image_paths) < 2:
        raise ValueError("At least two non-excluded images are required")

    print(
        f"Found {len(image_paths)} included images across {len(data_dirs)} dataset(s); "
        f"excluded {len(excluded)} listed paths"
    )
    buckets, skipped, _digest_length = compute_collision_buckets(
        image_paths, args.hash_type, args.device
    )
    num_hashes = sum(len(paths) for paths in buckets.values())
    if num_hashes < 2:
        raise ValueError("Fewer than two images were hashed successfully")

    total_pairs = num_hashes * (num_hashes - 1) // 2
    if args.collision_mode == "matching":
        matching_results = evaluate_matching_collisions(
            buckets,
            threshold=args.matching_threshold,
            pair_seed=args.pair_seed,
            hash_type=args.hash_type,
        )
        print(
            f"N={num_hashes}, matching_threshold={args.matching_threshold}, "
            f"illegitimate_collisions={matching_results['num_illegitimate_collisions']}, "
            f"pairs_evaluated={matching_results['num_hash_pairs_evaluated']}, "
            f"skipped={len(skipped)}"
        )
        report = {
            "hash_type": args.hash_type,
            "collision_mode": "matching",
            "num_hashes": num_hashes,
            "num_skipped_images": len(skipped),
            "skipped_images": skipped,
            # Equation (3) models exact hash equality, not threshold matching.
            "effective_binary_hash_length": None,
            "capacity_estimate_note": (
                "Equation (3) is not applied to threshold-based matching collisions."
            ),
            **matching_results,
        }
        output_file = resolve_output_path(
            args.output_file, f"{args.hash_type}_matching"
        )
        write_report(report, output_file)
        return 0

    num_colliding, num_groups, num_pairs, collision_groups = summarize_buckets(buckets)
    effective_length = estimate_effective_length(num_hashes, num_colliding)
    reconstructed = expected_colliding_hashes(num_hashes, effective_length)
    print(
        f"N={num_hashes}, q={num_colliding}, collision_groups={num_groups}, "
        f"colliding_pairs={num_pairs}, skipped={len(skipped)}, "
        f"reconstructed_q={reconstructed:.12g}"
    )
    report = make_report(
        args.hash_type,
        num_hashes,
        num_colliding,
        collision_groups=collision_groups,
        collision_mode="exact",
        num_illegitimate_collisions=num_pairs,
        num_hash_pairs_evaluated=total_pairs,
        total_possible_hash_pairs=total_pairs,
    )
    report["num_collision_groups"] = num_groups
    report["num_skipped_images"] = len(skipped)
    report["skipped_images"] = skipped
    output_file = resolve_output_path(args.output_file, args.hash_type)
    write_report(report, output_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
