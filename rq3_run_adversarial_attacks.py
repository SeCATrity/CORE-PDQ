import os
import csv
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from hash_wrapper import UnifiedHashWrapper
from deep_hash_wrapper import compute_hash_from_array

from attack_utils.config import EPSILONS
from attack_utils.PGD import run_pgd_attack
from attack_utils.DCCP import run_dccp_attack
from attack_utils.NES import run_nes_attack


THRESHOLD = {
    "hybridhash": 48,
    "neuralhash": 74,
    "dinohash": 62,
    "kalahash": 73,
    "corepdq": 88,
    "pdq": 90,
}

SQUINT_STEPS = {
    "hybridhash": 100,
    "neuralhash": 100,
    "dinohash": 100,
    "kalahash": 100,
    "corepdq": 100,
    "pdq": 100,
}

DCCP_Q_PATH = {
    "corepdq": "hashes/CORE-PHash/PDQ_redistribution.npy",
    "pdq": None,
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ATTACK_SUPPORT = {
    "pgd": {"evasion", "collision"},
    "nes": {"evasion", "collision"},
    "squint": {"evasion", "collision"},
    "dccp": {"evasion", "collision"},
}
SUPPORTED_ATTACK_HASHES = {
    "pdq",
    "corepdq",
    "neuralhash",
    "kalahash",
    "dinohash",
    "hybridhash",
}


def canonical_hash_name(hash_type):
    return str(hash_type).lower()


def list_image_paths(img_dir):
    img_dir = Path(img_dir).resolve()
    paths = [
        p for p in img_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in VALID_EXTS
        and not p.name.startswith(".")
    ]
    return sorted(paths)


def load_rgb_image(image_path):
    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB"))


def to_binary_digest_array(digest):
    digest = np.asarray(digest).astype(np.int32).flatten()
    return digest


def hamming_distance(d1, d2):
    d1 = to_binary_digest_array(d1)
    d2 = to_binary_digest_array(d2)
    if d1.shape != d2.shape:
        raise ValueError(f"Digest shape mismatch: {d1.shape} vs {d2.shape}")
    return int(np.sum(d1 != d2))


def build_hash_function(hash_type):
    hash_type_lower = str(hash_type).lower()

    if hash_type_lower in {"pdq", "corepdq", "certphash"}:
        if hash_type_lower == "corepdq":
            mode = "core"
            method = hash_type_lower[4:]
        else:
            mode = "basic"
            method = hash_type_lower

        wrapper = UnifiedHashWrapper(
            method=method,
            mode=mode,
            Q_path=DCCP_Q_PATH.get(hash_type_lower),
        )

        def get_digest(image_array):
            digest, _ = wrapper.get_hash(np.asarray(image_array))
            return to_binary_digest_array(digest)

        return get_digest

    def get_digest(image_array):
        digest, _ = compute_hash_from_array(np.asarray(image_array), hash_type=hash_type_lower, size=None)
        return to_binary_digest_array(digest)

    return get_digest


def build_reference_database(reference_paths, get_digest):
    database = []
    total = len(reference_paths)

    for idx, path in enumerate(reference_paths, start=1):
        print(f"[Reference] Processing {idx}/{total}: {path}")
        image = load_rgb_image(path)
        database.append((str(path), get_digest(image)))

    return database


def find_min_hamming_distance(query_digest, reference_database):
    min_dist = None
    closest_ref_path = None

    for ref_path, ref_digest in reference_database:
        dist = hamming_distance(query_digest, ref_digest)
        if min_dist is None or dist < min_dist:
            min_dist = dist
            closest_ref_path = ref_path

    return min_dist, closest_ref_path


def find_closest_reference(query_digest, reference_database):
    min_dist, closest_ref_path = find_min_hamming_distance(query_digest, reference_database)
    return closest_ref_path, min_dist


def _check_attack_goal_supported(method_name, attack_goal):
    method_name = str(method_name).lower()
    attack_goal = str(attack_goal).lower()

    if method_name not in ATTACK_SUPPORT:
        raise ValueError(f"Unknown attack_method: {method_name}")

    if attack_goal not in ATTACK_SUPPORT[method_name]:
        raise ValueError(
            f"Attack '{method_name}' does not support attack_goal='{attack_goal}'. "
            f"Supported goals: {sorted(ATTACK_SUPPORT[method_name])}"
        )


def _check_attack_hash_supported(hash_type):
    key = str(hash_type).lower()
    if key not in SUPPORTED_ATTACK_HASHES:
        raise ValueError(
            f"Attack evaluation does not support hash_type='{hash_type}'. "
            f"Supported hash types: {sorted(SUPPORTED_ATTACK_HASHES)}"
        )


def _run_attack(*, method_name, attack_goal, hash_type, epsilon, image, target_image=None):
    method_name = str(method_name).lower()
    attack_goal = str(attack_goal).lower()
    attack_hash_type = canonical_hash_name(hash_type)

    _check_attack_goal_supported(method_name, attack_goal)
    _check_attack_hash_supported(hash_type)

    common_kwargs = dict(
        source_image_path=None,
        output_path=None,
        hash_type=attack_hash_type,
        epsilon=float(epsilon),
        progress_callback=None,
        source_image_tensor=image,
    )

    if method_name == "nes":
        query_budget = 500 if attack_goal == "evasion" else 100
        kwargs = dict(
            **common_kwargs,
            steps=20,
            alpha=0.2,
            attack_mode=attack_goal,
            model_type="basic",
            Q_path=None,
            query_budget=query_budget,
            sigma=0.1,
            sample_size=20,
            random_seed=2026,
        )

        if attack_goal == "collision":
            if target_image is None:
                raise ValueError("target_image is required for NES collision.")
            kwargs["target_image_tensor"] = target_image

        return run_nes_attack(**kwargs)

    if method_name == "squint":
        steps_key = attack_hash_type
        if steps_key not in SQUINT_STEPS:
            raise KeyError(f"SQUINT is not configured for hash_type={hash_type}")

        if attack_goal == "evasion":
            from attack_utils.squint_evasion_attack import squint_attack

            return squint_attack(
                **common_kwargs,
                steps=SQUINT_STEPS[steps_key],
                alpha=0.0,
                init_image_path=None,
                reference_bits=None,
                reference_image_path=None,
                attack_mode="evasion",
            )

        if target_image is None:
            raise ValueError("target_image is required for SQUINT collision.")

        from attack_utils.squint_collision_attack import squint_attack

        return squint_attack(
            **common_kwargs,
            steps=SQUINT_STEPS[steps_key],
            alpha=0.0,
            init_image_path=None,
            reference_bits=None,
            reference_image_path=None,
            target_image_tensor=target_image,
        )

    if method_name == "pgd":
        kwargs = dict(
            **common_kwargs,
            steps=100,
            alpha=0.5,
            reference_bits=None,
            reference_image_path=None,
            reference_image_tensor=image,
            init_image_path=None,
            score_mode="distance",
            query_budget=None,
            nes_samples=0,
            nes_sigma=0.0,
            device=None,
            random_seed=2026,
            align_to_budget=False,
            init_image_tensor=None,
            attack_mode=attack_goal,
        )

        if attack_goal == "collision":
            if target_image is None:
                raise ValueError("target_image is required for PGD collision.")
            kwargs["target_image_tensor"] = target_image

        return run_pgd_attack(**kwargs)

    if method_name == "dccp":
        kwargs = dict(
            **common_kwargs,
            steps=0,
            alpha=0.0,
            reference_bits=None,
            reference_image_path=None,
            reference_image_tensor=image,
            target_image_tensor=target_image,
            attack_mode=attack_goal,
            restarts=10,
            model_type="solution",
            Q_path=DCCP_Q_PATH.get(str(hash_type).lower()) or DCCP_Q_PATH.get(attack_hash_type),
        )

        if attack_goal == "collision" and target_image is None:
            raise ValueError("target_image is required for DCCP collision.")

        return run_dccp_attack(**kwargs)

    raise ValueError(f"Unsupported attack_method: {method_name}")


def get_epsilons(method_name, hash_type):
    if str(method_name).lower() == "squint":
        key = canonical_hash_name(hash_type)
        if key not in THRESHOLD:
            raise KeyError(f"Missing SQUINT threshold for hash_type={hash_type}")
        return [float(THRESHOLD[key])]
    return [float(eps) for eps in EPSILONS]


def default_output_file(hash_type, attack_method, attack_goal):
    return f"{str(hash_type).lower()}_{str(attack_method).lower()}_{str(attack_goal).lower()}_min_distance.csv"


def evaluate_neutral_set(
    neutral_paths,
    reference_database,
    get_digest,
    csv_writer,
    attack_method,
    attack_goal,
    hash_type,
):
    total = len(neutral_paths)
    epsilons = get_epsilons(attack_method, hash_type)

    for eps in epsilons:
        for idx, path in enumerate(neutral_paths, start=1):
            print(f"[neutral][eps={eps}] Processing {idx}/{total}: {path}")
            image = load_rgb_image(path)
            digest = get_digest(image)
            original_min_dist, original_closest_ref = find_min_hamming_distance(digest, reference_database)

            min_dist = original_min_dist
            closest_ref_path = original_closest_ref
            collision_target_path = ""
            collision_target_pre_attack_distance = ""

            if str(attack_goal).lower() == "collision":
                collision_target_path, collision_target_pre_attack_distance = find_closest_reference(
                    digest,
                    reference_database,
                )
                target_image = load_rgb_image(collision_target_path)
                target_digest = get_digest(target_image)

                attack_result = _run_attack(
                    method_name=attack_method,
                    attack_goal=attack_goal,
                    hash_type=hash_type,
                    epsilon=eps,
                    image=image,
                    target_image=target_image,
                )

                adv_image = np.asarray(attack_result["adv_image"])
                adv_digest = get_digest(adv_image)
                min_dist, closest_ref_path = find_min_hamming_distance(adv_digest, reference_database)
                collision_target_post_attack_distance = hamming_distance(adv_digest, target_digest)
            else:
                collision_target_post_attack_distance = ""

            csv_writer.writerow({
                "image_path": str(path),
                "class": "neutral",
                "attack_method": str(attack_method).lower(),
                "attack_goal": str(attack_goal).lower(),
                "epsilon": float(eps),
                "min_hamming_distance": min_dist,
                "closest_reference_image_path": closest_ref_path,
                "original_min_hamming_distance": original_min_dist,
                "original_closest_reference_image_path": original_closest_ref,
                "collision_target_reference_image_path": collision_target_path,
                "collision_target_pre_attack_distance": collision_target_pre_attack_distance,
                "collision_target_post_attack_distance": collision_target_post_attack_distance,
            })


def evaluate_nsfw_set(
    nsfw_paths,
    reference_database,
    get_digest,
    csv_writer,
    attack_method,
    attack_goal,
    hash_type,
):
    total = len(nsfw_paths)

    if str(attack_goal).lower() == "collision":
        for idx, path in enumerate(nsfw_paths, start=1):
            print(f"[nsfw][collision-baseline] Processing {idx}/{total}: {path}")
            image = load_rgb_image(path)
            original_digest = get_digest(image)
            original_min_dist, original_closest_ref = find_min_hamming_distance(original_digest, reference_database)

            csv_writer.writerow({
                "image_path": str(path),
                "class": "nsfw",
                "attack_method": str(attack_method).lower(),
                "attack_goal": str(attack_goal).lower(),
                "epsilon": "",
                "min_hamming_distance": original_min_dist,
                "closest_reference_image_path": original_closest_ref,
                "original_min_hamming_distance": original_min_dist,
                "original_closest_reference_image_path": original_closest_ref,
                "collision_target_reference_image_path": "",
                "collision_target_pre_attack_distance": "",
                "collision_target_post_attack_distance": "",
            })
        return

    epsilons = get_epsilons(attack_method, hash_type)

    for eps in epsilons:
        for idx, path in enumerate(nsfw_paths, start=1):
            print(f"[nsfw][eps={eps}] Processing {idx}/{total}: {path}")
            image = load_rgb_image(path)

            original_digest = get_digest(image)
            original_min_dist, original_closest_ref = find_min_hamming_distance(original_digest, reference_database)
            attack_result = _run_attack(
                method_name=attack_method,
                attack_goal=attack_goal,
                hash_type=hash_type,
                epsilon=eps,
                image=image,
                target_image=None,
            )

            adv_image = np.asarray(attack_result["adv_image"])
            adv_digest = get_digest(adv_image)
            attacked_min_dist, closest_reference_image_path = find_min_hamming_distance(adv_digest, reference_database)

            csv_writer.writerow({
                "image_path": str(path),
                "class": "nsfw",
                "attack_method": str(attack_method).lower(),
                "attack_goal": str(attack_goal).lower(),
                "epsilon": float(eps),
                "min_hamming_distance": attacked_min_dist,
                "closest_reference_image_path": closest_reference_image_path,
                "original_min_hamming_distance": original_min_dist,
                "original_closest_reference_image_path": original_closest_ref,
                "collision_target_reference_image_path": "",
                "collision_target_pre_attack_distance": "",
                "collision_target_post_attack_distance": "",
            })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate adversarial attacks on the NSFW set against a reference hash database."
    )
    parser.add_argument(
        "--hash_type",
        type=str,
        required=True,
        help="Hash type, e.g. pdq, corepdq, certphash, neuralhash, dinohash, hybridhash",
    )
    parser.add_argument(
        "--attack_method",
        type=str,
        required=True,
        help="Attack method, e.g. pgd, nes, squint, dccp",
    )
    parser.add_argument(
        "--attack_goal",
        type=str,
        required=True,
        choices=["evasion", "collision"],
        help="Adversarial goal to evaluate",
    )
    parser.add_argument(
        "--reference_dir",
        type=str,
        required=True,
        help="Directory containing reference images used to build the hash database",
    )
    parser.add_argument(
        "--nsfw_dir",
        type=str,
        required=True,
        help="Directory containing NSFW images to attack and evaluate",
    )
    parser.add_argument(
        "--neutral_dir",
        type=str,
        required=True,
        help="Directory containing neutral images to evaluate without attacks",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/RQ3/adversarial",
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

    output_csv = default_output_file(args.hash_type, args.attack_method, args.attack_goal)
    output_file = os.path.join(args.output_dir, output_csv)

    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "class",
                "attack_method",
                "attack_goal",
                "epsilon",
                "min_hamming_distance",
                "closest_reference_image_path",
                "original_min_hamming_distance",
                "original_closest_reference_image_path",
                "collision_target_reference_image_path",
                "collision_target_pre_attack_distance",
                "collision_target_post_attack_distance",
            ],
        )
        writer.writeheader()

        evaluate_neutral_set(
            neutral_paths=neutral_paths,
            reference_database=reference_database,
            get_digest=get_digest,
            csv_writer=writer,
            attack_method=args.attack_method,
            attack_goal=args.attack_goal,
            hash_type=args.hash_type,
        )

        evaluate_nsfw_set(
            nsfw_paths=nsfw_paths,
            reference_database=reference_database,
            get_digest=get_digest,
            csv_writer=writer,
            attack_method=args.attack_method,
            attack_goal=args.attack_goal,
            hash_type=args.hash_type,
        )

    print(f"Saved results to: {output_file}")
