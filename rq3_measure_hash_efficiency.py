import argparse
import gc
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from deep_hash_wrapper import SUPPORTED_HASH_TYPES as DEEP_HASH_TYPES
from deep_hash_wrapper import compute_hash_from_array
from hash_wrapper import (
    CertPHash,
    UnifiedHashWrapper,
    _resolve_optional_device,
    resnet,
    resnet_v5,
    transforms,
)


DCCP_Q_PATH = {
    "corepdq": "hashes/CORE-PHash/PDQ_redistribution.npy",
    "pdq": None,
    "certphash_pdq": "hashes/CertPhash/train_verify/saved_models/certphash_pdq.pth",
}

CLASSICAL_HASH_TYPES = set(DCCP_Q_PATH.keys())
SUPPORTED_HASH_TYPES = CLASSICAL_HASH_TYPES | set(DEEP_HASH_TYPES)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
MAX_BENCHMARK_IMAGES = 100
BENCHMARK_SAMPLE_SEED = 2026


def list_image_paths(dataset_dir):
    image_paths = []
    for root, _dirs, files in os.walk(dataset_dir):
        for name in files:
            if name.startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in VALID_EXTS:
                image_paths.append(os.path.join(root, name))
    return sorted(image_paths)


def load_rgb_images(image_paths):
    images = []
    for path in image_paths:
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB")))
    return images


def select_benchmark_image_paths(image_paths, max_images=MAX_BENCHMARK_IMAGES, seed=BENCHMARK_SAMPLE_SEED):
    if len(image_paths) <= max_images:
        return image_paths

    rng = np.random.default_rng(seed)
    selected_indices = sorted(rng.choice(len(image_paths), size=max_images, replace=False).tolist())
    return [image_paths[index] for index in selected_indices]


def build_classical_wrapper(hash_type, device):
    hash_key = hash_type.lower()
    if hash_key not in CLASSICAL_HASH_TYPES:
        raise ValueError(f"Unsupported classical hash type '{hash_type}'.")

    if hash_key.startswith("certphash"):
        return build_certphash_base_wrapper(
            hash_key,
            model_path=DCCP_Q_PATH[hash_key],
            device=device,
        )

    mode = "core" if hash_key.startswith("core") else "basic"
    method = hash_key[4:] if hash_key.startswith("core") else hash_key
    return UnifiedHashWrapper(
        method=method,
        mode=mode,
        Q_path=DCCP_Q_PATH[hash_key],
        device=device,
    )


def build_certphash_base_wrapper(hash_type, model_path, device):
    hash_key = str(hash_type).lower()
    certphash_hash_type = "pdq"
    if hash_key in {"certphash_photodna", "certphash_coco"}:
        certphash_hash_type = "photodna"
    elif model_path is not None and any(
        token in str(model_path).lower() for token in ("photodna", "coco")
    ):
        certphash_hash_type = "photodna"

    resolved_device = _resolve_optional_device(device)
    engine = CertPHash.__new__(CertPHash)
    engine.hash_type = certphash_hash_type
    engine.device = resolved_device

    if certphash_hash_type == "pdq":
        engine.dim = 28
        engine.model = resnet(in_ch=1, in_dim=engine.dim)
        engine.tfm = transforms.Compose(
            [
                transforms.Resize((engine.dim, engine.dim)),
                transforms.ConvertImageDtype(torch.float32),
            ]
        )
        engine.conversion = engine.post_pdq
    else:
        engine.dim = 64
        engine.model = resnet_v5(num_classes=144, bn=True, input_dim=engine.dim)
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        engine.tfm = transforms.Compose(
            [
                transforms.Resize((engine.dim, engine.dim)),
                transforms.ConvertImageDtype(torch.float32),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        engine.conversion = engine.tensor_to_hash

    checkpoint = model_path
    if checkpoint is None:
        checkpoint = "hashes/CertPhash/train_verify/saved_models/certphash_pdq.pth"
    state_dict = torch.load(checkpoint, map_location=engine.device)
    engine.model.load_state_dict(state_dict)
    del state_dict
    engine.model.to(engine.device)
    engine.model.eval()

    return SimpleNamespace(engine=engine)


def compute_certphash_base_hash(wrapper, image):
    engine = wrapper.engine
    processed_image = engine.downsample(image, use_matrix=False)

    if engine.hash_type == "photodna":
        tensor_image = torch.from_numpy(processed_image).permute(2, 0, 1)
    else:
        tensor_image = torch.from_numpy(processed_image).unsqueeze(0)

    tensor_image = engine.tfm(tensor_image).to(engine.device).unsqueeze(0)
    with torch.no_grad():
        output = engine.model(tensor_image.float())
        digest = engine.conversion(output)
    return digest, None


def prepare_benchmark_inputs(hash_type, images, device):
    hash_key = hash_type.lower()
    if hash_key in CLASSICAL_HASH_TYPES:
        wrapper = build_classical_wrapper(hash_key, device=device)

        if hash_key.startswith("certphash"):
            def runner(prepared_image):
                return compute_certphash_base_hash(wrapper, prepared_image)
        else:
            def runner(prepared_image):
                return wrapper.get_hash(prepared_image)

        return runner, images

    if hash_key in DEEP_HASH_TYPES:
        def runner(prepared_image):
            return compute_hash_from_array(prepared_image, hash_type=hash_key, device=device)

        return runner, images

    supported = ", ".join(sorted(SUPPORTED_HASH_TYPES))
    raise ValueError(f"Unsupported hash type '{hash_type}'. Supported: {supported}.")


def resolve_devices(requested_devices):
    if requested_devices:
        resolved = []
        for item in requested_devices:
            key = str(item).strip().lower()
            if not key:
                continue
            if key.startswith("cuda") and not torch.cuda.is_available():
                print(f"Skipping requested device '{item}' because CUDA is not available.")
                continue
            resolved.append(key)
        if not resolved:
            raise ValueError("No valid benchmark devices remain after resolving --devices.")
        return resolved

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def maxrss_bytes():
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def current_rss_bytes():
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    return maxrss_bytes()


def format_mb(value_bytes):
    return float(value_bytes) / (1024.0 * 1024.0)


def benchmark_hash_on_device(hash_type, dataset_dir, device):
    image_paths = select_benchmark_image_paths(list_image_paths(dataset_dir))
    if not image_paths:
        raise ValueError(f"No valid images found under dataset_dir: {dataset_dir}")

    images = load_rgb_images(image_paths)

    gc.collect()

    baseline_gpu_allocated = None
    baseline_gpu_reserved = None
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline_gpu_allocated = torch.cuda.memory_allocated(device)
        baseline_gpu_reserved = torch.cuda.memory_reserved(device)
        torch.cuda.synchronize(device)

    baseline_rss_bytes = maxrss_bytes()
    baseline_current_rss_bytes = current_rss_bytes()

    runner, prepared_inputs = prepare_benchmark_inputs(hash_type, images, device=device)

    if not prepared_inputs:
        raise ValueError(f"No prepared benchmark inputs were created for hash '{hash_type}'.")

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    runner(prepared_inputs[0])
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)

    start_time = time.perf_counter()
    for prepared_image in prepared_inputs:
        runner(prepared_image)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elapsed_seconds = time.perf_counter() - start_time

    cpu_peak_delta_bytes = max(
        0,
        maxrss_bytes() - baseline_rss_bytes,
        current_rss_bytes() - baseline_current_rss_bytes,
    )

    gpu_peak_allocated_bytes = None
    gpu_peak_reserved_bytes = None
    if device.startswith("cuda"):
        gpu_peak_allocated_bytes = max(
            0,
            int(torch.cuda.max_memory_allocated(device)) - int(baseline_gpu_allocated),
        )
        gpu_peak_reserved_bytes = max(
            0,
            int(torch.cuda.max_memory_reserved(device)) - int(baseline_gpu_reserved),
        )

    num_images = len(prepared_inputs)
    return {
        "hash_type": hash_type.lower(),
        "device": device,
        "num_images": num_images,
        "total_time_s": elapsed_seconds,
        "avg_time_ms": (elapsed_seconds / num_images) * 1000.0,
        "cpu_peak_mem_mb": format_mb(cpu_peak_delta_bytes),
        "gpu_peak_alloc_mb": None if gpu_peak_allocated_bytes is None else format_mb(gpu_peak_allocated_bytes),
        "gpu_peak_reserved_mb": None if gpu_peak_reserved_bytes is None else format_mb(gpu_peak_reserved_bytes),
    }


def append_result_line(output_file, result):
    fields = [
        f"hash_type={result['hash_type']}",
        f"device={result['device']}",
        f"num_images={result['num_images']}",
        f"total_time_s={result['total_time_s']:.6f}",
        f"avg_time_ms={result['avg_time_ms']:.6f}",
        f"cpu_peak_mem_mb={result['cpu_peak_mem_mb']:.6f}",
    ]

    if result["gpu_peak_alloc_mb"] is not None:
        fields.append(f"gpu_peak_alloc_mb={result['gpu_peak_alloc_mb']:.6f}")
    if result["gpu_peak_reserved_mb"] is not None:
        fields.append(f"gpu_peak_reserved_mb={result['gpu_peak_reserved_mb']:.6f}")

    with open(output_file, "a", encoding="utf-8") as handle:
        handle.write(" | ".join(fields) + "\n")


def benchmark_worker(hash_type, dataset_dir, device, conn):
    try:
        result = benchmark_hash_on_device(hash_type=hash_type, dataset_dir=dataset_dir, device=device)
        conn.send({"ok": True, "result": result})
    except Exception as exc:
        conn.send(
            {
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        conn.close()


def run_in_child_process(hash_type, dataset_dir, device):
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=benchmark_worker,
        args=(hash_type, dataset_dir, device, child_conn),
    )
    process.start()
    child_conn.close()

    try:
        payload = parent_conn.recv()
    except EOFError as exc:
        process.join()
        raise RuntimeError(
            f"Benchmark worker exited unexpectedly for hash_type='{hash_type}' on device='{device}' "
            f"(exit_code={process.exitcode})."
        ) from exc

    process.join()
    if not payload.get("ok"):
        raise RuntimeError(
            f"Benchmark failed for hash_type='{hash_type}' on device='{device}': {payload['error']}\n"
            f"{payload['traceback']}"
        )
    return payload["result"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure hash runtime and memory usage on a dataset without counting dataset file loading in the timed section."
    )
    parser.add_argument(
        "--hash_type",
        required=True,
        help=(
            "Hash type to benchmark. Supported: pdq, phash, certphash, "
            "certphash_pdq, certphash_photodna, corepdq, corephash, "
            "neuralhash, kalahash, dinohash, hybridhash"
        ),
    )
    parser.add_argument(
        "--dataset_dir",
        required=True,
        help="Directory containing benchmark images. Nested subdirectories are supported.",
    )
    parser.add_argument(
        "--output_file",
        default="hash_efficiency_results.txt",
        help="Text log file to append benchmark results to.",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="Optional device list, e.g. --devices cpu cuda. Defaults to cpu and cuda when available.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    hash_type = args.hash_type.lower()
    if hash_type not in SUPPORTED_HASH_TYPES:
        supported = ", ".join(sorted(SUPPORTED_HASH_TYPES))
        raise ValueError(f"Unsupported hash type '{args.hash_type}'. Supported: {supported}.")

    if not os.path.isdir(args.dataset_dir):
        raise ValueError(f"dataset_dir does not exist or is not a directory: {args.dataset_dir}")

    output_dir = os.path.dirname(os.path.abspath(args.output_file))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    devices = resolve_devices(args.devices)
    for device in devices:
        result = run_in_child_process(
            hash_type=hash_type,
            dataset_dir=args.dataset_dir,
            device=device,
        )
        append_result_line(args.output_file, result)
        print(
            f"[done] hash_type={result['hash_type']} device={result['device']} "
            f"avg_time_ms={result['avg_time_ms']:.6f} cpu_peak_mem_mb={result['cpu_peak_mem_mb']:.6f}"
        )


if __name__ == "__main__":
    main()
