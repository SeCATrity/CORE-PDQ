import os
import csv
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset
from torchvision import transforms

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from models.resnet import resnet


# =========================================
# Hard-coded configuration
# =========================================
SEED = 2024
DEVICE = torch.device("cuda")

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = str(REPO_ROOT / "COCO_dataset" / "coco_test")
MODEL_PATH = "saved_models/pdq_best_ep2.pth"
OUTPUT_CSV = "CNCR_unreachable_radius_l1_continuous_ep2.csv"

# Define original image space as RGB 256x256
RAW_IMG_SIZE = 256
ORIGINAL_SIZE_OVERRIDE = (3, RAW_IMG_SIZE, RAW_IMG_SIZE)

# Processed model input
IN_DIM = 28
CHANNEL = 1

# Number of samples to use, in sorted order
VERIFY_NUM_SAMPLE = 100

# Continuous-output L1 threshold
L1_THRESHOLD = 30.0

# Full-resolution epsilons to test, in increasing order
# Example only. Adjust to your intended scale.
EPSILON_LIST = list(np.arange(0, 5, 0.02))

# CPU-friendly verifier settings
BOUND_METHOD = "CROWN"

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# =========================================
# Reproducibility
# =========================================
torch.manual_seed(SEED)
np.random.seed(SEED)


# =========================================
# Utility functions
# =========================================
def post_pdq(x: torch.Tensor) -> torch.Tensor:
    """
    Continuous nonnegative output used for distance comparison.
    """
    return torch.relu(x)


def l1_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.abs(a - b).sum().item())


# =========================================
# Wrapped model: verify the SAME continuous output used in the metric
# =========================================
class ContinuousHashModel(nn.Module):
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x):
        return torch.relu(self.base_model(x))


# =========================================
# Dataset
# =========================================
class ImageFolderPerImage(Dataset):
    """
    Every image is its own identity.
    Each image is first converted to RGB and resized to RAW_IMG_SIZE x RAW_IMG_SIZE.
    Then it is mapped to the model input format.
    """
    def __init__(self, root_dir, raw_img_size=256, resize=28, channel=1):
        self.root_dir = Path(root_dir)
        self.raw_img_size = raw_img_size
        self.resize = resize
        self.channel = channel

        if not self.root_dir.exists():
            raise ValueError(f"Path does not exist: {root_dir}")
        if not self.root_dir.is_dir():
            raise ValueError(f"Path is not a directory: {root_dir}")

        image_paths = []
        for p in self.root_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS:
                image_paths.append(str(p))
        self.paths = sorted(image_paths)

        if len(self.paths) == 0:
            raise ValueError(f"No images found under {root_dir}")

        self.samples = [(path, idx) for idx, path in enumerate(self.paths)]

        if channel == 1:
            self.transform = transforms.Compose([
                transforms.Resize((raw_img_size, raw_img_size)),
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((resize, resize)),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((raw_img_size, raw_img_size)),
                transforms.Resize((resize, resize)),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, cls = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        x = self.transform(img)
        return x, 0, cls, img_path


# =========================================
# Dataset-dependent preprocess config
# =========================================
def get_dataset_preprocess_config():
    return {
        "mode": "gray" if CHANNEL == 1 else "rgb",
        "resize": IN_DIM,
        "raw_img_size": RAW_IMG_SIZE,
        "out_channels": CHANNEL,
    }


# =========================================
# Matrix-free preprocessing operator P
# =========================================
def preprocess_operator(x: torch.Tensor, config: dict) -> torch.Tensor:
    """
    x is in original image space: RGB 256x256.
    P maps it to processed model input space.
    """
    mode = config["mode"]
    resize = config["resize"]

    if x.ndim != 4:
        raise ValueError(f"Expected x to have shape [1,C,H,W], got {tuple(x.shape)}")

    if x.shape[1] != 3:
        raise ValueError(f"Expected original-space input to be RGB with 3 channels, got {x.shape[1]}")

    if mode == "gray":
        x = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    elif mode == "rgb":
        pass
    else:
        raise ValueError(f"Unknown mode: {mode}")

    x = F.interpolate(
        x,
        size=(resize, resize),
        mode="bilinear",
        align_corners=False,
        antialias=False,
    )
    return x


def preprocess_operator_norm(
    original_size,
    *,
    num_power_iters: int = 50,
    tol: float = 1e-6,
    device: torch.device = DEVICE,
):
    config = get_dataset_preprocess_config()

    if len(original_size) != 3:
        raise ValueError("original_size must be (C, H, W)")

    C, H, W = original_size

    v = torch.randn(1, C, H, W, device=device, dtype=torch.float32)
    v = v / (torch.linalg.vector_norm(v.reshape(-1), ord=2) + 1e-12)

    prev_sigma = None

    for _ in range(num_power_iters):
        v = v.detach().requires_grad_(True)

        y = preprocess_operator(v, config)
        y_norm_sq = (y * y).sum()

        g = torch.autograd.grad(y_norm_sq, v, create_graph=False)[0]
        g_norm = torch.linalg.vector_norm(g.reshape(-1), ord=2)

        if g_norm.item() < 1e-12:
            return 0.0, config

        v = (g / g_norm).detach()

        with torch.no_grad():
            y = preprocess_operator(v, config)
            sigma = torch.linalg.vector_norm(y.reshape(-1), ord=2).item()

        if prev_sigma is not None and abs(sigma - prev_sigma) < tol:
            return sigma, config

        prev_sigma = sigma

    return prev_sigma, config


# =========================================
# Helpers for certified continuous-output L1 lower bound
# =========================================
def certified_bestcase_l1_lower(
    lb: torch.Tensor,
    ub: torch.Tensor,
    target_output: torch.Tensor,
) -> float:
    """
    Certified lower bound on the MINIMUM achievable L1 distance between z and target_output
    for any z in the interval box [lb, ub].

    Per coordinate:
      min_{z_i in [lb_i, ub_i]} |z_i - t_i| =
        0                if lb_i <= t_i <= ub_i
        lb_i - t_i       if t_i < lb_i
        t_i - ub_i       if t_i > ub_i
    """
    # Ensure same dtype/device
    target_output = target_output.to(lb.device, dtype=lb.dtype)

    below = torch.clamp(lb - target_output, min=0.0)
    above = torch.clamp(target_output - ub, min=0.0)
    per_coord_min_dist = below + above

    return float(per_coord_min_dist.sum().item())


# =========================================
# Model / verification helpers
# =========================================
def build_bounded_model(model_ori, dummy_input):
    bounded_model = BoundedModule(model_ori, dummy_input, bound_opts={"conv_mode": "patches"})
    bounded_model.eval()
    return bounded_model


def preload_entries(model_ori, dataset):
    """
    Cache processed tensors and clean continuous outputs on CPU.
    """
    entries = []
    model_ori.eval()

    print("Preloading dataset tensors and clean continuous outputs on CPU...")
    for idx in tqdm(range(len(dataset)), desc="preload"):
        x, _, cls, path = dataset[idx]
        x_cpu = x.unsqueeze(0).cpu()

        with torch.no_grad():
            continuous_out = model_ori(x_cpu.to(DEVICE)).detach().cpu()

        entries.append({
            "idx": idx,
            "cls": int(cls),
            "path": path,
            "x_cpu": x_cpu,
            "clean_output_cpu": continuous_out,
        })

    return entries


def certify_pair_l1_unreachable(
    bounded_model,
    model_ori,
    x_A_cpu,
    target_output_cpu,
    eps_processed,
):
    """
    For ordered pair (A, B), certify whether NO point in the epsilon-ball
    around A (in processed space) can have L1 distance <= L1_THRESHOLD
    to B's clean continuous output.

    Returns:
        unreachable: bool
        bestcase_l1_lower: float or None
    """
    try:
        # Exact handling for eps = 0
        if abs(float(eps_processed)) < 1e-12:
            with torch.no_grad():
                out_A = model_ori(x_A_cpu.to(DEVICE)).detach().cpu()
            clean_l1 = l1_distance(out_A, target_output_cpu.cpu())
            unreachable = clean_l1 > L1_THRESHOLD
            return unreachable, clean_l1

        x_A = x_A_cpu.to(DEVICE)
        target_output = target_output_cpu.to(DEVICE)

        ptb = PerturbationLpNorm(norm=2, eps=float(eps_processed))
        bounded_x = BoundedTensor(x_A, ptb)

        lb, ub = bounded_model.compute_bounds(x=(bounded_x,), method=BOUND_METHOD)

        bestcase_l1_lower = certified_bestcase_l1_lower(
            lb=lb,
            ub=ub,
            target_output=target_output,
        )

        unreachable = bestcase_l1_lower > L1_THRESHOLD
        return unreachable, bestcase_l1_lower

    except Exception:
        traceback.print_exc()
        return False, None


def save_header_if_needed(output_csv):
    if not os.path.exists(output_csv):
        with open(output_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "A_path",
                "B_path",
                "clean_l1_A_to_B",
                "max_certified_unreachable_eps_full",
                "max_certified_unreachable_eps_processed",
                "P_norm",
                "certified_bestcase_l1_lower_at_max_unreachable",
            ])


def append_result_row(output_csv, row_dict):
    with open(output_csv, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            row_dict["A_path"],
            row_dict["B_path"],
            row_dict["clean_l1_A_to_B"],
            row_dict["max_certified_unreachable_eps_full"],
            row_dict["max_certified_unreachable_eps_processed"],
            row_dict["P_norm"],
            row_dict["certified_bestcase_l1_lower_at_max_unreachable"],
        ])


def run_ordered_pair_max_unreachable_streaming(
    model_ori,
    dataset,
    dummy_input,
    p_norm,
    eps_full_list,
    output_csv,
):
    """
    For each ordered pair (A, B), scan eps_full_list in increasing order and
    record the LARGEST epsilon at which collision with B is still certifiably
    impossible under the continuous-output L1 threshold criterion.
    """
    entries = preload_entries(model_ori, dataset)
    save_header_if_needed(output_csv)

    eps_full_list = sorted(eps_full_list)

    for i in tqdm(range(len(entries)), desc="source images"):
        A = entries[i]

        for j in range(len(entries)):
            if i == j:
                continue

            B = entries[j]

            clean_l1 = l1_distance(
                A["clean_output_cpu"],
                B["clean_output_cpu"],
            )

            max_unreachable_eps_full = None
            max_unreachable_eps_processed = None
            bestcase_l1_lower_at_max = None

            # Scan all eps values. This avoids relying on perfect monotonicity.
            for eps_full in eps_full_list:
                eps_processed = float(eps_full) * float(p_norm)

                bounded_model = build_bounded_model(model_ori, dummy_input)

                unreachable, bestcase_l1_lower = certify_pair_l1_unreachable(
                    bounded_model=bounded_model,
                    model_ori=model_ori,
                    x_A_cpu=A["x_cpu"],
                    target_output_cpu=B["clean_output_cpu"],
                    eps_processed=eps_processed,
                )

                if unreachable:
                    max_unreachable_eps_full = eps_full
                    max_unreachable_eps_processed = eps_processed
                    bestcase_l1_lower_at_max = bestcase_l1_lower

            append_result_row(output_csv, {
                "A_path": A["path"],
                "B_path": B["path"],
                "clean_l1_A_to_B": clean_l1,
                "max_certified_unreachable_eps_full": (
                    max_unreachable_eps_full if max_unreachable_eps_full is not None else "None"
                ),
                "max_certified_unreachable_eps_processed": (
                    max_unreachable_eps_processed if max_unreachable_eps_processed is not None else "None"
                ),
                "P_norm": p_norm,
                "certified_bestcase_l1_lower_at_max_unreachable": (
                    bestcase_l1_lower_at_max if bestcase_l1_lower_at_max is not None else "None"
                ),
            })


# =========================================
# Main
# =========================================
def main():
    print("Loading dataset...")
    dataset = ImageFolderPerImage(
        DATA_DIR,
        raw_img_size=RAW_IMG_SIZE,
        resize=IN_DIM,
        channel=CHANNEL,
    )

    num_to_use = min(VERIFY_NUM_SAMPLE, len(dataset))
    dataset = Subset(dataset, list(range(num_to_use)))

    print("Building base model...")
    base_model = resnet(in_ch=CHANNEL, in_dim=IN_DIM)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    base_model.load_state_dict(state_dict)
    base_model.to(DEVICE)
    base_model.eval()

    print("Wrapping model with ReLU continuous output...")
    model = ContinuousHashModel(base_model).to(DEVICE)
    model.eval()

    dummy_input = torch.zeros(1, CHANNEL, IN_DIM, IN_DIM, device=DEVICE)

    print("Estimating preprocessing operator norm...")
    p_norm, config = preprocess_operator_norm(
        ORIGINAL_SIZE_OVERRIDE,
        device=DEVICE,
    )
    print(f"Estimated ||P||_2 = {p_norm:.6f}")
    print(f"Preprocess config: {config}")

    print("Running ordered-pair maximum certified unreachable radius computation...")
    run_ordered_pair_max_unreachable_streaming(
        model_ori=model,
        dataset=dataset,
        dummy_input=dummy_input,
        p_norm=p_norm,
        eps_full_list=EPSILON_LIST,
        output_csv=OUTPUT_CSV,
    )

    print(f"Done. Results written to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
