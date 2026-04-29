import os
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from models.resnet import resnet
from models.resnet_v5 import resnet_v5


# =========================
# Hard-coded configuration
# =========================
SEED = 2024

DATA_TYPE = "mnist"   # choose from: "coco", "mnist", "nsfw"
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = str(REPO_ROOT / "COCO_dataset" / "coco_test")
MODEL_PATH = "saved_models/pdq_best_ep2.pth"
OUTPUT_CSV = "pdq_ep2.csv"

BATCH_SIZE = 1   # keep 1 to avoid OOM

# IMPORTANT:
# EPSILON_LIST is now interpreted as epsilon in FULL-RESOLUTION space.
EPSILON_LIST = list(np.arange(0, 0.51, 0.02))

# Certified evasion threshold from the original code
THRESHOLD = 90

# Supported image suffixes
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# =========================
# Reproducibility
# =========================
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)


# =========================
# Utility functions
# =========================
def post_photodna(x):
    return torch.relu(torch.round(x))


def post_pdq(x):
    labels = torch.relu(x) > 0.5
    return labels.int()


# =========================
# Directory-based dataset
# =========================
class ImageFolderNoCSV(Dataset):
    def __init__(self, root_dir, resize=64, mode="rgb"):
        self.root_dir = root_dir
        self.resize = resize
        self.mode = mode

        self.paths = []
        for p in Path(root_dir).rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS:
                self.paths.append(str(p))

        self.paths = sorted(self.paths)

        if len(self.paths) == 0:
            raise ValueError(f"No images found under directory: {root_dir}")

        if mode == "gray":
            self.transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((resize, resize)),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((resize, resize)),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        img = Image.open(img_path).resize((256,256)).convert("RGB")

        # if self.mode == "gray":
        #     img = img.convert("L")
        # else:
        #     img = img.convert("RGB")

        x = self.transform(img)

        dummy_label = 0
        return x, dummy_label


# =========================
# Dataset-dependent preprocess config
# =========================
def get_dataset_preprocess_config():
    """
    Matches build_model_and_loader().
    """
    if DATA_TYPE == "mnist":
        return {
            "mode": "gray",
            "resize": 28,
            "out_channels": 1,
        }
    else:
        return {
            "mode": "rgb",
            "resize": 64,
            "out_channels": 3,
        }


# =========================
# Matrix-free preprocessing operator P
# =========================
def preprocess_operator(x: torch.Tensor, config: dict) -> torch.Tensor:
    """
    Apply the linear preprocessing operator P to an input tensor x.

    Input:
        x: [1, C, H, W] float tensor in [0,1] scale

    Output:
        processed tensor after:
          - optional grayscale conversion
          - resize to target resolution

    Notes:
        - This models the tensor-space linear preprocessing.
        - Since ToTensor() converts uint8/[0,255] image values to [0,1],
          this operator assumes x is already in [0,1].
        - If you want a norm relative to raw [0,255] values, include an
          extra factor 1/255 outside this operator.
    """
    mode = config["mode"]
    resize = config["resize"]

    if x.ndim != 4:
        raise ValueError(f"Expected x to have shape [1,C,H,W], got {tuple(x.shape)}")

    if mode == "gray":
        if x.shape[1] == 3:
            x = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        elif x.shape[1] == 1:
            pass
        else:
            raise ValueError(f"Gray preprocessing expects 1 or 3 channels, got {x.shape[1]}")

    elif mode == "rgb":
        if x.shape[1] != 3:
            raise ValueError(f"RGB preprocessing expects 3 channels, got {x.shape[1]}")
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
    input_channels=None,
    num_power_iters: int = 50,
    tol: float = 1e-6,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """
    Estimate ||P||_2 for the dataset preprocessing operator P.

    Args:
        original_size:
            Either (H, W) or (C, H, W).
        input_channels:
            Optional if original_size is (H, W).
        num_power_iters:
            Power iteration count.
        tol:
            Early stopping tolerance.
        device:
            CPU or CUDA.

    Returns:
        sigma:
            Estimated spectral norm ||P||_2.
        config:
            Dataset preprocess config.
    """
    config = get_dataset_preprocess_config()

    if len(original_size) == 2:
        H, W = original_size
        if input_channels is None:
            input_channels = 1 if config["mode"] == "gray" else 3
        C = input_channels
    elif len(original_size) == 3:
        C, H, W = original_size
    else:
        raise ValueError("original_size must be (H, W) or (C, H, W)")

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


def convert_fullres_eps_to_processed_eps(
    eps_full: float,
    original_size,
    *,
    input_channels=None,
    num_power_iters: int = 50,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """
    Convert a full-resolution epsilon to a safe processed-space epsilon:
        eps_processed = ||P||_2 * eps_full
    """
    p_norm, config = preprocess_operator_norm(
        original_size=original_size,
        input_channels=input_channels,
        num_power_iters=num_power_iters,
        device=device,
    )
    eps_processed = float(eps_full) * float(p_norm)
    return eps_processed, p_norm, config


# =========================
# Core verification
# =========================
def get_evasion(model, val_dataloader, eps_processed, dummy_input, threshold=90):
    """
    eps_processed is the epsilon used by the verifier in processed space.
    """
    model.eval()
    evasion = 0
    num_samples = 0
    l = nn.L1Loss(reduction="none")

    bounded_model = BoundedModule(model, dummy_input, bound_opts={"conv_mode": "patches"})
    bounded_model.eval()

    with torch.no_grad():
        for _, data in enumerate(tqdm(val_dataloader, desc=f"eps_processed={eps_processed:.6f}")):
            try:
                x, _ = data
                x = x.cuda()

                ptb = PerturbationLpNorm(norm=2, eps=eps_processed)
                bounded_image = BoundedTensor(x, ptb)

                y_clean = post_pdq(bounded_model(x))
                # y_clean = post_photodna(bounded_model(x))

                lb, ub = bounded_model.compute_bounds(x=(bounded_image,), method="CROWN")

                post_lb = post_pdq(lb)
                post_ub = post_pdq(ub)
                # post_lb = post_photodna(lb)
                # post_ub = post_photodna(ub)

                loss_eva_lb = l(post_lb, y_clean)
                loss_eva_ub = l(post_ub, y_clean)

                worst_case_diff = torch.maximum(loss_eva_lb.sum(1), loss_eva_ub.sum(1))

                evasion += torch.sum(worst_case_diff >= threshold).item()
                num_samples += x.size(0)

            except RuntimeError as e:
                if "CUDA out of memory" in str(e):
                    print("Error: CUDA out of memory.")
                    break
                else:
                    raise

    if num_samples == 0:
        raise RuntimeError("No samples were processed.")

    evasion_rate = evasion / num_samples
    cner = 1.0 - evasion_rate

    print(f"Evasion Rate: {evasion_rate * 100:.2f}%")
    print(f"CNER: {cner * 100:.2f}%")

    return evasion_rate, cner


# =========================
# Build model / loader
# =========================
def build_model_and_loader():
    if DATA_TYPE == "mnist":
        resize = 28
        dummy_input = torch.zeros(1, 1, 28, 28).cuda()
        model = resnet(in_ch=1, in_dim=resize)
        dataset = ImageFolderNoCSV(DATA_DIR, resize=resize, mode="gray")
    else:
        resize = 64
        dummy_input = torch.zeros(1, 3, 64, 64).cuda()
        model = resnet_v5(num_classes=144, bn=True, input_dim=resize)
        dataset = ImageFolderNoCSV(DATA_DIR, resize=resize, mode="rgb")

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=True,
    )

    model_weights = torch.load(MODEL_PATH)
    model.load_state_dict(model_weights)
    model.cuda()
    model.eval()

    return model, dataloader, dummy_input, dataset


# =========================
# Helpers for original image size
# =========================
def infer_original_size_from_dataset(dataset):
    """
    Infer original input size from the first image file in the dataset.
    Returns (C, H, W) in the ORIGINAL full-resolution space.
    """
    if len(dataset.paths) == 0:
        raise ValueError("Dataset is empty.")

    first_path = dataset.paths[0]
    with Image.open(first_path) as img:
        config = get_dataset_preprocess_config()
        if config["mode"] == "gray":
            img = img.convert("L")
            return (1, img.height, img.width)
        else:
            img = img.convert("RGB")
            return (3, img.height, img.width)


# =========================
# Save results
# =========================
def save_results_to_csv(results, output_csv):
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epsilon_fullres",
            "epsilon_processed_used",
            "P_norm",
            "CNER",
        ])
        for eps_full, eps_processed, p_norm, cner in results:
            writer.writerow([eps_full, eps_processed, p_norm, cner])

    print(f"Saved results to {output_csv}")


# =========================
# Main
# =========================
def main():
    model, val_dataloader, dummy_input, dataset = build_model_and_loader()

    # original_size = infer_original_size_from_dataset(dataset)
    original_size = (3, 256, 256)
    

    p_norm, config = preprocess_operator_norm(
        original_size=original_size,
        num_power_iters=50,
    )

    print(f"Detected preprocessing config: {config}")
    print(f"Original image size: {original_size}")
    print(f"Estimated ||P||_2: {p_norm:.8f}")

    results = []
    for eps_full in EPSILON_LIST:
        eps_processed = eps_full * p_norm

        print(
            f"eps_full={eps_full:.6f}  ->  eps_processed={eps_processed:.6f}"
        )

        _, cner = get_evasion(
            model=model,
            val_dataloader=val_dataloader,
            eps_processed=eps_processed,
            dummy_input=dummy_input,
            threshold=THRESHOLD,
        )

        results.append((eps_full, eps_processed, p_norm, cner))

    save_results_to_csv(results, OUTPUT_CSV)


if __name__ == "__main__":
    main()
