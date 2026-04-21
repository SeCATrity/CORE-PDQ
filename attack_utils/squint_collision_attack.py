from __future__ import annotations

import os
import random
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from PIL import Image

import sys
sys.path.append('../')
import deep_hash_wrapper as hash_utils

try:
    from .grad_estimation import BBGradBase, NaturalEvolutionStrategy
except Exception as exc:
    BBGradBase = None
    NaturalEvolutionStrategy = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

# Keep the original workaround from the uploaded paper script.
torch.hub._validate_not_a_forked_repo = lambda a, b, c: True


ArrayLike = Union[np.ndarray, torch.Tensor]
SUPPORTED_HASH_TYPES = [
    "pdq",
    "rdpdq",
    "phash",
    "rdphash",
    "neuralhash",
    "kalahash",
    "dinohash",
    "hybridhash",
]


@dataclass
class CollisionAttackConfig:
    hash_type: str = "pdq"
    steps: int = 100
    epsilon: float = 0.0
    num_evals: int = 50
    delta: float = 100.0
    alpha: float = 5.0
    use_nes: bool = True
    momentum: float = 0.0
    low_chroma_noise: bool = True
    double_grad: bool = True
    relative_distances: bool = True
    random_start: bool = False
    query_budget: Optional[int] = None
    device: Optional[str] = None
    random_seed: int = 2026

    @classmethod
    def with_defaults_for_hash(cls, hash_type: str, **overrides: Any) -> "CollisionAttackConfig":
        hash_type = str(hash_type).lower()
        cfg = cls(hash_type=hash_type)

        if hash_type == "pdq":
            cfg.delta = 100.0
            cfg.alpha = 5.0
            cfg.momentum = 0.0
            cfg.epsilon = 85.0
        elif hash_type == "rdpdq":
            cfg.delta = 100.0
            cfg.alpha = 5.0
            cfg.momentum = 0.0
            cfg.epsilon = 88.0
        elif hash_type == "phash":
            cfg.delta = 100.0
            cfg.alpha = 5.0
            cfg.momentum = 0.0
            cfg.epsilon = 85.0
        elif hash_type == "rdphash":
            cfg.delta = 100.0
            cfg.alpha = 5.0
            cfg.momentum = 0.0
            cfg.epsilon = 88.0
        elif hash_type in {"neuralhash", "kalahash", "dinohash", "hybridhash"}:
            cfg.delta = 1.0
            cfg.alpha = 0.5
            cfg.momentum = 0.0
            cfg.epsilon = 0.0
        else:
            raise ValueError(f"Unsupported hash_type: {hash_type}")

        for key, value in overrides.items():
            if value is not None:
                setattr(cfg, key, value)
        return cfg


class HashModel:
    def __init__(self, hash_type: str, device: str = "cpu") -> None:
        hash_type = str(hash_type).lower()
        if hash_type not in SUPPORTED_HASH_TYPES:
            raise ValueError(
                f"Unsupported hash_type: {hash_type}. Expected one of {SUPPORTED_HASH_TYPES}."
            )

        self.hash_type = hash_type
        self.device = device
        self.is_classical_hash = self.hash_type in ["pdq", "rdpdq", "phash", "rdphash"]
        self.evaluator = None

        if self.is_classical_hash:
            import sys

            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(current_dir)
            if project_root not in sys.path:
                sys.path.insert(0, project_root)

            from hash_wrapper import PDQ, pHash

            if self.hash_type == "pdq":
                self.evaluator = PDQ(
                    (128, 128),
                    redistribute=False,
                    key=" ",
                    drop_DC=False,
                    Q_path=None,
                )
            elif self.hash_type == "rdpdq":
                self.evaluator = PDQ(
                    (128, 128),
                    redistribute=True,
                    key=" ",
                    drop_DC=True,
                    Q_path="../grid_search_results_v1/PDQ_512_1000_noDC_imagenet/global_best_R.npy",
                )
            elif self.hash_type == "phash":
                self.evaluator = pHash(
                    (128, 128),
                    redistribute=False,
                    key=" ",
                    drop_DC=False,
                    Q_path=None,
                )
            elif self.hash_type == "rdphash":
                self.evaluator = pHash(
                    (128, 128),
                    redistribute=True,
                    key=" ",
                    drop_DC=True,
                    Q_path="../grid_search_results_v1/pHash_512_1000_noDC_imagenet/global_best_R.npy",
                )

    def _to_uint8_hwc_rgb(self, image: Any) -> np.ndarray:
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        else:
            image = np.asarray(image)

        if image.ndim != 3:
            raise ValueError(f"Expected 3D image, got shape {image.shape}")

        # CHW -> HWC
        if image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
            image = np.transpose(image, (1, 2, 0))

        if image.shape[-1] != 3:
            raise ValueError(f"Expected RGB image with 3 channels, got shape {image.shape}")

        if np.issubdtype(image.dtype, np.floating):
            min_val = float(image.min()) if image.size else 0.0
            max_val = float(image.max()) if image.size else 0.0
            if min_val >= 0.0 and max_val <= 1.0:
                image = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
            else:
                image = np.clip(np.round(image), 0, 255).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)

        return image

    def _to_float_chw_tensor(self, image: Any) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            x = image.detach().clone()
        else:
            x = torch.from_numpy(np.asarray(image))

        if x.ndim != 3:
            raise ValueError(f"Expected 3D image, got shape {tuple(x.shape)}")

        # HWC -> CHW
        if x.shape[-1] in (1, 3) and x.shape[0] not in (1, 3):
            x = x.permute(2, 0, 1)

        if x.shape[0] not in (1, 3):
            raise ValueError(f"Expected [C,H,W], got {tuple(x.shape)}")

        x = x.float()
        if x.max() > 1.0:
            x = x / 255.0

        return x

    def _compute_bits_classical(self, image: Any) -> np.ndarray:
        image_hwc = self._to_uint8_hwc_rgb(image)
        processed_img = self.evaluator.downsample(image_hwc, use_matrix=False)
        digest, _ = self.evaluator.compute_digest(processed_img, use_matrix=False)
        return np.asarray(digest, dtype=bool)

    def _compute_bits_neural(self, image: Any) -> torch.Tensor:
        x = self._to_float_chw_tensor(image).unsqueeze(0).to(self.device)

        embedding = hash_utils.embed_tensor(x, self.hash_type)
        projection_tensor = hash_utils.hash_projection_tensor(
            self.hash_type,
            device=embedding.device,
            dtype=embedding.dtype,
        )
        logits = hash_utils.hash_logits_from_embedding(
            embedding,
            self.hash_type,
            projection_tensor=projection_tensor,
        ).squeeze(0)

        return (logits > 0).to(dtype=torch.bool).detach().cpu()

    def compute_bits(self, image: Any):
        if self.is_classical_hash:
            return self._compute_bits_classical(image)
        return self._compute_bits_neural(image)

    def predict(self, images: Any) -> np.ndarray:
        if isinstance(images, torch.Tensor):
            x = images.detach().cpu()
        else:
            x = np.asarray(images)

        if x.ndim == 3:
            batch = [x]
        elif x.ndim == 4:
            batch = [x[i] for i in range(x.shape[0])]
        else:
            raise ValueError(
                f"Expected image or image batch with 3 or 4 dims, got shape {x.shape}"
            )

        outputs = [np.asarray(self.compute_bits(img), dtype=bool).reshape(-1) for img in batch]
        return np.stack(outputs, axis=0)


class _HashFnAdapter:
    """
    Adapter for the SQUINT gradient-estimation code.
    Returns a torch tensor shaped [1, 1, D].
    """

    def __init__(self, model: HashModel) -> None:
        self.model = model

    def __call__(self, image: Any) -> torch.Tensor:
        bits = self.model.compute_bits(image)

        if isinstance(bits, torch.Tensor):
            h = bits.detach().clone().float().cpu()
        else:
            h = torch.as_tensor(np.asarray(bits), dtype=torch.float32)

        return h.reshape(1, 1, -1)  # [1, 1, D]


def _require_dependencies() -> None:
    if _IMPORT_ERROR is not None or BBGradBase is None or NaturalEvolutionStrategy is None:
        raise ImportError(
            "Could not import squint collision dependencies. "
            "Make sure squint_src.grad_estimation is available in your environment."
        ) from _IMPORT_ERROR


def _resolve_device(device: Optional[str]) -> str:
    if device is not None:
        return str(device)
    return "cuda:1" if torch.cuda.is_available() else "cpu"


def _set_global_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_tensor_bchw(image: Any, device: str) -> torch.Tensor:
    if isinstance(image, torch.Tensor):
        tensor = image.detach().clone().float()
    else:
        arr = np.asarray(image)
        tensor = torch.from_numpy(arr).float()

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(-1)

    if tensor.ndim == 3 and tensor.shape[-1] in (1, 3):
        tensor = tensor.permute(2, 0, 1)
    elif tensor.ndim == 3 and tensor.shape[0] in (1, 3):
        pass
    elif tensor.ndim != 4:
        raise ValueError(f"Unsupported image shape: {tuple(tensor.shape)}")

    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)

    if tensor.max() > 1.0:
        tensor = tensor / 255.0

    tensor = tensor.clamp(0.0, 1.0)
    return tensor.to(device)


def _to_uint8_hwc(image: torch.Tensor) -> np.ndarray:
    x = image.detach().cpu()
    if x.ndim == 4:
        x = x.squeeze(0)
    if x.ndim != 3:
        raise ValueError(f"Expected CHW image, got shape {tuple(x.shape)}")

    if x.shape[0] in (1, 3):
        x = x.permute(1, 2, 0)

    x = (x.clamp(0.0, 1.0) * 255.0).round().byte().numpy()
    if x.shape[-1] == 1:
        x = x.squeeze(-1)
    return x


def _to_pil_from_tensor(image: torch.Tensor) -> Image.Image:
    return Image.fromarray(_to_uint8_hwc(image))


def _compute_hashes(hash_fn, imgs: torch.Tensor) -> torch.Tensor:
    """
    Build batched hashes with shape [B, 1, 1, D].
    """
    hashes = []
    for img in imgs:
        pil = _to_pil_from_tensor(img)
        h = hash_fn(pil)

        if not isinstance(h, torch.Tensor):
            h = torch.as_tensor(h, dtype=torch.float32)

        h = h.float()
        if h.ndim != 3:
            h = h.reshape(1, 1, -1)

        hashes.append(h)

    return torch.stack(hashes, dim=0)  # [B, 1, 1, D]


def _hash_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.dist(a.float(), b.float(), p=1)


def _l2_norm_float01(a: Any, b: Any) -> float:
    a_t = _to_tensor_bchw(a, device="cpu").reshape(-1)
    b_t = _to_tensor_bchw(b, device="cpu").reshape(-1)
    return float(torch.linalg.vector_norm(a_t - b_t, ord=2))


@torch.no_grad()
def run_attack(
    *,
    source_image_path: Optional[str],
    source_image_tensor: Optional[ArrayLike],
    target_image_path: Optional[str],
    target_image_tensor: Optional[ArrayLike],
    hash_type: str,
    output_path: str,
    epsilon: float,
    steps: int,
    alpha: float,
    delta: float,
    num_evals: int,
    use_nes: bool,
    momentum: float,
    low_chroma_noise: bool,
    double_grad: bool,
    relative_distances: bool,
    random_start: bool,
    query_budget: Optional[int],
    device: Optional[str] = None,
    random_seed: Optional[int] = None,
    progress_callback=None,
) -> Dict[str, Any]:
    del source_image_path, target_image_path
    del progress_callback  # keep same visible behavior as squint_evasion.py

    _require_dependencies()

    if source_image_tensor is None:
        raise ValueError("source_image_tensor is required for squint collision attack")
    if target_image_tensor is None:
        raise ValueError("target_image_tensor is required for squint collision attack")

    torch_device = "cuda:1" if torch.cuda.is_available() else "cpu"
    _set_global_seed(random_seed)

    source = _to_tensor_bchw(source_image_tensor, torch_device)
    target = _to_tensor_bchw(target_image_tensor, torch_device)

    model = HashModel(hash_type=hash_type, device=torch_device)
    hash_fn = _HashFnAdapter(model)

    target_hash = _compute_hashes(hash_fn, target).to(torch_device)
    source_hash = _compute_hashes(hash_fn, source).to(torch_device)

    if random_start:
        adv = torch.randint(high=255, size=source.shape, device=source.device).float() / 255.0
    else:
        adv = source.clone()

    estimator_cls = NaturalEvolutionStrategy if use_nes else BBGradBase
    estimator = estimator_cls(
        hash_fn,
        delta,
        pool=None,
        reduction="sum",
        use_momentum=momentum,
        grad_eps=alpha,
        normalize=not use_nes,
        low_chroma_noise=low_chroma_noise,
        double_grad=double_grad,
        relative_distances=relative_distances,
    )

    best_adv = adv.clone()
    best_distance = float("inf")
    best_cur_hash = source_hash.clone()
    queries = 0
    success = False
    history = []

    for step_idx in range(int(steps)):
        adv, dist_hashes, cur_hashes = estimator(adv, target_hash, int(num_evals))
        cur_distance = float(dist_hashes.mean().item())
        queries += int(num_evals)
        history.append(cur_distance)

        if cur_distance < best_distance:
            best_distance = cur_distance
            best_adv = adv.clone()
            best_cur_hash = cur_hashes.clone()

        if query_budget is not None and queries >= int(query_budget):
            break

        if best_distance <= float(epsilon):
            success = True
            break

    if not success and best_distance <= float(epsilon):
        success = True

    adv_image = _to_uint8_hwc(best_adv)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    Image.fromarray(adv_image).save(output_path)

    final_l2 = float(torch.dist(best_adv, source, p=2).item())
    final_source_distance = float(_hash_distance(source_hash, best_cur_hash).item())
    final_target_distance = float(_hash_distance(target_hash, best_cur_hash).item())

    return {
        "adv_image": adv_image,
        "adv_image_tensor": best_adv.detach().cpu(),
        "success": success,
        "best_distance": best_distance,
        "queries": queries,
        "source_distance": final_source_distance,
        "target_distance": final_target_distance,
        "final_l2": final_l2,
        "threshold": float(epsilon),
        "hash_type": str(hash_type).lower(),
        "attack_name": "squint_collision_nes" if use_nes else "squint_collision_bb",
        "history": history,
        "output_path": output_path,
    }


def squint_attack(
    source_image_path: Optional[str],
    output_path: Optional[str],
    hash_type: str,
    epsilon: float,
    steps: int,
    alpha: float,
    progress_callback,
    *,
    reference_bits,
    reference_image_path: Optional[str],
    reference_image_tensor=None,
    init_image_path: Optional[str],
    score_mode: str = "distance",
    query_budget: Optional[int] = None,
    nes_samples: int = 0,
    nes_sigma: float = 0.0,
    device: Optional[str] = None,
    random_seed: Optional[int] = None,
    align_to_budget: bool = False,
    source_image_tensor=None,
    init_image_tensor=None,
    attack_mode: str = "collision",
    target_image_path: Optional[str] = None,
    target_image_tensor=None,
    threshold: Optional[float] = None,
    delta: Optional[float] = None,
    momentum: Optional[float] = None,
    low_chroma_noise: bool = True,
    double_grad: bool = True,
    relative_distances: bool = True,
    random_start: bool = False,
    use_nes: bool = True,
    num_evals: int = 50,
    num_cpu: Optional[int] = None,
) -> Dict[str, Any]:
    del reference_bits, reference_image_path, reference_image_tensor
    del init_image_path, init_image_tensor
    del score_mode, nes_samples, nes_sigma, align_to_budget
    del threshold, num_cpu

    if attack_mode.lower() != "collision":
        raise ValueError(
            f"This wrapper only supports attack_mode='collision'. Got {attack_mode!r}."
        )

    if source_image_tensor is None and source_image_path is None:
        raise ValueError("Either source_image_tensor or source_image_path must be provided.")
    if target_image_tensor is None and target_image_path is None:
        raise ValueError("Either target_image_tensor or target_image_path must be provided.")

    cfg = CollisionAttackConfig.with_defaults_for_hash(
        hash_type,
        epsilon=float(epsilon),
        steps=int(steps),
        alpha=float(alpha),
        delta=delta,
        momentum=momentum,
        query_budget=query_budget,
        low_chroma_noise=low_chroma_noise,
        double_grad=double_grad,
        relative_distances=relative_distances,
        random_start=random_start,
        use_nes=use_nes,
        num_evals=int(num_evals),
        device=device,
        random_seed=2026 if random_seed is None else int(random_seed),
    )

    if source_image_tensor is None:
        source_image_tensor = np.array(Image.open(source_image_path).convert("RGB"), dtype=np.uint8)
    if target_image_tensor is None:
        target_image_tensor = np.array(Image.open(target_image_path).convert("RGB"), dtype=np.uint8)

    if output_path is None:
        tmpdir_obj = tempfile.TemporaryDirectory()
        output_path = os.path.join(tmpdir_obj.name, f"collision_{hash_type}_{attack_mode}.png")
    else:
        tmpdir_obj = None
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    result = run_attack(
        source_image_path=source_image_path,
        source_image_tensor=source_image_tensor,
        target_image_path=target_image_path,
        target_image_tensor=target_image_tensor,
        hash_type=hash_type,
        output_path=output_path,
        epsilon=cfg.epsilon,
        steps=cfg.steps,
        alpha=cfg.alpha,
        delta=cfg.delta,
        num_evals=cfg.num_evals,
        use_nes=cfg.use_nes,
        momentum=cfg.momentum,
        low_chroma_noise=cfg.low_chroma_noise,
        double_grad=cfg.double_grad,
        relative_distances=cfg.relative_distances,
        random_start=cfg.random_start,
        query_budget=cfg.query_budget,
        device=cfg.device,
        random_seed=cfg.random_seed,
        progress_callback=progress_callback,
    )

    # Match squint_evasion.py behavior:
    # only notify completion once at the end.
    if progress_callback is not None:
        progress_callback(steps, steps)

    final_l2 = _l2_norm_float01(source_image_tensor, result["adv_image"])

    out = {
        "adv_image": result["adv_image"],
        "best_distance": float(result["best_distance"]),
        "queries": int(result["queries"]),
        "final_l2": float(final_l2),
        "success": bool(result["success"]),
        "output_path": result["output_path"],
        "source_distance": float(result["source_distance"]),
        "target_distance": float(result["target_distance"]),
        "threshold": float(result["threshold"]),
        "attack_name": result["attack_name"],
        "history": result["history"],
    }

    if tmpdir_obj is not None:
        out["tmp_output_path"] = output_path

    return out