"""NeuralHash and KALAHash utilities based on ResNet-50 embeddings."""

from __future__ import annotations

import os

import numpy as np
from PIL import Image
import torch.nn.functional as F
import torch



NEURALHASH_KEY = "neuralhash"
KALAHASH_KEY = "kalahash"
DINOHASH_KEY = "dinohash"
HYBRIDHASH_KEY = "hybridhash"


SUPPORTED_HASH_TYPES = {NEURALHASH_KEY, KALAHASH_KEY, DINOHASH_KEY, HYBRIDHASH_KEY}

_DINO_HASHER_CACHE = {}
_HYBRID_HASHER_CACHE = {}
_HASH_PROJECTION_TENSOR_CACHE = {}
_IMAGENET_NORM_STATS_CACHE = {}

HASH_DEFAULT_THRESHOLDS = {
    NEURALHASH_KEY: 0.2,
    KALAHASH_KEY: 0.2,
    DINOHASH_KEY: 0.2,
    HYBRIDHASH_KEY: 0.2
}


NEURALHASH_DEFAULT_THRESHOLD = HASH_DEFAULT_THRESHOLDS[NEURALHASH_KEY]
KALAHASH_DEFAULT_THRESHOLD = HASH_DEFAULT_THRESHOLDS[KALAHASH_KEY]
DINOHASH_DEFAULT_THRESHOLD = HASH_DEFAULT_THRESHOLDS[DINOHASH_KEY]
HYBRIDHASH_DEFAULT_THRESHOLD = HASH_DEFAULT_THRESHOLDS[HYBRIDHASH_KEY]

_RESNET_MODEL = None
_RESNET_TRANSFORM = None

_NEURALHASH_PROJECTION = None
_KALAHASH_PROJECTION = None
_DINOHASH_IDENTITY_PROJECTION = None
_HYBRID_IDENTITY_PROJECTION = None

DEFAULT_LOAD_IMAGE_SIZE = (512, 512)
SOFT_BIT_ACCURACY_TEMPERATURE = 8.0


def _validate_hash_type(hash_type: str) -> str:
    key = str(hash_type).lower()
    if key not in SUPPORTED_HASH_TYPES:
        supported = ", ".join(sorted(SUPPORTED_HASH_TYPES))
        raise ValueError(f"Unsupported hash type '{hash_type}'. Supported: {supported}.")
    return key


def get_compute_device(device: str | None = None):
    """Resolve runtime torch device.

    Priority:
    1) explicit ``device`` argument,
    2) ``ROBUSTDEEPHASH_DEVICE`` environment variable,
    3) ``auto`` fallback (CUDA if available, else CPU).
    """
    import torch

    requested = (
        str(device).strip().lower()
        if device is not None
        else str(os.getenv("ROBUSTDEEPHASH_DEVICE", "auto")).strip().lower()
    )
    if requested in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _as_batched_rgb_tensor(image, device) -> torch.Tensor:
    """Convert a single RGB image to a float tensor batch in [0, 1]."""
    if isinstance(image, torch.Tensor):
        tensor = image.detach()
    else:
        tensor = torch.as_tensor(np.asarray(image))

    if tensor.ndim == 3:
        if tensor.shape[-1] == 3:
            tensor = tensor.permute(2, 0, 1)
        elif tensor.shape[0] != 3:
            raise ValueError(f"Expected RGB image with 3 channels, got shape {tuple(tensor.shape)}.")
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 4:
        if tensor.shape[-1] == 3:
            tensor = tensor.permute(0, 3, 1, 2)
        elif tensor.shape[1] != 3:
            raise ValueError(f"Expected batched RGB tensor with 3 channels, got shape {tuple(tensor.shape)}.")
    else:
        raise ValueError(f"Expected image tensor/array with 3 or 4 dimensions, got shape {tuple(tensor.shape)}.")

    if tensor.shape[0] != 1:
        raise ValueError("compute_hash_* helpers expect a single image at a time.")

    tensor = tensor.to(device=device, dtype=torch.float32)
    if tensor.numel() > 0 and (float(tensor.max()) > 1.0 or float(tensor.min()) < 0.0):
        tensor = tensor / 255.0
    return torch.clamp(tensor, 0.0, 1.0)


def _as_resized_rgb_array(image_array, size=DEFAULT_LOAD_IMAGE_SIZE) -> np.ndarray:
    array = np.asarray(image_array)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected RGB array with shape [H, W, 3], got {tuple(array.shape)}.")

    if np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if array.size > 0 and float(np.max(array)) <= 1.0 else 1.0
        array = np.clip(array * scale, 0.0, 255.0).round().astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8)

    image = Image.fromarray(array, mode="RGB")
    if size is not None:
        image = image.resize(size, _bilinear_resample())
    return np.asarray(image)


def _ensure_model_on_device(model, device):
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        return model
    if model_device != device:
        model.to(device)
    return model


def _bilinear_resample():
    return Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR


def load_rgb_image(image_path: str, size: tuple[int, int] = DEFAULT_LOAD_IMAGE_SIZE) -> Image.Image:
    """Load image as RGB and resize to a consistent resolution."""
    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB")
        if size is not None:
            rgb_image = rgb_image.resize(size, _bilinear_resample())
    return rgb_image


def load_rgb_array(
    image_path: str,
    size: tuple[int, int] = DEFAULT_LOAD_IMAGE_SIZE,
    dtype=np.float32,
    normalize: bool = False,
) -> np.ndarray:
    array = np.asarray(load_rgb_image(image_path, size=size), dtype=dtype)
    if normalize:
        array = array.astype(np.float32, copy=False) / 255.0
    return array


def _preprocess_resnet_tensor(tensor):
    """Preprocess tensor images for ResNet embedding with full-frame resizing."""
    import torch.nn.functional as F

    tensor = torch.clamp(tensor, 0.0, 1.0)
    tensor = F.interpolate(tensor, size=(224, 224), mode="bilinear", align_corners=False)
    mean, std = _imagenet_norm_tensors(device=tensor.device, dtype=tensor.dtype)
    return (tensor - mean) / std


def _build_projection(seed: int):
    rng = np.random.default_rng(seed)
    projection = rng.standard_normal((2048, 256), dtype=np.float32)
    projection /= np.linalg.norm(projection, axis=0, keepdims=True) + 1e-12
    return projection


def _imagenet_norm_tensors(device, dtype):
    key = (str(device), str(dtype))
    cached = _IMAGENET_NORM_STATS_CACHE.get(key)
    needs_refresh = cached is None
    if not needs_refresh:
        mean_cached, std_cached = cached
        needs_refresh = bool(
            getattr(mean_cached, "is_inference", lambda: False)()
            or getattr(std_cached, "is_inference", lambda: False)()
        )
    if needs_refresh:
        with torch.inference_mode(False):
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=dtype, device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], dtype=dtype, device=device).view(1, 3, 1, 1)
        cached = (mean, std)
        _IMAGENET_NORM_STATS_CACHE[key] = cached
    return cached


def _get_resnet_components():
    """Lazily initialize ResNet-50 feature extractor and projection matrices."""
    global _RESNET_MODEL, _RESNET_TRANSFORM, _NEURALHASH_PROJECTION, _KALAHASH_PROJECTION
    if _RESNET_MODEL is not None and _RESNET_TRANSFORM is not None:
        return _RESNET_MODEL, _RESNET_TRANSFORM, _NEURALHASH_PROJECTION, _KALAHASH_PROJECTION

    try:
        import torch
        from torchvision import models
        from torchvision.models import ResNet50_Weights
    except ImportError as exc:
        raise ImportError(
            "ResNet-based hash functions require torch and torchvision. "
            "Install them with: pip install torch torchvision"
        ) from exc

    weights = ResNet50_Weights.IMAGENET1K_V2
    try:
        backbone = models.resnet50(weights=weights)
        transform = weights.transforms()
    except Exception:
        rng_state = torch.random.get_rng_state()
        torch.manual_seed(2026)
        backbone = models.resnet50(weights=None)
        torch.random.set_rng_state(rng_state)
        from torchvision import transforms

        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    feature_extractor = torch.nn.Sequential(*list(backbone.children())[:-1])
    feature_extractor.eval()

    _RESNET_MODEL = feature_extractor
    _RESNET_TRANSFORM = transform
    _NEURALHASH_PROJECTION = _build_projection(seed=42)
    _KALAHASH_PROJECTION = _build_projection(seed=314159)
    return _RESNET_MODEL, _RESNET_TRANSFORM, _NEURALHASH_PROJECTION, _KALAHASH_PROJECTION


def _normalize_embedding(embedding):
    return embedding / (embedding.norm(dim=1, keepdim=True) + 1e-12)


def _embed_neuralhash_tensor(tensor_01, model):
    processed = _preprocess_resnet_tensor(tensor_01)
    embedding = model(processed).flatten(1)
    return _normalize_embedding(embedding)


def _embed_kalahash_tensor(tensor_01, model):
    """KALAHash-style embedding: global + local-view aggregation over ResNet features."""
    import torch
    import torch.nn.functional as F

    image = F.interpolate(torch.clamp(tensor_01, 0.0, 1.0), size=(256, 256), mode="bilinear", align_corners=False)
    crops = [
        image[:, :, 16:240, 16:240],
        image[:, :, :224, :224],
        image[:, :, :224, 32:256],
        image[:, :, 32:256, :224],
        image[:, :, 32:256, 32:256],
    ]
    multi_view_batch = torch.cat(crops, dim=0)
    processed = _preprocess_resnet_tensor(multi_view_batch)
    view_embeddings = _normalize_embedding(model(processed).flatten(1))

    global_view = view_embeddings[:1]
    local_views = view_embeddings[1:].mean(dim=0, keepdim=True)
    combined = 0.6 * global_view + 0.4 * local_views
    return _normalize_embedding(combined)


def _embed_dinohash_tensor(tensor_01):
    """DINOHash-style embedding: DINOv2 + PCA projection (Cached & Differentiable)."""
    global _DINO_HASHER_CACHE
    
    device = tensor_01.device
    model_name = "vitb14_reg" 
    cache_key = f"{model_name}_{device}"
    
    if cache_key not in _DINO_HASHER_CACHE:
        import sys
        sys.path.append('hashes')
        from dinohash import DINOHash
        _DINO_HASHER_CACHE[cache_key] = DINOHash(
            pca_dims=256, 
            model=model_name, 
            version="v2", 
            device=device
        )
    
    hasher = _DINO_HASHER_CACHE[cache_key]
    hasher.eval()

    x = F.interpolate(tensor_01, size=(224, 224), mode="bilinear", align_corners=False)
    mean, std = _imagenet_norm_tensors(device=x.device, dtype=x.dtype)
    x = (x - mean) / std

    with torch.set_grad_enabled(tensor_01.requires_grad):
        # DINOv2 백본 통과
        outs = hasher.dino(x) # 출력: [B, 768]

        target_in_dim = hasher.components_torch.shape[0] # 2048
        
        if outs.pooler_output is not None:
            outs = outs.pooler_output
        else:
            outs = outs.last_hidden_state[:, 0, :]
        current_dim = outs.shape[1]                      # 768
        
        if current_dim < target_in_dim:
            padding = torch.zeros((outs.shape[0], target_in_dim - current_dim), 
                                 device=outs.device, dtype=outs.dtype)
            outs = torch.cat([outs, padding], dim=1) 
        # ----------------------------

        # PCA(Centering + Matrix Multiplication)
        outs = outs - hasher.means_torch
        embedding = outs @ hasher.components_torch
        embedding = embedding[:, :hasher.pca_dims]

    # 4. 
    return _normalize_embedding(embedding)


def _embed_hybrid_tensor(tensor_01):
    """HybridHash (NesT-based) embedding: Multi-scale CNN + Transformer."""
    global _HYBRID_HASHER_CACHE
    device = tensor_01.device
    
    cache_key = f"hybrid_{device}"
    if cache_key not in _HYBRID_HASHER_CACHE:
        import sys
        sys.path.append('hashes/')
        from HybridHash import HybridHash

        hybrid_config = {
            "n_class": 1000,
            "img_size": 224,
            "patch_size": 4,
            "in_chans": 3,
            "bit": 256,
        }

        model = HybridHash(config=hybrid_config)

        current_dir = os.path.dirname(os.path.abspath(__file__))
        current_dir = os.path.join(current_dir, "hashes")
        weights_path = os.path.join(current_dir, "jx_nest_base-8bc41011.pth")
        try:
            checkpoint = torch.load(weights_path, map_location=device)
            state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
            model.load_state_dict(state_dict, strict=False)
            print(f"Successfully loaded HybridHash weights from {weights_path}")
        except Exception as e:
            print(f"Warning: Failed to load HybridHash weights: {e}")

        model.to(device).eval()
        _HYBRID_HASHER_CACHE[cache_key] = model

    hasher = _HYBRID_HASHER_CACHE[cache_key]

    x = F.interpolate(tensor_01, size=(224, 224), mode="bilinear", align_corners=False)

    mean, std = _imagenet_norm_tensors(device=x.device, dtype=x.dtype)
    x = (x - mean) / std

    
    with torch.set_grad_enabled(tensor_01.requires_grad):
        logits = hasher(x) 
        
    return _normalize_embedding(logits)

def _embed_tensor_raw(tensor_01, hash_type: str):
    key = _validate_hash_type(hash_type)
    if key == NEURALHASH_KEY:
        model, _transform, _nh_proj, _kh_proj = _get_resnet_components()
        model = _ensure_model_on_device(model, tensor_01.device)
        return _embed_neuralhash_tensor(tensor_01, model)

    if key == KALAHASH_KEY:
        model, _transform, _nh_proj, _kh_proj = _get_resnet_components()
        model = _ensure_model_on_device(model, tensor_01.device)
        return _embed_kalahash_tensor(tensor_01, model)

    if key == DINOHASH_KEY:
        return _embed_dinohash_tensor(tensor_01)

    if key == HYBRIDHASH_KEY:
        return _embed_hybrid_tensor(tensor_01)

    raise ValueError(f"Unsupported hash type '{hash_type}'.")
    

def _projection_for_hash(hash_type: str) -> np.ndarray:
    global _DINOHASH_IDENTITY_PROJECTION, _HYBRID_IDENTITY_PROJECTION

    key = _validate_hash_type(hash_type)
    if key == NEURALHASH_KEY:
        _model, _transform, neural_projection, _kala_projection = _get_resnet_components()
        return neural_projection

    if key == KALAHASH_KEY:
        _model, _transform, _neural_projection, kala_projection = _get_resnet_components()
        return kala_projection

    if key == DINOHASH_KEY:
        if _DINOHASH_IDENTITY_PROJECTION is None:
            _DINOHASH_IDENTITY_PROJECTION = np.eye(256, dtype=np.float32)
        return _DINOHASH_IDENTITY_PROJECTION

    if key == HYBRIDHASH_KEY:
        if _HYBRID_IDENTITY_PROJECTION is None:
            _HYBRID_IDENTITY_PROJECTION = np.eye(256, dtype=np.float32)
        return _HYBRID_IDENTITY_PROJECTION

    raise ValueError(f"Projection is not available for hash type '{hash_type}'.")


def hash_projection_tensor(hash_type: str, device, dtype):
    """Get hash projection matrix as a torch tensor on the requested device/dtype."""
    resolved_device = torch.device(device)
    cache_key = (_validate_hash_type(hash_type), str(resolved_device), str(dtype))
    cached = _HASH_PROJECTION_TENSOR_CACHE.get(cache_key)
    if cached is None or bool(getattr(cached, "is_inference", lambda: False)()):
        with torch.inference_mode(False):
            cached = torch.from_numpy(_projection_for_hash(hash_type)).to(device=resolved_device, dtype=dtype)
        _HASH_PROJECTION_TENSOR_CACHE[cache_key] = cached
    return cached


def hash_logits_from_embedding(embedding, hash_type: str, projection_tensor=None):
    """Project embedding to 256 hash logits before bit sign thresholding."""
    if projection_tensor is None:
        projection_tensor = hash_projection_tensor(hash_type, device=embedding.device, dtype=embedding.dtype)
    return embedding @ projection_tensor


def soft_bit_accuracy_from_logits(logits_a, logits_b, temperature: float = SOFT_BIT_ACCURACY_TEMPERATURE):
    """Differentiable surrogate for bit accuracy based on sign agreement."""
    import torch

    return torch.sigmoid(float(temperature) * logits_a * logits_b).mean()


def hard_bit_accuracy_from_logits(logits_a, logits_b):
    """Exact bit accuracy from hash logits sign agreement."""
    return ((logits_a * logits_b) > 0).to(dtype=logits_a.dtype).mean()


def embed_tensor(tensor_01, hash_type: str):
    """Compute a normalized embedding from an image tensor in [0,1]."""
    import torch

    key = _validate_hash_type(hash_type)
    return _embed_tensor_raw(torch.clamp(tensor_01, 0.0, 1.0), key)


def _embedding_to_hash_binary(embedding: np.ndarray, projection: np.ndarray) -> str:
    projected = embedding @ projection
    bits = (projected > 0).astype(np.uint8)
    return bits


def compute_hash_from_tensor(
    image_tensor: torch.Tensor,
    hash_type: str = NEURALHASH_KEY,
    device: str | torch.device | None = None,
):
    """Compute a deterministic 256-bit hash from a preloaded tensor image."""
    key = _validate_hash_type(hash_type)
    resolved_device = get_compute_device(device)
    tensor = _as_batched_rgb_tensor(image_tensor, resolved_device)

    with torch.inference_mode():
        if key == NEURALHASH_KEY:
            model, _transform, _neural_projection, _kala_projection = _get_resnet_components()
            model = _ensure_model_on_device(model, resolved_device)
            embedding_tensor = _embed_neuralhash_tensor(tensor, model)
        elif key == KALAHASH_KEY:
            model, _transform, _neural_projection, _kala_projection = _get_resnet_components()
            model = _ensure_model_on_device(model, resolved_device)
            embedding_tensor = _embed_kalahash_tensor(tensor, model)
        elif key == DINOHASH_KEY:
            embedding_tensor = _embed_dinohash_tensor(tensor)
        elif key == HYBRIDHASH_KEY:
            embedding_tensor = _embed_hybrid_tensor(tensor)
        else:
            raise NotImplementedError(f"compute_hash_from_tensor is not implemented for '{hash_type}'.")

        projection = _projection_for_hash(key)

    embedding = embedding_tensor.squeeze(0).cpu().numpy().astype(np.float32)
    return _embedding_to_hash_binary(embedding, projection), embedding


def compute_hash_from_array(
    image_array: np.ndarray,
    hash_type: str = NEURALHASH_KEY,
    device: str | torch.device | None = None,
    size: tuple[int, int] | None = DEFAULT_LOAD_IMAGE_SIZE,
):
    """Compute a deterministic 256-bit hash from a preloaded RGB array."""
    resolved_device = get_compute_device(device)
    resized_array = _as_resized_rgb_array(image_array, size=size)
    tensor = _as_batched_rgb_tensor(resized_array, resolved_device)
    return compute_hash_from_tensor(tensor, hash_type=hash_type, device=resolved_device)


def compute_hash(
    image_path: str,
    hash_type: str = NEURALHASH_KEY,
    device: str | torch.device | None = None,
):
    """Compute a deterministic 256-bit hash and return (hash_hex, embedding)."""
    image_array = load_rgb_array(image_path, normalize=False)
    return compute_hash_from_array(image_array=image_array, hash_type=hash_type, device=device, size=None)


def compute_neuralhash(image_path: str, device: str | torch.device | None = None):
    """Backward-compatible neuralhash helper."""
    return compute_hash(image_path=image_path, hash_type=NEURALHASH_KEY, device=device)


def compute_kalahash(image_path: str, device: str | torch.device | None = None):
    """KALAHash helper."""
    return compute_hash(image_path=image_path, hash_type=KALAHASH_KEY, device=device)


def compute_dinohash(image_path: str, device: str | torch.device | None = None):
    """DINOHash helper."""
    return compute_hash(image_path=image_path, hash_type=DINOHASH_KEY, device=device)


def compute_hybridhash(image_path: str, device: str | torch.device | None = None):
    """HybridHash helper."""
    return compute_hash(image_path=image_path, hash_type=HYBRIDHASH_KEY, device=device)


def _as_embedding(value) -> np.ndarray:
    return np.array(value, dtype=np.float32).flatten()


def _hamming_distance_bytes(hash1: bytes, hash2: bytes) -> int:
    xor_result = bytes(a ^ b for a, b in zip(hash1, hash2))
    return int(bin(int.from_bytes(xor_result, byteorder="big")).count("1"))


def compute_hash_distance(hash1, hash2, hash_type: str = NEURALHASH_KEY) -> float:
    """Compute hash distance. Uses cosine distance for embeddings when available."""
    _validate_hash_type(hash_type)

    if isinstance(hash1, np.ndarray) and isinstance(hash2, np.ndarray):
        h1 = _as_embedding(hash1)
        h2 = _as_embedding(hash2)
        denom = (np.linalg.norm(h1) * np.linalg.norm(h2)) + 1e-12
        return 1.0 - float(np.dot(h1, h2) / denom)

    if isinstance(hash1, bytes) and isinstance(hash2, bytes):
        return float(_hamming_distance_bytes(hash1, hash2))

    if isinstance(hash1, str) and isinstance(hash2, str):
        try:
            b1 = bytes.fromhex(hash1)
            b2 = bytes.fromhex(hash2)
            return float(_hamming_distance_bytes(b1, b2))
        except ValueError:
            return float(sum(c1 != c2 for c1, c2 in zip(hash1, hash2)))

    h1 = _as_embedding(hash1)
    h2 = _as_embedding(hash2)
    denom = (np.linalg.norm(h1) * np.linalg.norm(h2)) + 1e-12
    return 1.0 - float(np.dot(h1, h2) / denom)


def is_collision(distance: float, hash_type: str = NEURALHASH_KEY, threshold: float | None = None) -> bool:
    """Determine whether two hash values collide under the configured threshold."""
    key = _validate_hash_type(hash_type)
    use_threshold = HASH_DEFAULT_THRESHOLDS[key] if threshold is None else float(threshold)
    return float(distance) <= use_threshold
