from __future__ import annotations

import numpy as np


def _normalize(image: np.ndarray) -> np.ndarray:
    # 데이터 타입이 정수형(uint8)이면 확실하게 255로 나눕니다.
    if np.issubdtype(image.dtype, np.integer):
        return image.astype(np.float64) / 255.0
    
    # 이미 float인 경우 0~1 범위를 강제합니다.
    image = image.astype(np.float64)
    if image.max() > 1.0: # 혹시 float인데 0~255인 경우 대응
        image = image / 255.0
    return np.clip(image, 0.0, 1.0)

def l2_norm(original: np.ndarray, modified: np.ndarray) -> float:
    """
    Computes L2 norm over all pixels and channels using normalized [0,1] values.
    """
    a = _normalize(original)
    b = _normalize(modified)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    diff = a - b
    return float(np.sqrt(np.sum(diff * diff)))


def linf_norm(original: np.ndarray, modified: np.ndarray) -> float:
    """
    Computes L-infinity norm over all pixels and channels using normalized [0,1] values.
    """
    a = _normalize(original)
    b = _normalize(modified)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a - b)))
