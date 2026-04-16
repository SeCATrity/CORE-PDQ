from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

from config import DATASETS_SUBSET_DIR

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class ImageDataset:
    root_dir: Path
    subset: Optional[str] = None

    def __post_init__(self) -> None:
        if self.subset:
            self.data_dir = (self.root_dir / self.subset).resolve()
        else:
            self.data_dir = self.root_dir.resolve()

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.data_dir}")

        self.files: List[Path] = self._collect_files(self.data_dir)

    def _collect_files(self, base: Path) -> List[Path]:
        files = [p for p in base.rglob("*") if p.suffix.lower() in IMAGE_EXTS][:100]
        return sorted(files)
    
    def __get_item__(self,idx):
        path = self.files[idx]
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        image_array = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_id = path.relative_to(self.root_dir).as_posix()
        return image_id, image_array 

    def __iter__(self) -> Iterator[Tuple[str, np.ndarray]]:
        for path in self.files:
            image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                continue
            image_array = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image_id = path.relative_to(self.root_dir).as_posix()
            yield image_id, image_array

    def __len__(self) -> int:
        return len(self.files)


def load_dataset(subset: Optional[str] = None) -> ImageDataset:
    return ImageDataset(DATASETS_SUBSET_DIR, subset=subset)
