"""
DINO-based perceptual hashing with Python-3.9-compatible model loading.

This version avoids torch.hub for DINOv2 because the upstream repo may use
Python-3.10-only syntax. Instead, it loads DINO models through Hugging Face
Transformers.

Supported model name mappings:
    vits14      -> facebook/dinov2-small
    vitb14      -> facebook/dinov2-base
    vitl14      -> facebook/dinov2-large
    vitg14      -> facebook/dinov2-giant

    vits14_reg  -> facebook/dinov2-with-registers-small
    vitb14_reg  -> facebook/dinov2-with-registers-base
    vitl14_reg  -> facebook/dinov2-with-registers-large
    vitg14_reg  -> facebook/dinov2-with-registers-giant

For version == "v3", this file still uses AutoModel as in your original code.
"""

import os
import sys
from typing import List, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoModel


def _resolve_device(device: Union[str, torch.device]) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _model_name_to_hf_repo(model: str, version: str) -> str:
    """
    Map your local model names to Hugging Face model ids.
    """
    v2_map = {
        "vits14": "facebook/dinov2-small",
        "vitb14": "facebook/dinov2-base",
        "vitl14": "facebook/dinov2-large",
        "vitg14": "facebook/dinov2-giant",
        "vits14_reg": "facebook/dinov2-with-registers-small",
        "vitb14_reg": "facebook/dinov2-with-registers-base",
        "vitl14_reg": "facebook/dinov2-with-registers-large",
        "vitg14_reg": "facebook/dinov2-with-registers-giant",
    }

    v3_map = {
        "vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
        "vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "vit7b16": "facebook/dinov3-vit7b16-pretrain-lvd1689m",
    }

    if version == "v2":
        if model not in v2_map:
            raise ValueError(
                "Unsupported DINOv2 model '{}'. Supported: {}".format(
                    model, sorted(v2_map.keys())
                )
            )
        return v2_map[model]

    if version == "v3":
        if model not in v3_map:
            raise ValueError(
                "Unsupported DINOv3 model '{}'. Supported: {}".format(
                    model, sorted(v3_map.keys())
                )
            )
        return v3_map[model]

    raise ValueError("Unsupported version '{}'. Use 'v2' or 'v3'.".format(version))


class DINOHash(nn.Module):
    def __init__(
        self,
        pca_dims: int = 96,
        model: str = "vits14_reg",
        version: str = "v2",
        prod_mode: bool = True,
        random_hyperplanes: bool = False,
        device: Union[str, torch.device] = "cuda",
        pca_root: str = "/home/nus/nan/pHash/neuralHashes/hashes",
    ):
        super().__init__()

        self.pca_dims = pca_dims
        self.model = model
        self.prod_mode = prod_mode
        self.device = _resolve_device(device)
        self.version = version
        self.pca_root = pca_root

        hf_repo = _model_name_to_hf_repo(model, version)

        # Use Hugging Face AutoModel instead of torch.hub to avoid Python 3.10-only
        # syntax in the upstream DINOv2 repo.
        self.dino = AutoModel.from_pretrained(hf_repo).to(self.device)
        self.dino.eval()

        for param in self.dino.parameters():
            param.requires_grad = False

        self.embed_dim = int(getattr(self.dino.config, "hidden_size"))

        if random_hyperplanes:
            g = torch.Generator(device="cuda")
            g.manual_seed(pca_dims)

            self.components_torch = torch.randn(
                (self.embed_dim, self.pca_dims),
                generator=g,
                dtype=torch.float32,
            ).to(self.device)

            self.means_torch = torch.zeros(
                (self.embed_dim,),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            means_path = os.path.join(
                self.pca_root,
                "dino{}_{}_means.npy".format(version, model),
            )
            pca_path = os.path.join(
                self.pca_root,
                "dino{}_{}_PCA.npy".format(version, model),
            )

            means = np.load(means_path)
            components = np.load(pca_path).T

            self.means_torch = torch.from_numpy(means).to(self.device).float()
            self.components_torch = torch.from_numpy(components).to(self.device).float()

            if self.means_torch.ndim != 1:
                if self.means_torch.shape[0] == 1:
                    self.means_torch = self.means_torch.squeeze()
                else:
                    raise ValueError(
                        "Expected means to be 1D, got shape {}".format(
                            tuple(self.means_torch.shape)
                        )
                    )

            if self.components_torch.ndim != 2:
                raise ValueError(
                    "Expected PCA components to be 2D, got shape {}".format(
                        tuple(self.components_torch.shape)
                    )
                )

            if self.means_torch.shape[0] != self.components_torch.shape[0]:
                raise ValueError(
                    "Dimension mismatch: means has shape {}, components has shape {}".format(
                        tuple(self.means_torch.shape),
                        tuple(self.components_torch.shape),
                    )
                )

    def load_model(self, path: str) -> None:
        state = torch.load(path, map_location=self.device)
        self.dino.load_state_dict(state, strict=True)

    def _forward_backbone(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Return a [B, D] embedding from the backbone.
        """
        outputs = self.dino(pixel_values=pixel_values)

        # Prefer pooler_output if available and not None.
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            feats = outputs.pooler_output
        else:
            # Otherwise use CLS token from last_hidden_state.
            if not hasattr(outputs, "last_hidden_state"):
                raise RuntimeError("Model output has neither pooler_output nor last_hidden_state.")
            feats = outputs.last_hidden_state[:, 0, :]

        if feats.ndim != 2:
            raise RuntimeError(
                "Expected backbone features of shape [B, D], got {}".format(
                    tuple(feats.shape)
                )
            )

        return feats

    def hash(
        self,
        image_arrays: Union[np.ndarray, List[Image.Image], List[str], torch.Tensor],
        differentiable: bool = False,
        c: int = 1,
        logits: bool = False,
        l2_normalize: bool = False,
    ) -> torch.Tensor:
        wrapper = torch.enable_grad if differentiable else torch.no_grad

        # Convert inputs to a tensor batch [B, 3, H, W]
        if isinstance(image_arrays, np.ndarray):
            image_arrays = torch.from_numpy(image_arrays)

        if isinstance(image_arrays, list):
            if len(image_arrays) == 0:
                raise ValueError("image_arrays is an empty list")

            if isinstance(image_arrays[0], Image.Image):
                image_arrays = torch.stack([preprocess(im) for im in image_arrays], dim=0)
            elif isinstance(image_arrays[0], str):
                image_arrays = torch.stack(
                    [preprocess(Image.open(im).convert("RGB")) for im in image_arrays],
                    dim=0,
                )
            else:
                raise TypeError(
                    "Unsupported list element type: {}".format(type(image_arrays[0]))
                )

        if not isinstance(image_arrays, torch.Tensor):
            raise TypeError(
                "image_arrays must be a numpy array, a torch tensor, a list of PIL images, or a list of paths"
            )

        if image_arrays.ndim == 3:
            image_arrays = image_arrays.unsqueeze(0)

        if image_arrays.ndim != 4:
            raise ValueError(
                "Expected image tensor of shape [B, C, H, W], got {}".format(
                    tuple(image_arrays.shape)
                )
            )

        image_arrays = image_arrays.to(self.device, dtype=torch.float32)

        with wrapper():
            image_arrays = normalize(image_arrays)

            outs = self._forward_backbone(image_arrays)

            if outs.shape[1] != self.means_torch.shape[0]:
                raise RuntimeError(
                    "Backbone output dim ({}) does not match PCA mean dim ({}). "
                    "This usually means your PCA files were generated from a different model."
                    .format(outs.shape[1], self.means_torch.shape[0])
                )

            outs = outs - self.means_torch
            outs = outs @ self.components_torch
            outs = outs[:, : self.pca_dims]

            if l2_normalize:
                outs = F.normalize(outs, dim=1)

            outs = outs * c

            if not logits:
                if differentiable:
                    outs = torch.sigmoid(outs)
                else:
                    outs = outs >= 0

        if self.prod_mode:
            return [Hash(out) for out in outs]

        return outs


class Hash:
    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor.detach().cpu()
        self.array = self.tensor.numpy()

        if self.tensor.dtype == torch.bool:
            bits = self.tensor.to(torch.int32)
        else:
            bits = (self.tensor > 0).to(torch.int32)

        flat_bits = bits.reshape(-1).tolist()
        self.string = "".join(str(int(x)) for x in flat_bits)
        self.hex = hex(int(self.string, 2))

    def to_hex(self) -> str:
        return self.hex

    def to_string(self) -> str:
        return self.string

    def to_pytorch(self) -> torch.Tensor:
        return self.tensor

    def to_numpy(self) -> np.ndarray:
        return self.array


normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

preprocess = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]
)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python dinohash.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    image = Image.open(image_path).convert("RGB")

    dinohash = DINOHash(
        pca_dims=256,
        model="vitb14_reg",
        version="v2",
        prod_mode=True,
        device="cuda" if torch.cuda.is_available() else "cpu",
    ).hash

    hash_tensor = dinohash([image])[0].hex
    print("Perceptual hash:", hash_tensor)