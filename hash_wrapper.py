from __future__ import annotations
import numpy as np
import cv2
import scipy.sparse as sp
import hashlib
from typing import Union
import torch
import torch.nn.functional as F
import sys
from hashes.CertPhash.train_verify.models.resnet import resnet
from hashes.CertPhash.train_verify.models.resnet_v5 import resnet_v5
import torchvision.transforms as transforms
from hashes.CertPhash.train_verify.auto_LiRPA import BoundedModule
import scipy
import base64
from PIL import Image


def _resolve_optional_device(device):
    requested = "auto" if device is None else str(device).strip().lower()
    if requested in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved = torch.device(requested)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return resolved


def _torch_midpoint_median(values: torch.Tensor) -> torch.Tensor:
    flat = values.reshape(-1)
    sorted_vals, _ = torch.sort(flat)
    n = sorted_vals.numel()
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0

# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# 1. Core Engines (사수님의 직접 만든 클래스 유지)
class pHash:
    def __init__(self, img_size=(128,128),redistribute=True,key="This is the key!",drop_DC=True,Q_path=None, device=None):
        '''
        drop_DC = True: we only redistribute 63 DCT coefficients (excluding DC component)
        drop_DC = False: we distribute all the 64 DCT coefficients
        '''
        self.key, self.Q_path = key, Q_path
        self.WIDTH, self.HEIGHT = img_size
        self.redistribute, self.drop_DC = redistribute, drop_DC
        self.device = _resolve_optional_device(device)
        self._weight_tensor_cache = {}
        self.build_grayscale_matrix()
        self.build_lanczos_resize_matrix()
        self.P = (self.G @ self.R).tocsr()
        self.build_dct_matrix()
        self.compute_W()

    def _get_weight_tensor(self, device):
        cache_key = str(device)
        cached = self._weight_tensor_cache.get(cache_key)
        if cached is None:
            weight_matrix = self.W.toarray() if sp.issparse(self.W) else np.asarray(self.W)
            cached = torch.as_tensor(weight_matrix, dtype=torch.float64, device=device)
            self._weight_tensor_cache[cache_key] = cached
        return cached
    # ----------------------------------------------------------------------------------------------------------  
    def build_grayscale_matrix(self, weights=(0.299, 0.587, 0.114), order="channel_major"):
        H, W = 32, 32
        n = H * W
        wR, wG, wB = weights
    
        rows, cols, data = [], [], []
    
        if order == "channel_major":
            # vec = [R(:); G(:); B(:)]
            baseR = 0
            baseG = n
            baseB = 2 * n
    
            for idx in range(n):
                rows.extend([idx, idx, idx])
                cols.extend([baseR + idx, baseG + idx, baseB + idx])
                data.extend([wR, wG, wB])
    
        elif order == "interleaved":
            # vec = [R0,G0,B0, R1,G1,B1, ...]
            for idx in range(n):
                rows.extend([idx, idx, idx])
                cols.extend([3 * idx + 0, 3 * idx + 1, 3 * idx + 2])
                data.extend([wR, wG, wB])
    
        else:
            raise ValueError("order must be 'channel_major' or 'interleaved'")
    
        self.G = sp.csr_matrix(
            (np.asarray(data, dtype=np.float64),
             (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
            shape=(n, 3 * n),
        )   
    # ----------------------------------------------------------------------------------------------------------  
    def build_lanczos_resize_matrix(self, H_out=32, W_out=32, a=4, align_corners=False, antialias=False):
        H_in, W_in = int(self.HEIGHT), int(self.WIDTH)
    
        def coord_map(xo, Wo, Wi):
            if align_corners:
                return 0.0 if Wo == 1 else xo * (Wi - 1) / (Wo - 1)
            else:
                return (xo + 0.5) * (Wi / Wo) - 0.5
    
        def sinc(x: float) -> float:
            if x == 0.0:
                return 1.0
            px = np.pi * x
            return float(np.sin(px) / px)
    
        def lanczos_base(x: float, a_: int) -> float:
            ax = abs(x)
            if ax >= a_:
                return 0.0
            return sinc(x) * sinc(x / a_)
    
        def lanczos_kernel(t: float, a_: int, scale: float) -> float:
            # scale = out/in
            if (not antialias) or scale >= 1.0:
                return lanczos_base(t, a_)
            # anti-aliased downsampling kernel (your original)
            return scale * lanczos_base(scale * t, a_)
    
        def build_1d(Wi: int, Wo: int, a_: int) -> sp.csr_matrix:
            scale = Wo / Wi  # out/in
            support = (a_ / scale) if (antialias and scale < 1.0) else a_
    
            rows, cols, data = [], [], []
            for xo in range(Wo):
                x = coord_map(xo, Wo, Wi)
    
                x0 = int(np.floor(x - support + 1))
                x1 = int(np.floor(x + support))
    
                acc = {}
                wsum = 0.0
                for xi in range(x0, x1 + 1):
                    w = lanczos_kernel(x - xi, a_, scale)
                    if w == 0.0:
                        continue
                    xi_clamped = min(max(xi, 0), Wi - 1)
                    acc[xi_clamped] = acc.get(xi_clamped, 0.0) + w
                    wsum += w
    
                if wsum == 0.0:
                    # fallback to nearest
                    xi_nn = min(max(int(round(x)), 0), Wi - 1)
                    rows.append(xo); cols.append(xi_nn); data.append(1.0)
                    continue
    
                inv = 1.0 / wsum
                for xi_clamped, w in acc.items():
                    rows.append(xo)
                    cols.append(xi_clamped)
                    data.append(w * inv)
    
            A = sp.csr_matrix(
                (np.asarray(data, np.float64),
                 (np.asarray(rows, np.int64), np.asarray(cols, np.int64))),
                shape=(Wo, Wi),
            )
            A.sum_duplicates()
            A.sort_indices()
            return A
    
        Wx = build_1d(W_in, W_out, a)  # (W_out, W_in)
        Wy = build_1d(H_in, H_out, a)  # (H_out, H_in)
    
        # Row-major vec: vec(out) = (Wy ⊗ Wx) vec(in)
        R1 = sp.kron(Wy, Wx, format="csr")  # (H_out*W_out, H_in*W_in)
        R1.sum_duplicates()
        R1.sort_indices()
    
        # RGB lift for CHW flattening
        self.R = sp.block_diag((R1, R1, R1), format="csr")
        
    # ----------------------------------------------------------------------------------------------------------
    def build_dct_matrix(self, k=32, c=8):
        k, c = int(k), int(c)
        j, i = np.arange(k), np.arange(k)
        M = np.cos((np.pi / k) * (j[None, :] + 0.5) * i[:, None]).astype(np.float64)
        M[0, :] *= 1.0 / np.sqrt(k); M[1:, :] *= np.sqrt(2.0 / k)
        Mv, Mu = M[:c, :], M[:c, :]
        A_full = sp.csr_matrix(np.kron(Mu, Mv))
        self.W = A_full

    # ----------------------------------------------------------------------------------------------------------  
    def sample_Q(self, dimension=64, Q_path=None, key=None):
        if key is None:
            key = self.key
        if Q_path is None:
            Q_path = self.Q_path
            
        if Q_path is not None:
            self.Q = np.load(Q_path)   
        else:
            key_bytes = key.encode("utf-8")
            digest = hashlib.sha256(key_bytes).digest()
            seed_u32 = np.frombuffer(digest, dtype=np.uint32)
            rng = np.random.default_rng(np.random.SeedSequence(seed_u32.tolist()))

            if self.drop_DC:
                # Only mix the non-DC subspace (dimension-1)
                d = dimension - 1
                Z = rng.standard_normal((d, d), dtype=np.float64)
                Q, R = np.linalg.qr(Z)
                diag = np.diag(R)
                s = np.sign(diag)
                s[s == 0] = 1.0
                Q = Q * s  # make QR deterministic up to sign

                # Build block-diagonal Q_full that keeps DC fixed
                Q_full = np.eye(dimension, dtype=np.float64)
                Q_full[1:, 1:] = Q
                self.Q = Q_full
            else:
                # Mix all coefficients
                Z = rng.standard_normal((dimension, dimension), dtype=np.float64)
                Q, R = np.linalg.qr(Z)
                diag = np.diag(R)
                s = np.sign(diag)
                s[s == 0] = 1.0
                self.Q = Q * s

    # ----------------------------------------------------------------------------------------------------------  
    def compute_W(self):
        if self.redistribute:
            self.sample_Q(dimension=self.W.shape[0])
            self.W = self.Q @ self.W
    
    # ----------------------------------------------------------------------------------------------------------  
    def downsample(self, img, use_matrix = False):
        '''img: rgb image (array)'''
        if use_matrix:
            vec_img = img.transpose(2,0,1).reshape(-1)
            luma = self.P @ vec_img
            luma = luma.reshape((32,32))
        else:
            luma = cv2.resize(
                img,
                (32, 32),
                interpolation=cv2.INTER_LANCZOS4
            )
            luma = cv2.cvtColor(luma, cv2.COLOR_RGB2GRAY)
        return luma
    # ----------------------------------------------------------------------------------------------------------  
    def compute_digest(self, img, use_matrix=False):
        # [과거 로직 준수] 입력 이미지는 이미 uint8 luma 상태여야 함
        '''img: grayscale 32x32 image (array)
           return_DC: whether to make the DC component 0 (facilitate R training excluding DC)
        '''
        if self.device is not None:
            img_tensor = torch.as_tensor(img, dtype=torch.float64, device=self.device)
            vec_img = img_tensor.reshape(-1)
            norm_vec_img = vec_img / 255.0
            coefficients = self._get_weight_tensor(self.device) @ norm_vec_img
            thresh = _torch_midpoint_median(coefficients)
            return (
                (coefficients > thresh).to(torch.uint8).cpu().numpy(),
                coefficients.detach().cpu().numpy(),
            )

        if use_matrix:
            vec_img = img.reshape(-1)
            norm_vec_img = (vec_img / 255.0).astype(np.float64)
            coefficients = self.W @ norm_vec_img
            thresh = np.median(coefficients)
        else:
            img = img / 255.0
            X = scipy.fftpack.dct(
                                  scipy.fftpack.dct(img, axis=0, norm="ortho"),
                                  axis=1,
                                  norm="ortho"
                                  )
            coefficients = X[:8,:8].flatten()
            thresh = np.median(coefficients)
            if self.redistribute:
                coefficients = self.Q @ coefficients
                thresh = np.median(coefficients)
            
        return (coefficients > thresh).astype(np.uint8), coefficients

# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
class PDQ:
    def __init__(self, img_size, redistribute=True, key="This is the key!", drop_DC=True, Q_path=None, device=None):
        self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR = 128
        self.PDQ_NUM_JAROSZ_XY_PASSES = 2
        self.key, self.Q_path = key, Q_path
        self.WIDTH, self.HEIGHT = img_size
        self.redistribute, self.drop_DC = redistribute, drop_DC
        self.device = _resolve_optional_device(device)
        self._preprocess_tensor_cache = {}
        self._weight_tensor_cache = {}
        self._box_index_cache = {}
        self._decimation_index_cache = {}
        self.build_thumbnail_matrix()
        self.build_grayscale_matrix()
        self.build_downsample_matrix()
        self.P = self.D @ self.G @ self.T_thumb
        self.build_dct_matrix()
        self.compute_W()

    def _get_weight_tensor(self, device):
        cache_key = str(device)
        cached = self._weight_tensor_cache.get(cache_key)
        if cached is None:
            weight_matrix = self.W.toarray() if sp.issparse(self.W) else np.asarray(self.W)
            cached = torch.as_tensor(weight_matrix, dtype=torch.float64, device=device)
            self._weight_tensor_cache[cache_key] = cached
        return cached

    def _get_preprocess_tensor(self, device):
        cache_key = str(device)
        cached = self._preprocess_tensor_cache.get(cache_key)
        if cached is None:
            preprocess_matrix = self.P.toarray() if sp.issparse(self.P) else np.asarray(self.P)
            cached = torch.as_tensor(preprocess_matrix, dtype=torch.float64, device=device)
            self._preprocess_tensor_cache[cache_key] = cached
        return cached

    def _get_box_indices_torch(self, length: int, window_size: int, device):
        cache_key = (int(length), int(window_size), str(device))
        cached = self._box_index_cache.get(cache_key)
        if cached is None:
            indices = torch.arange(length, device=device, dtype=torch.long)
            half = (int(window_size) + 2) // 2
            left_radius = int(window_size) - half
            right_radius = half - 1
            start = torch.clamp(indices - left_radius, min=0)
            end = torch.clamp(indices + right_radius, max=length - 1)
            lengths = (end - start + 1).to(dtype=torch.float32)
            cached = (start, end, lengths)
            self._box_index_cache[cache_key] = cached
        return cached

    def _get_decimation_indices_torch(self, length: int, device):
        cache_key = (int(length), str(device))
        cached = self._decimation_index_cache.get(cache_key)
        if cached is None:
            positions = torch.arange(64, device=device, dtype=torch.float32) + 0.5
            cached = torch.clamp((positions * float(length) / 64.0).to(dtype=torch.long), max=length - 1)
            self._decimation_index_cache[cache_key] = cached
        return cached

    def _box_filter_rows_torch(self, image: torch.Tensor, window_size: int) -> torch.Tensor:
        start, end, lengths = self._get_box_indices_torch(image.shape[1], window_size, image.device)
        prefix = torch.cumsum(image, dim=1)
        prefix = torch.cat(
            [torch.zeros((image.shape[0], 1), device=image.device, dtype=image.dtype), prefix],
            dim=1,
        )
        sums = prefix[:, end + 1] - prefix[:, start]
        return sums / lengths.to(device=image.device, dtype=image.dtype).unsqueeze(0)

    def _box_filter_cols_torch(self, image: torch.Tensor, window_size: int) -> torch.Tensor:
        start, end, lengths = self._get_box_indices_torch(image.shape[0], window_size, image.device)
        prefix = torch.cumsum(image, dim=0)
        prefix = torch.cat(
            [torch.zeros((1, image.shape[1]), device=image.device, dtype=image.dtype), prefix],
            dim=0,
        )
        sums = prefix[end + 1, :] - prefix[start, :]
        return sums / lengths.to(device=image.device, dtype=image.dtype).unsqueeze(1)

    def _thumbnail_size_cuda(self, height: int, width: int, max_size=(512, 512)):
        max_width, max_height = max_size
        if width <= max_width and height <= max_height:
            return height, width

        scale = min(max_width / float(width), max_height / float(height))
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        return resized_height, resized_width

    def downsample_cuda(self, rgb: np.ndarray | torch.Tensor) -> torch.Tensor:
        if torch.is_tensor(rgb):
            image_tensor = rgb.detach()
        else:
            image_tensor = torch.as_tensor(np.asarray(rgb))

        if image_tensor.ndim != 3 or image_tensor.shape[-1] != 3:
            raise ValueError(f"Expected RGB image of shape (H,W,3), got {tuple(image_tensor.shape)}")

        if image_tensor.dtype == torch.uint8:
            image_tensor = image_tensor.to(device=self.device, dtype=torch.float32) / 255.0
        else:
            image_tensor = image_tensor.to(device=self.device, dtype=torch.float32)
            if image_tensor.numel() > 0 and (float(image_tensor.max()) > 1.0 or float(image_tensor.min()) < 0.0):
                image_tensor = image_tensor / 255.0

        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
        input_height, input_width = image_tensor.shape[-2:]
        target_height, target_width = self._thumbnail_size_cuda(input_height, input_width)

        if (target_height, target_width) != (input_height, input_width):
            image_tensor = F.interpolate(
                image_tensor,
                size=(target_height, target_width),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )

        luma = (
            0.299 * image_tensor[:, 0, :, :]
            + 0.587 * image_tensor[:, 1, :, :]
            + 0.114 * image_tensor[:, 2, :, :]
        ).squeeze(0)

        work_height, work_width = int(luma.shape[0]), int(luma.shape[1])
        ws_r = max(1, (work_width + self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR - 1) // self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR)
        ws_c = max(1, (work_height + self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR - 1) // self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR)

        filtered = luma
        for _ in range(self.PDQ_NUM_JAROSZ_XY_PASSES):
            filtered = self._box_filter_rows_torch(filtered, ws_r)
            filtered = self._box_filter_cols_torch(filtered, ws_c)

        row_indices = self._get_decimation_indices_torch(work_height, filtered.device)
        col_indices = self._get_decimation_indices_torch(work_width, filtered.device)
        return filtered.index_select(0, row_indices).index_select(1, col_indices)
        
    # ----------------------------------------------------------------------------------------------------------
    def build_thumbnail_matrix(self, max_size=(512,512)):
        H = int(self.HEIGHT)
        W = int(self.WIDTH)

        # determine Pillow thumbnail output size
        from PIL import Image
        dummy = Image.new("RGB",(W,H))
        dummy.thumbnail(max_size)

        W2, H2 = dummy.size

        self.THUMB_HEIGHT = H2
        self.THUMB_WIDTH = W2

        # 1D bicubic matrices
        Ax = self._build_resize_1d_matrix_bicubic(W, W2)
        Ay = self._build_resize_1d_matrix_bicubic(H, H2)

        # row-major resize
        R2 = sp.kron(Ay, Ax, format="csr")   # (H2W2 , HW)

        # channel-major lift
        self.T_thumb = sp.block_diag((R2, R2, R2), format="csr")
    
    # ----------------------------------------------------------------------------------------------------------
    def _cubic_kernel(self, x: float, a: float = -0.5) -> float:
        """
        Keys cubic kernel.
        a = -0.5 is the common Catmull-Rom / bicubic-style choice.

        This is a good linear model for Pillow BICUBIC resizing.
        """
        ax = abs(x)
        if ax < 1:
            return (a + 2) * ax**3 - (a + 3) * ax**2 + 1
        elif ax < 2:
            return a * ax**3 - 5*a * ax**2 + 8*a * ax - 4*a
        else:
            return 0.0
        
    # ----------------------------------------------------------------------------------------------------------
    def build_grayscale_matrix(self, weights=(0.299,0.587,0.114)):
        H = self.THUMB_HEIGHT
        W = self.THUMB_WIDTH
        n = H * W

        wR, wG, wB = weights

        I = sp.eye(n, format="csr")

        self.G = sp.hstack((wR*I, wG*I, wB*I), format="csr")
        
    # ----------------------------------------------------------------------------------------------------------
    def _build_resize_1d_matrix_bicubic(self, Win: int, Wout: int, align_corners: bool = False) -> sp.csr_matrix:
        """
        Build a 1D bicubic resize matrix A of shape (Wout, Win), using half-pixel mapping.
        """
        if Win <= 0 or Wout <= 0:
            raise ValueError("Win and Wout must be positive")

        def coord_map(xo, Wo, Wi):
            if align_corners:
                return 0.0 if Wo == 1 else xo * (Wi - 1) / (Wo - 1)
            else:
                return (xo + 0.5) * (Wi / Wo) - 0.5

        rows, cols, data = [], [], []

        for xo in range(Wout):
            x = coord_map(xo, Wout, Win)

            # bicubic support radius = 2
            x0 = int(np.floor(x)) - 1
            x1 = int(np.floor(x)) + 2

            acc = {}
            wsum = 0.0

            for xi in range(x0, x1 + 1):
                w = self._cubic_kernel(x - xi)
                if w == 0.0:
                    continue

                # clamp boundary
                xi_clamped = min(max(xi, 0), Win - 1)
                acc[xi_clamped] = acc.get(xi_clamped, 0.0) + w
                wsum += w

            if wsum == 0.0:
                xi_nn = min(max(int(round(x)), 0), Win - 1)
                rows.append(xo)
                cols.append(xi_nn)
                data.append(1.0)
            else:
                inv = 1.0 / wsum
                for xi_clamped, w in acc.items():
                    rows.append(xo)
                    cols.append(xi_clamped)
                    data.append(w * inv)

        A = sp.csr_matrix(
            (np.asarray(data, dtype=np.float64),
             (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
            shape=(Wout, Win),
        )
        A.sum_duplicates()
        A.sort_indices()
        return A
    
    # ----------------------------------------------------------------------------------------------------------
    def _build_pdq_box1d_matrix(self, n: int, fullWindowSize: int) -> sp.csr_matrix:
        """
        Exact sparse matrix form of _pdq_box1d(vec, fullWindowSize).

        Returns B of shape (n, n) such that:
            out = B @ vec
        """
        ws = int(fullWindowSize)
        if ws <= 0:
            raise ValueError("fullWindowSize must be >= 1")
        if n == 0:
            return sp.csr_matrix((0, 0), dtype=np.float64)
        if ws > n:
            ws = n

        half = (ws + 2) // 2
        phase_1 = half - 1
        phase_2 = ws - half + 1
        phase_3 = n - ws
        phase_4 = half - 1

        rows, cols, data = [], [], []

        row = 0

        # Phase 2: increasing window
        # row k uses input [0 .. phase_1 + k], uniform weight 1/len
        for k in range(phase_2):
            start = 0
            end = phase_1 + k
            length = end - start + 1
            w = 1.0 / length
            rows.extend([row] * length)
            cols.extend(range(start, end + 1))
            data.extend([w] * length)
            row += 1

        # Phase 3: full window slides
        # first full window was already written in the last row of phase 2: [0 .. ws-1]
        # now rows are [1..ws], [2..ws+1], ..., [n-ws .. n-1]
        for t in range(phase_3):
            start = t + 1
            end = t + ws
            length = ws
            w = 1.0 / length
            rows.extend([row] * length)
            cols.extend(range(start, end + 1))
            data.extend([w] * length)
            row += 1

        # Phase 4: decreasing window
        # rows are [n-ws+1 .. n-1], [n-ws+2 .. n-1], ...
        for u in range(phase_4):
            start = n - ws + 1 + u
            end = n - 1
            length = end - start + 1
            w = 1.0 / length
            rows.extend([row] * length)
            cols.extend(range(start, end + 1))
            data.extend([w] * length)
            row += 1

        assert row == n, f"Internal error: built {row} rows, expected {n}"

        B = sp.csr_matrix(
            (np.asarray(data, dtype=np.float64),
             (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
            shape=(n, n),
        )
        B.sum_duplicates()
        B.sort_indices()
        return B

    # ----------------------------------------------------------------------------------------------------------
    def build_downsample_matrix(self):
        H = int(self.THUMB_HEIGHT)
        W = int(self.THUMB_WIDTH)

        ws_r = int((W + self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR - 1) /
                   self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR)
        ws_c = int((H + self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR - 1) /
                   self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR)

        ws_r = max(1, ws_r)
        ws_c = max(1, ws_c)

        B_row = self._build_pdq_box1d_matrix(W, ws_r)
        B_col = self._build_pdq_box1d_matrix(H, ws_c)

        Op_row = sp.kron(sp.eye(H,format="csr"), B_row)
        Op_col = sp.kron(B_col, sp.eye(W,format="csr"))

        Op_xy = Op_col @ Op_row

        F = sp.eye(H*W,format="csr")
        for _ in range(self.PDQ_NUM_JAROSZ_XY_PASSES):
            F = Op_xy @ F

        # center decimation
        rows_h,cols_h,data_h=[],[],[]
        for i in range(64):
            ini = min(int(((i+0.5)*H)/64),H-1)
            rows_h.append(i)
            cols_h.append(ini)
            data_h.append(1.0)

        D_h = sp.csr_matrix((data_h,(rows_h,cols_h)),shape=(64,H))

        rows_w,cols_w,data_w=[],[],[]
        for j in range(64):
            inj = min(int(((j+0.5)*W)/64),W-1)
            rows_w.append(j)
            cols_w.append(inj)
            data_w.append(1.0)

        D_w = sp.csr_matrix((data_w,(rows_w,cols_w)),shape=(64,W))

        D_dec = sp.kron(D_h,D_w)

        self.D = D_dec @ F

    # ----------------------------------------------------------------------------------------------------------
    def _pdq_box1d(self, vec: np.ndarray, fullWindowSize: int) -> np.ndarray:
        """
        Exact translation of PDQHasher.box1DFloat for stride=1.
        Border handling: variable window size (no padding/reflect).
        """
        vec = np.asarray(vec, dtype=np.float64)
        n = vec.shape[0]
        ws = int(fullWindowSize)
        if ws <= 0:
            raise ValueError("fullWindowSize must be >= 1")
        if n == 0:
            return vec.copy()
        if ws > n:
            ws = n

        half = (ws + 2) // 2  # 7->4, 8->5, etc.
        phase_1 = half - 1
        phase_2 = ws - half + 1
        phase_3 = n - ws
        phase_4 = half - 1

        out = np.empty(n, dtype=np.float64)

        li = 0  # left index
        ri = 0  # right index
        oi = 0  # output index
        s = 0.0
        cur = 0  # current window size

        # Phase 1: accumulate, no writes
        for _ in range(phase_1):
            s += vec[ri]
            cur += 1
            ri += 1

        # Phase 2: initial writes with increasing window
        for _ in range(phase_2):
            s += vec[ri]
            cur += 1
            out[oi] = s / cur
            ri += 1
            oi += 1

        # Phase 3: writes with full window
        for _ in range(phase_3):
            s += vec[ri]
            s -= vec[li]
            out[oi] = s / cur
            li += 1
            ri += 1
            oi += 1

        # Phase 4: final writes with decreasing window
        for _ in range(phase_4):
            s -= vec[li]
            cur -= 1
            out[oi] = s / cur
            li += 1
            oi += 1

        return out

    # ----------------------------------------------------------------------------------------------------------
    def _box_along_rows(self, img: np.ndarray, ws_row: int) -> np.ndarray:
        H, W = img.shape
        out = np.empty_like(img, dtype=np.float64)
        for i in range(H):
            out[i, :] = self._pdq_box1d(img[i, :], ws_row)
        return out

    # ----------------------------------------------------------------------------------------------------------
    def _box_along_cols(self, img: np.ndarray, ws_col: int) -> np.ndarray:
        H, W = img.shape
        out = np.empty_like(img, dtype=np.float64)
        for j in range(W):
            out[:, j] = self._pdq_box1d(img[:, j], ws_col)
        return out

    # ----------------------------------------------------------------------------------------------------------
    def downsample(self, rgb: np.ndarray, use_matrix=False) -> np.ndarray:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image of shape (H,W,3), got {rgb.shape}")
        can_use_precomputed_matrix = (
            rgb.shape[0] == int(self.HEIGHT) and rgb.shape[1] == int(self.WIDTH)
        )

        if self.device is not None and not use_matrix:
            out = self.downsample_cuda(rgb).detach().cpu().numpy().astype(np.float64, copy=False)
        elif self.device is not None and can_use_precomputed_matrix:
            x = torch.as_tensor(rgb, dtype=torch.float64, device=self.device)
            x = x.permute(2, 0, 1).reshape(-1) / 255.0
            z = self._get_preprocess_tensor(self.device) @ x
            out = z.reshape(64, 64).detach().cpu().numpy()
        elif use_matrix and can_use_precomputed_matrix:
            x = rgb.transpose(2,0,1).reshape(-1)
            x = x/255
            z = self.P @ x
            out = z.reshape(64, 64)
        else:
            pil = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
            pil.thumbnail((512, 512))
            # Convert to PIL for consistent RGB channel handling

            arr = np.asarray(pil, dtype=np.float64)/255
            h, w = arr.shape[0], arr.shape[1]

            # BT.601 luma. :contentReference[oaicite:2]{index=2}
            Y = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

            # Jarosz window sizes: ceil(dimension / 128). :contentReference[oaicite:3]{index=3}
            ws_r = int((w + self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR - 1) / self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR)
            ws_c = int((h + self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR - 1) / self.PDQ_JAROSZ_WINDOW_SIZE_DIVISOR)
            ws_r = max(1, ws_r)
            ws_c = max(1, ws_c)

            # Jarosz tent filter: X,Y,X,Y passes (nreps=2). :contentReference[oaicite:4]{index=4}
            filtered = Y
            for _ in range(self.PDQ_NUM_JAROSZ_XY_PASSES):
                filtered = self._box_along_rows(filtered, ws_r)
                filtered = self._box_along_cols(filtered, ws_c)

            # Decimate centers exactly like PDQ decimateFloat. :contentReference[oaicite:5]{index=5}
            out = np.empty((64, 64), dtype=np.float64)
            for i in range(64):
                ini = int(((i + 0.5) * h) / 64)
                if ini >= h:
                    ini = h - 1
                for j in range(64):
                    inj = int(((j + 0.5) * w) / 64)
                    if inj >= w:
                        inj = w - 1
                    out[i, j] = filtered[ini, inj]

        return out

    # ----------------------------------------------------------------------------------------------------------
    def build_dct_matrix(self, k=64, c=16):
        k, c = int(k), int(c)
        j, i = np.arange(k), np.arange(k)
        M = np.cos((np.pi / k) * (j[None, :] + 0.5) * i[:, None]).astype(np.float64)
        M[0, :] *= 1.0 / np.sqrt(k); M[1:, :] *= np.sqrt(2.0 / k)
        Mv, Mu = M[:c, :], M[:c, :]
        A_full = sp.csr_matrix(np.kron(Mu, Mv))
        self.W = A_full

    # ----------------------------------------------------------------------------------------------------------
    def sample_Q(
        self,
        dimension=256,
        key=None,
        Q_path=None,
        mode="dense",
        block_size=8,
        num_anchors=3,
        anchor_first=True,
    ):
        if key is None:
            key = self.key
        if Q_path is None:
            Q_path = self.Q_path

        if Q_path is not None:
            self.Q = np.load(Q_path)
            return

        key_bytes = key.encode("utf-8")
        digest = hashlib.sha256(key_bytes).digest()
        seed_u32 = np.frombuffer(digest, dtype=np.uint32)
        rng = np.random.default_rng(np.random.SeedSequence(seed_u32.tolist()))

        def _random_orthogonal_block(size: int) -> np.ndarray:
            Z = rng.standard_normal((size, size), dtype=np.float64)
            Q, R = np.linalg.qr(Z)
            diag = np.diag(R)
            s = np.sign(diag)
            s[s == 0] = 1.0
            return Q * s

        def _sample_sparse_block_orthogonal(d: int) -> np.ndarray:
            if d <= 1:
                return np.eye(d, dtype=np.float64)

            if num_anchors <= 0:
                raise ValueError("num_anchors must be >= 1")

            k = min(num_anchors, d)

            if anchor_first:
                anchors = list(range(k))
            else:
                anchors = rng.choice(d, size=k, replace=False).tolist()

            anchor_set = set(anchors)
            nonanchors = [i for i in range(d) if i not in anchor_set]

            groups = {a: [a] for a in anchors}

            shuffled = nonanchors.copy()
            rng.shuffle(shuffled)

            for idx, coord in enumerate(shuffled):
                a = anchors[idx % k]
                groups[a].append(coord)

            blocks = []
            for a in anchors:
                coords = groups[a]
                rng.shuffle(coords)

                if a in coords:
                    coords.remove(a)
                coords = [a] + coords

                start = 0
                while start < len(coords):
                    subcoords = coords[start:start + block_size]
                    blocks.append(subcoords)
                    start += block_size

            perm = [i for block in blocks for i in block]
            if sorted(perm) != list(range(d)):
                raise RuntimeError("Permutation construction failed.")

            invperm = np.empty(d, dtype=int)
            invperm[perm] = np.arange(d)

            Q_perm = np.zeros((d, d), dtype=np.float64)
            offset = 0
            for block in blocks:
                b = len(block)
                Qb = _random_orthogonal_block(b)
                Q_perm[offset:offset + b, offset:offset + b] = Qb
                offset += b

            return Q_perm[invperm][:, invperm]

        if self.drop_DC:
            d = dimension - 1

            if mode == "dense":
                Q_sub = _random_orthogonal_block(d)
            elif mode == "sparse_block":
                Q_sub = _sample_sparse_block_orthogonal(d)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            Q_full = np.eye(dimension, dtype=np.float64)
            Q_full[1:, 1:] = Q_sub
            self.Q = Q_full
        else:
            if mode == "dense":
                self.Q = _random_orthogonal_block(dimension)
            elif mode == "sparse_block":
                self.Q = _sample_sparse_block_orthogonal(dimension)
            else:
                raise ValueError(f"Unknown mode: {mode}")

    # ----------------------------------------------------------------------------------------------------------
    def compute_W(self):
        if self.redistribute:
            self.sample_Q()
            self.W = self.Q @ self.W

    # ----------------------------------------------------------------------------------------------------------
    def compute_digest(self, img, use_matrix=False):
        # [과거 로직 준수] 입력 이미지는 이미 uint8 luma 상태여야 함
        '''img: 64*64 illum image (array)'''

        if self.device is not None:
            img_tensor = torch.as_tensor(img, dtype=torch.float64, device=self.device)
            vec_img = img_tensor.reshape(-1)
            if torch.max(vec_img) > 1.01:
                norm_vec_img = vec_img / 255.0
            else:
                norm_vec_img = vec_img
            coeffs = self._get_weight_tensor(self.device) @ norm_vec_img
            thresh = _torch_midpoint_median(coeffs)
            return (
                (coeffs > thresh).to(torch.uint8).cpu().numpy(),
                coeffs.detach().cpu().numpy(),
            )

        if use_matrix:
            vec_img = img.reshape(-1)
            vec_img = vec_img.astype(np.float64)
            # if vec_img.max() > 1.01:
            #     norm_vec_img = vec_img / 255.0
            # else:
            #     norm_vec_img = vec_img
            norm_vec_img = vec_img/255
            coeffs = self.W @ norm_vec_img
            thresh = np.median(coeffs)
        else:
            X = scipy.fftpack.dct(
                                  scipy.fftpack.dct(img, axis=0, norm="ortho"),
                                  axis=1,
                                  norm="ortho"
                                  )
            coeffs = X[:16,:16].flatten()
            thresh = np.median(coeffs)
            if self.redistribute:
                coeffs = self.Q @ coeffs
                thresh = np.median(coeffs)
        return (coeffs > thresh).astype(np.uint8), coeffs
    

# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
class CertPHash:
    def __init__(self, hash_type="pdq",model_path="hashes/CertPhash/train_verify/saved_models/pdq_best_ep8.pth", device=None):
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        if hash_type == 'pdq':
            self.dim = 28
            self.device = _resolve_optional_device(device) or torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = resnet(in_ch=1, in_dim=self.dim)  # PDQ
            self.model_weights = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(self.model_weights)
            self.model.to(self.device)
            self.model.eval()
            self.conversion = self.post_pdq
            self.tfm = transforms.Compose([
                transforms.Resize((self.dim,self.dim)) if self.dim is not None else transforms.Lambda(lambda x: x),
                transforms.ConvertImageDtype(torch.float32),  # Converts to float and scales to [0, 1]
        ])
        else:
            self.dim = 64
            self.device = _resolve_optional_device(device) or torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = resnet_v5(num_classes=144, bn=True, input_dim=self.dim)  # PhotoDNA
            self.model_weights = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(self.model_weights)
            self.model.to(self.device)
            self.model.eval()
            self.conversion = self.tensor_to_hash
            self.tfm = transforms.Compose([
                transforms.Resize((self.dim,self.dim)) if self.dim is not None else transforms.Lambda(lambda x: x),
                transforms.ConvertImageDtype(torch.float32),  # Converts to float and scales to [0, 1]
                transforms.Normalize(mean=mean, std=std)  # Normalizes the image
            ])


        self.hash_type = hash_type
        channels = 1 if self.hash_type == 'pdq' else 3
        example_input = torch.zeros((1, channels, self.dim, self.dim), dtype=torch.float32, device=self.device)
        self.bounded_model = BoundedModule(self.model, example_input, bound_opts={"conv_mode": "patches"})
        self.bounded_model.eval()

    def post_pdq(self, x):
        labels = torch.relu(x) > 0.5
        return labels.int().cpu().squeeze().detach().numpy()
    
    def tensor_to_hash(self, y):
        """Convert the model's ouput to a Base64 encoded string (hash) photodna."""
        y = torch.relu(torch.round(y))
        uint8_array = y.cpu().detach().numpy().astype(np.uint8) ##hash bin with int
        byte_array = uint8_array.tobytes()
        encoded_str = base64.b64encode(byte_array).decode("utf-8") ##hashes
        binary_array = np.unpackbits(np.frombuffer(byte_array, dtype=np.uint8))
        binary_strings = ''.join(str(i) for i in binary_array) ##010101010

        return binary_array
    
    def downsample(self, x, use_matrix=False):
        if self.hash_type == 'pdq':
            x = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        return x
    
    def compute_digest(self, img, use_matrix=False):
        '''
        img: the 28*28 grayscale image
        '''
        if self.hash_type == 'photodna':
            tensor_img = torch.from_numpy(img).permute(2, 0, 1)
        else:
            tensor_img = torch.from_numpy(img)
        if self.hash_type == 'pdq':
            tensor_img = tensor_img.unsqueeze(0)
        tensor_img = self.tfm(tensor_img).to(self.device)
        tensor_img = tensor_img.unsqueeze(0)

        with torch.inference_mode():
            y = self.bounded_model(tensor_img.float())
            y = self.conversion(y)
        return y, None
    
def hamming_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    return int(np.count_nonzero(np.asarray(h1) != np.asarray(h2)))


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# 3. Integrated Hash Evaluator (수정된 인터페이스)
class UnifiedHashWrapper:
    def __init__(self, img_size=(128,128), method='pdq', mode='basic', key="This is the key!", Q_path=None, device=None):
        self.method = method
        redistribute = (mode == 'core')
        drop_DC = (mode == 'core')
        
        print(f"Running {method}, redistribution = {redistribute}")
        
        if method == 'pdq':
            self.engine = PDQ(img_size, redistribute=redistribute, key=key, drop_DC=drop_DC, Q_path=None, device=device)
        elif method == 'phash':
            self.engine = pHash(img_size, redistribute=redistribute, key=key, drop_DC=drop_DC, Q_path=Q_path, device=device)
        elif method == 'certphash':
            if Q_path is not None:
                self.engine = CertPHash(model_path=Q_path, device=device)
            else:
                self.engine = CertPHash(device=device)
        else:
            raise ValueError(f"Unknown method: {method}")

    def get_hash(self, image: np.ndarray) -> np.ndarray:
        # 1. 과거 코드의 Explicit Preprocessing 재현
        luma = self.engine.downsample(image, use_matrix = False)
        return self.engine.compute_digest(luma, use_matrix = False)
    
    def get_hash_low(self, luma_64: np.ndarray) -> np.ndarray:
        """
        [공격 최적화용] 이미 64x64인 Luma 데이터를 받아서 전처리 없이 즉시 해싱.
        """
        # 1. 들어온 값이 float라면 안전하게 uint8로만 변환 (리사이즈 X)
        img_u8 = np.clip(luma_64, 0, 255).round().astype(np.uint8)
        
        # 2. 사수님의 엔진에 바로 투입 (가장 빠른 경로)

        return self.engine.compute_digest(img_u8, use_matrix = False)
