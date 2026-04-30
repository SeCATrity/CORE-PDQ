# CORE-PHash

This repository contains the **CORE-PHash** artifact and the scripts used to evaluate the different research questions (RQs).

The datasets used in our experiments can be downloaded here:

- COCO: [Dropbox download](https://www.dropbox.com/scl/fi/nzufmhxpxz0iegbgu0b73/COCO_dataset.zip?rlkey=miczsd2rszi7411owj359ly4w&st=y0vf34eb&dl=0)
- ImageNet: [Dropbox download](https://www.dropbox.com/scl/fi/ikdwpnu4nre6k4wmv3ldu/ImageNet_dataset.zip?rlkey=ha8ksdvu6om6spcepoz5ft6br&st=945e6qol&dl=0)

After downloading, place or extract the datasets directly under the repository root:

```text
CORE-PHash/
├── COCO_dataset/
│   ├── coco_reference/
│   └── coco_test/
└── ImageNet_dataset/
    ├── imagenet_database/
    └── imagenet_val/
```

## Environment setup

We recommend creating a virtual environment and installing the project dependencies from `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
```

The pinned `torch`, `torchvision`, and `torchaudio` versions in `requirements.txt` target CUDA 11.8. If you are using CPU-only PyTorch or a different CUDA version, update those three packages before installation.

If you plan to run `hybridhash`, download the pretrained model weights from [Dropbox](https://www.dropbox.com/scl/fi/f027fbrwi9p8e3btwun97/jx_nest_base-8bc41011.pth?rlkey=gn9e6xdekdv2gpr6fhr5nttt8&st=f8yh84o0&dl=0) and put the downloaded file under `hashes/`. The `hybridhash` loader expects that exact filename and location.

## Figure reproduction

We provide all reported experiment outputs under `results/`. If you do not already have the results locally, you can download them from [Dropbox](https://www.dropbox.com/scl/fi/0ldsafe2jsa0s6c2r9bmk/results.zip?rlkey=7jrozmw96njs0aoo74hoizq4o&st=6tfloyk3&dl=0).

From the current directory, you can download the archive and extract it under `Artifact/` with:

```bash
mkdir -p Artifact && curl -L "https://www.dropbox.com/scl/fi/0ldsafe2jsa0s6c2r9bmk/results.zip?rlkey=7jrozmw96njs0aoo74hoizq4o&st=6tfloyk3&dl=1" -o Artifact/results.zip && unzip -o Artifact/results.zip -d Artifact && rm Artifact/results.zip
```

To reproduce the paper figures from these saved outputs, use `visualization.ipynb`, which contains the code used to visualize the results.

## Unified hash wrappers

We provide a unified hash wrapper `UnifiedHashWrapper` for DCT-based perceptual hashing methods, including **CertPHash**, in `hash_wrapper.py`.

### Example usage

```python
from hash_wrapper import UnifiedHashWrapper
import numpy as np
from PIL import Image

image_path = Image.open("/path/to/image").convert("RGB")
image = np.array(image_path)

wrapper = UnifiedHashWrapper(
    method="pdq",
    mode="basic",
    key="key used to sample random redistribution",
    Q_path=None,
    device="cpu",
)

binary_hash_array, coefficient_before_binarization = wrapper.get_hash(image)
```

### Arguments

- `method`: Supported options are `['pdq', 'phash', 'certphash']`.
- `mode`: Supported options are `['basic', 'core']`.
- `key`: Optional key used to seed random redistribution.
- `Q_path`: Path to a redistribution matrix for `phash`/`corephash`, or the pretrained CertPHash model for `certphash`.
- `device`: Optional runtime device. If omitted, the wrappers prefer `cuda` when available, otherwise `cpu`.

### Output format

`wrapper.get_hash(image)` returns:

- `binary_hash_array`: A NumPy array of `0/1` values.
- `coefficient_before_binarization`: The coefficients before thresholding.

## RQ1: Certified evasion and collision bounds

We provide `rq1_certified_bound.py` to measure certified evasion bounds or certified collision bounds for the classical hashes `phash`, `rdphash`, `pdq`, and `rdpdq`.

The script uses a unified CLI and switches between evasion and collision mode through `--bound_type`. The bundled `rdphash` and `rdpdq` configurations use the redistribution matrices under `hashes/CORE-PHash/`.

### Example usage

```bash
python rq1_certified_bound.py \
    --bound_type evasion
```

```bash
python rq1_certified_bound.py \
    --bound_type collision \
    --max_images 100
```

### Arguments

- `--bound_type`: Required. Choose `evasion` or `collision`.
- `--image_dir`: Directory containing evaluation images. The default is `COCO_dataset/coco_test/` under the repository root. Use `ImageNet_dataset/imagenet_val/` for ImageNet evaluation.
- `--output_csv`: Optional CSV path. If omitted, the script writes `results/RQ1/evasion_bounds.csv` or `results/RQ1/collision_bounds.csv`.
- `--max_images`: Optional cap on the number of sorted images used in the evaluation.

### Notes

- The script intentionally resizes images to `256x256` before hashing so every bound is measured on the same fixed pipeline.
- Images are sorted before evaluation, and `--max_images` truncates that sorted list.

## RQ3: Transformation utility, efficiency, and entropy

### Transformation utility

We provide `rq3_ransformation_utility.py` to evaluate clean query images and their transformed variants against a reference hash database. For each query image, the script computes:

- a positive distance between the clean digest and a set containing the transformed digest
- a negative distance between the clean digest and the reference database

The script applies JPEG compression, brightness adjustment, contrast adjustment, Gaussian noise, Gaussian blur, rotation, and center cropping to each query image.

### Example usage

```bash
python rq3_ransformation_utility.py \
    --hash_type pdq \
    --reference_dir COCO_dataset/coco_reference \
    --query_dir COCO_dataset/coco_test
```

### Arguments

- `--hash_type`: Supported options are `['pdq', 'phash', 'certphash', 'corepdq', 'corephash', 'neuralhash', 'kalahash', 'dinohash', 'hybridhash']`.
- `--reference_dir`: Directory containing the reference image set used to build the hash database.
- `--query_dir`: Directory containing the query images to transform and evaluate.
- `--output_dir`: Directory used to save the output CSV file. The default is `results/RQ3/transformation`, and the script writes `<hash_type>_positive_negative_eval.csv` into this folder.

`reference_dir` and `query_dir` should directly contain image files rather than nested subfolders. The script evaluates the first 100 sorted query images. For `corepdq`, the default redistribution matrix path is `results/RQ4/optimal_R_k_120.npy`; for `corephash`, the default path is `hashes/CORE-PHash/pHash_redistribution.npy`.

The output CSV records the image path, transformation type, transformation intensity, positive distance, negative distance, and the closest negative-reference image path for each evaluated sample.

### Runtime and memory efficiency

We provide `rq3_measure_hash_efficiency.py` for command-line benchmarking. The script excludes dataset file loading from the timed section and appends one result line per device to the output text file. For classical hashes, it measures the full hash pipeline from preloaded RGB arrays. For deep hashes, it measures hash computation from preloaded RGB arrays.

By default, it benchmarks both `cpu` and `cuda` when CUDA is available. If the dataset contains more than 100 images, the script benchmarks a deterministic 100-image subset.

### Example usage

```bash
python rq3_measure_hash_efficiency.py \
    --hash_type dinohash \
    --dataset_dir COCO_dataset/coco_test \
    --output_file results/RQ3/efficiency/hash_efficiency_results.txt
```

### Arguments

- `--hash_type`: Supported options are `['pdq', 'phash', 'certphash', 'corepdq', 'corephash', 'neuralhash', 'kalahash', 'dinohash', 'hybridhash']`.
- `--dataset_dir`: Directory containing benchmark images. Nested subdirectories are supported.
- `--output_file`: Text log file to append benchmark results to. Default is `results/RQ3/efficiency/hash_efficiency_results.txt`.
- `--devices`: Optional device list such as `--devices cpu cuda`. If omitted, the script uses `cpu` and adds `cuda` automatically when available.

### Averaged per-bit entropy

We provide `rq3_measure_hash_bit_entropy.py` to measure the entropy of each bit position over a dataset of images. The script loads every image recursively, computes the binary digest for the selected classical hash, estimates the Bernoulli entropy at each bit position, and writes the per-bit entropies as a single comma-separated row into a `.txt` file.

By default, the output file is saved under `results/RQ3/bit_entropy/<hash_type>_bit_entropy.txt`. If the output folder does not exist, the script creates it automatically.

### Example usage

```bash
python rq3_measure_hash_bit_entropy.py \
    --hash_type phash \
    --dataset_dir COCO_dataset/coco_test
```

```bash
python rq3_measure_hash_bit_entropy.py \
    --hash_type corephash \
    --dataset_dir COCO_dataset/coco_test \
    --output_file my_corephash_entropy.txt
```

### Arguments

- `--hash_type`: Supported options are `['pdq', 'phash', 'certphash', 'corepdq', 'corephash']`.
- `--dataset_dir`: Directory containing images. Nested subdirectories are supported.
- `--output_file`: Optional output filename or path. If you pass only a filename, it is written under `results/RQ3/bit_entropy/`. If omitted, the default is `results/RQ3/bit_entropy/<hash_type>_bit_entropy.txt`.
- `--device`: Runtime device passed to the classical hash wrapper. The default is `cuda`.

## RQ4: Sensitivity analysis for different `k`

We provide `rq4_sensitivity_analysis_different_k.py` to train and evaluate a PDQ redistribution matrix while varying the objective parameter `k`, the number of smallest margins used in the optimization objective. After selecting the best matrix on the validation set, the script also runs the saved matrix through the utility evaluation pipeline and reports the resulting AUC, EER, and matching threshold at EER.

This script is PDQ-only. It does not perform grid search and does not accept a hash-type argument.

### Example usage

```bash
python rq4_sensitivity_analysis_different_k.py \
    --config hashes/CORE-PHash/optimal_PDQ_config.json \
    --k 90 \
    --image_dir ImageNet_dataset/imagenet_val
```

### Arguments

- `--config`: Path to the config JSON file.
- `--k`: Number of smallest margins used in the objective.
- `--image_dir`: Optional directory used for the post-training utility and EER evaluation. If omitted, the script uses `data.test_data_dir` from the config.

The provided configs use `cuda`, which selects the default visible CUDA device. To choose a specific GPU, set `CUDA_VISIBLE_DEVICES` before running the script, for example:

```bash
CUDA_VISIBLE_DEVICES=1 python rq4_sensitivity_analysis_different_k.py \
    --config hashes/CORE-PHash/optimal_PDQ_config.json \
    --k 90 \
    --image_dir ImageNet_dataset/imagenet_val
```

If your machine has no CUDA GPU, edit the `train.device` field in `hashes/CORE-PHash/optimal_PDQ_config.json` to `cpu`. If you use the pHash config, make the same change in `hashes/CORE-PHash/optimal_pHash_config.json`.

### Expected config structure

`rq4_sensitivity_analysis_different_k.py` expects the config JSON to include:

- a `pdq` section with `key` and `drop_DC`
- a `data` section with `train_data_dir`, `train_max_images`, `val_data_dir`, `val_max_images`, `test_data_dir`, and `test_max_images`. The provided configs use `ImageNet_dataset/imagenet_database/` for training and `ImageNet_dataset/imagenet_val/` for validation/testing.
- a `train` section with `device`, `init`, `verbose_every`, and `save_best_path`
- a `train_params_by_img_size` section containing a `512x512` entry with `steps`, `lr`, `tau_rank`, and `tau_select`

### Outputs

The script saves the best learned redistribution matrix under `results/RQ4/optimal_R_k_<k>.npy` and prints:

- training and validation metrics for both the final iterate and the best validation-selected matrix
- utility evaluation statistics for the saved best matrix, including AUC, EER, and `matching_threshold_at_EER`

### Using the learned matrix for certified bounds

After obtaining the learned redistribution matrix `results/RQ4/optimal_R_k_<k>.npy` and the printed `matching_threshold_at_EER`, run `rq1_certified_bound.py` as a separate step for certified-bound evaluation. Use the learned matrix and threshold in place of the default redistributed PDQ settings when preparing that RQ1 run.

```bash
python rq1_certified_bound.py \
    --bound_type evasion \
    --image_dir COCO_dataset/coco_test
```

You can do the same for `--bound_type collision`.
