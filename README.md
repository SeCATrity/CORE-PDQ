# CORE-PDQ

This repository contains the **CORE-PDQ** artifact, including the implementation, toy datasets, saved experiment outputs, and scripts used for the reproducible evaluations included here.

Run all commands below from the repository root. Every file path in this README is repository-local.

The bundled data are organized as follows:

```text
toydataset/
├── COCO_dataset/
│   └── coco_test/              # 100 images
└── ImageNet_dataset/
    ├── imagenet_val/           # 100 evaluation images
    ├── optimize_train/         # 1,000 redistribution-training images
    └── optimize_val/           # 100 redistribution-validation images
```

The fixed CORE-PDQ redistribution matrix and its training configuration are under `hashes/CORE-PDQ/`. Saved outputs are organized by research question under `results/`.

## Environment setup

We recommend creating a virtual environment and installing the dependencies from the bundled `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install \
    --extra-index-url https://download.pytorch.org/whl/cu118 \
    -r requirements.txt
```

The pinned PyTorch packages target CUDA 11.8. For a CPU-only machine or a different CUDA version, install the appropriate PyTorch packages for that environment while retaining the remaining dependencies in `requirements.txt`.

## Figure reproduction

The saved outputs used by `visualization.ipynb` are included under:

```text
results/
├── RQ1/    # certified bounds
├── RQ2/    # saved adversarial-attack results
└── RQ3/    # deployability and robustness results
```

Open the notebook from the repository root so its relative paths resolve correctly:

```bash
jupyter notebook visualization.ipynb
```

The large collision-result archives are tracked with Git LFS. If the `.zip` files contain Git LFS pointer text rather than archive data, materialize the bundled objects first:

```bash
git lfs pull
```

Then extract the collision CSVs before running notebook cells that read them:

```bash
unzip results/RQ1/collision_bounds.csv.zip -d results/RQ1
unzip results/RQ3/natural_collisions/collision_bounds.csv.zip \
    -d results/RQ3/natural_collisions
```

The RQ2 directory contains saved results for NES, SQUINT, and white-box attacks under both evasion and targeted-collision goals and under both `L2` and `Linf` constraints. Attack-generation scripts are not included in this repository; the notebook reproduces the reported plots from the saved logs.

## Unified hash wrappers

`hash_wrapper.py` provides `UnifiedHashWrapper` for PDQ, pHash, and CertPHash. CORE-PDQ is selected by using the PDQ method in `core` mode with the bundled redistribution matrix.

### Example usage

```python
import numpy as np
from PIL import Image

from hash_wrapper import UnifiedHashWrapper

image_file = "toydataset/ImageNet_dataset/imagenet_val/n01494475_10931.JPEG"
image = np.asarray(Image.open(image_file).convert("RGB"))

wrapper = UnifiedHashWrapper(
    img_size=(image.shape[1], image.shape[0]),
    method="pdq",
    mode="core",
    Q_path="hashes/CORE-PDQ/PDQ_redistribution.npy",
    device="cpu",
)

binary_digest, coefficients = wrapper.get_hash(image)
```

### Arguments

- `img_size`: Input size as `(width, height)`.
- `method`: Base hash implementation: `pdq`, `phash`, or a supported CertPHash variant.
- `mode`: `basic` for the base hash or `core` for orthonormal coefficient redistribution.
- `key`: Optional key used when sampling a redistribution matrix instead of loading one.
- `Q_path`: Local redistribution-matrix or CertPHash model path.
- `device`: Runtime device such as `cpu`, `cuda`, or `cuda:0`.

### Output format

`wrapper.get_hash(image)` returns:

- `binary_digest`: a NumPy array containing the thresholded digest;
- `coefficients`: the coefficients before thresholding.

## RQ1: Certified evasion and collision bounds

`rq1_certified_bound.py` computes certified bounds for PDQ and CORE-PDQ under the `l2` and `linf` norms. It uses thresholds 90 for PDQ and 88 for CORE-PDQ and loads the fixed redistribution matrix from `hashes/CORE-PDQ/PDQ_redistribution.npy`.

The default evaluation directory is `toydataset/ImageNet_dataset/imagenet_val/`. Images are sorted and resized to `256x256` before the bounds are computed.

### Example usage

Evasion bounds over the bundled ImageNet evaluation split:

```bash
python rq1_certified_bound.py \
    --bound_type evasion \
    --output_csv results/RQ1/reproduced_evasion_bounds.csv
```

Collision bounds over 100 images:

```bash
python rq1_certified_bound.py \
    --bound_type collision \
    --max_images 100 \
    --output_csv results/RQ1/reproduced_collision_bounds.csv
```

With 100 valid images, collision mode writes both source-target directions for every distinct pair, producing `100 x 99 = 9,900` data rows.

### Arguments

- `--bound_type`: Required; choose `evasion` or `collision`.
- `--image_dir`: Evaluation-image directory. The default is the bundled ImageNet validation split.
- `--output_csv`: Output CSV path. If omitted, the script writes `results/evasion_bounds.csv` or `results/collision_bounds.csv`.
- `--max_images`: Optional cap applied after sorting the image filenames.

### Outputs

Evasion CSV columns:

```text
Image,pdq,pdq_linf,corepdq,corepdq_linf
```

Collision CSV columns:

```text
source image,target image,pdq,pdq_linf,corepdq,corepdq_linf
```

Only image basenames are written to the CSV files.

## RQ3: Transformation utility, efficiency, natural collisions, and digest migration

### Transformation utility

`rq3_transformation_robustness.py` compares clean and transformed query digests against a reference hash database. It evaluates JPEG compression, brightness, contrast, Gaussian noise, Gaussian blur, rotation, and center cropping. The script processes at most the first 100 sorted query images.

Example CORE-PDQ evaluation using only bundled data:

```bash
python rq3_transformation_robustness.py \
    --hash_type corepdq \
    --reference_dir toydataset/ImageNet_dataset/optimize_train \
    --query_dir toydataset/ImageNet_dataset/imagenet_val \
    --output_dir results/RQ3/transformation_robustness/reproduced_ImageNet
```

Arguments:

- `--hash_type`: Hash implementation to evaluate; use `pdq` or `corepdq` for the primary comparison.
- `--reference_dir`: Directory used to construct the reference digest database.
- `--query_dir`: Directory containing clean query images.
- `--output_dir`: Output directory for `<hash_type>_positive_negative_eval.csv`.

The output records the query path, transformation type and intensity, positive distance, closest negative distance, and closest negative-reference path.

### Runtime and memory efficiency

`rq3_measure_hash_efficiency.py` measures per-image runtime, peak CPU memory, and GPU memory without including dataset loading in the timed region. It uses at most 100 deterministically sampled images and runs on CPU plus CUDA when CUDA is available.

Example command:

```bash
python rq3_measure_hash_efficiency.py \
    --hash_type pdq \
    --dataset_dir toydataset/ImageNet_dataset/imagenet_val \
    --output_file results/RQ3/hash_efficiency_results.txt \
    --devices cpu
```

Arguments:

- `--hash_type`: Hash implementation to benchmark.
- `--dataset_dir`: Image directory; nested directories are supported.
- `--output_file`: Text file to which benchmark rows are appended.
- `--devices`: Optional device list such as `cpu` or `cpu cuda`.

### Natural-collision analysis

`rq3_natural_collision.py` estimates effective hash length from observed collisions. It supports direct-count mode and dataset mode, with exact-digest or threshold-based matching.

Direct-count example:

```bash
python rq3_natural_collision.py \
    --num_hashes 100000 \
    --num_colliding 100 \
    --hash_type corepdq \
    --output_file results/RQ3/natural_collisions/reproduced_corepdq.json
```

Dataset example for exact PDQ collisions:

```bash
python rq3_natural_collision.py \
    --data_dir toydataset/ImageNet_dataset/imagenet_val \
    --hash_type pdq \
    --collision_mode exact \
    --output_file results/RQ3/natural_collisions/reproduced_pdq.json
```

For matching-mode evaluation, also provide `--matching_threshold`. Saved reports for the evaluated schemes and operating thresholds are available under `results/RQ3/natural_collisions/`.

### PDQ digest migration

`rq3_pdq_digest_estimator.py` estimates CORE-PDQ digests from ordinary PDQ digests and compares those estimates with exact CORE-PDQ digests. It uses the bundled redistribution matrix by default.

Example usage:

```bash
python rq3_pdq_digest_estimator.py \
    --estimation_dataset toydataset/ImageNet_dataset/optimize_train \
    --prediction_dataset toydataset/ImageNet_dataset/imagenet_val \
    --output-json results/RQ3/digest_migration/reproduced_imagenet.json \
    --samples 512 \
    --num-image-pairs 10000 \
    --device cpu
```

Important arguments:

- `--estimation_dataset`: Images used to estimate conditional coefficient statistics.
- `--prediction_dataset`: Images used for digest estimation and aggregate evaluation.
- `--matrix-path`: Redistribution matrix; defaults to the bundled CORE-PDQ matrix.
- `--output-json`: Aggregate output report.
- `--samples`: Monte Carlo coefficient samples per digest.
- `--detection-thresholds`: One or more inclusive Hamming-distance thresholds.
- `--num-image-pairs`: Number of different-image pairs sampled for FPR estimation.
- `--max-estimation-images`: Optional cap on estimation images.
- `--seed`: Sampling seed.
- `--device`: Wrapper device.

## RQ4: Redistribution-matrix training

`train_R_grid_search.py` trains an orthonormal redistribution matrix by maximizing the lower-tail coefficient margins and selecting hyperparameters on a validation set. The bundled configuration is `hashes/CORE-PDQ/optimal_PDQ_config.json`.

Before running the bundled config, set its repository-local data fields to:

```json
{
  "train_data_dir": "toydataset/ImageNet_dataset/optimize_train/",
  "val_data_dir": "toydataset/ImageNet_dataset/optimize_val/",
  "test_data_dir": "toydataset/ImageNet_dataset/imagenet_val/"
}
```

Then run:

```bash
python train_R_grid_search.py \
    --config hashes/CORE-PDQ/optimal_PDQ_config.json \
    --hash_type pdq
```

The script searches its built-in learning-rate, rank-temperature, selection-temperature, and batch-size grids. It writes per-run matrices, the globally selected matrix, and `grid_search_summary.json` under `grid_search_results_v1/`.

The bundled config uses CUDA. Set its `train.device` field to `cpu` when running without a CUDA-capable GPU.
