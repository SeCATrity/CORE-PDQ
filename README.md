# CORE-PDQ

This repository contains the **CORE-PDQ** artifact, including the implementation, toy datasets, saved experiment outputs, and scripts used for the reproducible evaluations included here.

Run all commands below from the repository root. Every file path in this README is repository-local.

The toydataset is organized as follows:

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

We recommend creating a virtual environment and installing the dependencies from `requirements.txt`:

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

The RQ2 directory contains saved results for NES, Prokos et al., and white-box attacks under both evasion and targeted-collision goals and under both `L2` and `Linf` constraints. Attack-generation scripts are not included in this repository; the notebook reproduces the reported plots from the saved logs.

## Unified hash wrappers

`hash_wrapper.py` provides `UnifiedHashWrapper` for PDQ, and CertPHash. CORE-PDQ is selected by using the PDQ method in `core` mode with the optimized redistribution matrix.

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
- `method`: Base hash implementation: `pdq`, or a supported CertPHash variant.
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

The default evaluation directory is `toydataset/ImageNet_dataset/imagenet_val/`.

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


## RQ2: Empirical Robustness

To prevent misuse, we do not release the attack code. Instead, we share example attacked images for each evaluated scheme below.

### $L_2$ evasion attacks

![Examples of L2 evasion attacks](example_images/evasion_attacks_l2.png)

Examples of $L_2$ evasion attacks across evaluated schemes. The NES and white-box attacks use the largest perturbation budget, $\epsilon=5$. Lower LPIPS values indicate greater perceptual similarity to the original.

### $L_\infty$ evasion attacks

![Examples of L-infinity evasion attacks](example_images/evasion_attacks_linf.png)

Examples of $L_\infty$ evasion attacks across evaluated schemes. The NES and white-box attacks use the largest perturbation budget, $\epsilon=8/255$. Lower LPIPS values indicate greater perceptual similarity to the original.

### $L_2$ targeted collision attacks

![Examples of L2 targeted collision attacks](example_images/collision_attacks_l2.png)

Examples of $L_2$ targeted collision attacks across evaluated schemes. The original image is the attack source, and the target hash digest differs substantially from that of the original image. The NES and white-box attacks use the largest perturbation budget, $\epsilon=5$. Lower LPIPS values indicate greater perceptual similarity to the original.

## RQ3: Transformation utility, efficiency, natural collisions, and digest migration

### Transformation utility

`rq3_transformation_robustness.py` evaluates JPEG compression, brightness, contrast, Gaussian noise, Gaussian blur, rotation, and center cropping.

Example CORE-PDQ evaluation:

```bash
python rq3_transformation_robustness.py \
    --hash_type corepdq \
    --reference_dir toydataset/ImageNet_dataset/optimize_train \
    --query_dir toydataset/ImageNet_dataset/imagenet_val \
    --output_dir results/RQ3/transformation_robustness/reproduced_ImageNet
```

Arguments:

- `--hash_type`: Hash implementation to evaluate; use `pdq` or `corepdq` for the primary comparison.
- `--reference_dir`: Directory containing unrelated images.
- `--query_dir`: Directory containing query images.
- `--output_dir`: Output directory for `<hash_type>_positive_negative_eval.csv`.

### Runtime and memory efficiency

`rq3_measure_hash_efficiency.py` measures per-image runtime, peak CPU memory, and GPU memory.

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
- `--dataset_dir`: Image directory.
- `--output_file`: Text file to which benchmark rows are appended.
- `--devices`: Optional device list such as `cpu` or `cpu cuda`.

### Natural-collision analysis

`rq3_natural_collision.py` estimates natural collisions at scale.

```bash
python rq3_natural_collision.py \
    --num_hashes 100000 \
    --num_colliding 100 \
    --hash_type corepdq \
    --output_file results/RQ3/natural_collisions/reproduced_corepdq.json
```

### Certified bounds at varying FPRs

`rq3_varying_FPR_certified_bounds.py` computes certified bounds against evasion and targeted collision for PDQ and CORE-PDQ under `L2` and `Linf`. It loads the matched-FPR thresholds for every scheme from `migration_thresholds.json`. 

```bash
python rq3_varying_FPR_certified_bounds.py \
    --threshold_config migration_thresholds.json \
    --image_dir toydataset/ImageNet_dataset/imagenet_val \
    --corepdq_matrix hashes/CORE-PDQ/PDQ_redistribution.npy \
    --max_images 100 \
    --evasion_csv results/RQ3/certified_bounds/varying_fpr_evasion.csv \
    --collision_csv results/RQ3/certified_bounds/varying_fpr_collision.csv \
    --summary_json results/RQ3/certified_bounds/varying_fpr_summary.json
```

Important arguments:

- `--threshold_config`: Threshold config containing `pdq`, `rdpdq`, and `corepdq`. The script uses the 0.01%, 0.05%, 0.1%, and 0.4% entries; EER is not used by this experiment.
- `--image_dir`: Directory containing the evaluation images.
- `--corepdq_matrix`: Fixed CORE-PDQ redistribution matrix.
- `--max_images`: Maximum number of sorted evaluation images; `0` uses all images.
- `--image_size WIDTH HEIGHT`: Resize used by the certified linear preprocessing model; the default is `256 256`.
- `--evasion_csv`: Detailed per-image evasion bounds.
- `--collision_csv`: Detailed bounds for every ordered pair of distinct evaluation images.
- `--summary_json`: Compact aggregate report used by the certified-bound visualization.


### PDQ digest migration

`rq3_pdq_digest_estimator.py` estimates CORE-PDQ digests from ordinary PDQ digests and compares those estimates with exact CORE-PDQ digests.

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
- `--matrix-path`: Redistribution matrix; defaults to the optimized CORE-PDQ matrix under hash/CORE-PDQ/.
- `--output-json`: Aggregate output report.
- `--samples`: Monte Carlo coefficient samples per digest.
- `--detection-thresholds`: Hamming-distance thresholds.
- `--num-image-pairs`: Number of different-image pairs sampled for FPR estimation.
- `--max-estimation-images`: Optional cap on estimation images.
- `--seed`: Sampling seed.
- `--device`: Wrapper device.

#### Migration utility evaluation

`rq3_migration_utility.py` evaluates the percentage of detectable migrated digests using CORE-PDQ operating-point thresholds loaded from a config file.

Example using the toydataset:

```bash
python rq3_migration_utility.py \
    --train_dir toydataset/ImageNet_dataset/optimize_train \
    --eval_dir toydataset/ImageNet_dataset/imagenet_val \
    --matrix hashes/CORE-PDQ/PDQ_redistribution.npy \
    --threshold_config migration_thresholds.json \
    --threshold_mode both \
    --output_json results/RQ3/digest_migration/migration_utility.json \
    --device cpu
```

Important arguments:

- `--threshold_mode`: `fpr`, `eer`, or `both` (default).
- `--threshold_config`: JSON file containing CORE-PDQ thresholds for the four matched FPRs and EER.
- `--samples`: Monte Carlo coefficient samples per migrated digest.
- `--migration_seed`: Seed for digest-conditioned Monte Carlo sampling.


#### Threshold handling

Both migration scripts load inclusive CORE-PDQ Hamming thresholds from `migration_thresholds.json` by default. The config also records the corresponding PDQ and RDPDQ thresholds. The matched-FPR values are copied from `rebuttal/rebuttal_thresholds.json`; the fixed EER thresholds are 90 for PDQ and 88 for CORE-PDQ and RDPDQ. Use `--threshold_config` to select another compatible file.

The standalone rebuttal threshold experiment is implemented by `rebuttal/rebuttal_threshold.py`, and its saved report is `rebuttal/rebuttal_thresholds.json`.

## RQ4: Redistribution-matrix optimization

`train_R_grid_search.py` optimizes an orthonormal redistribution matrix by maximizing the lower-tail coefficient margins and selecting hyperparameters on a validation set. The configuration is in `hashes/CORE-PDQ/optimal_PDQ_config.json`.

Before running, set config's repository-local data fields to:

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

The config uses CUDA by default. Set its `train.device` field to `cpu` when running without a CUDA-capable GPU.
