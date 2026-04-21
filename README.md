# CORE-PHash

This repository contains the **CORE-PHash** project and the scripts used to evaluate the different research questions (RQs).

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
- `Q_path`: Path to a redistribution matrix or the pretrained CertPHash model.
- `device`: Optional runtime device. If omitted, the wrappers prefer `cuda` when available, otherwise `cpu`.

### Output format

`wrapper.get_hash(image)` returns:

- `binary_hash_array`: A NumPy array of `0/1` values.
- `coefficient_before_binarization`: The coefficients before thresholding.

## Optimize the redistribution matrix `R`

We provide `train_R_grid_search.py` to optimize the redistribution matrix `R` for a selected classical hash. The script loads hash coefficients from training and validation images, performs grid search over the optimizer hyperparameters, and saves the best matrix according to validation performance.

### Example usage

```bash
python train_R_grid_search.py \
    --config /path/to/config.json \
    --hash_type phash
```

```bash
python train_R_grid_search.py \
    --config /path/to/config.json \
    --hash_type pdq
```

### Arguments

- `--config`: Path to the config JSON file.
- `--hash_type`: Hash type to optimize, such as `phash` or `pdq`.

### Expected config structure

`train_R_grid_search.py` expects the config JSON to include:

- a hash-specific section such as `phash` or `pdq` with `redistribute`, `key`, `drop_DC`, and `topk_smallest_k`
- a `data` section with `train_data_dir`, `train_max_images`, `test_data_dir`, and `test_max_images`
- a `train` section with `device`, `init`, `verbose_every`, and `save_best_path`
- a `train_params_by_img_size` section containing a `512x512` entry with at least `steps`

### Outputs

The script saves:

- per-run best matrices under `grid_search_results_v1/best_R_run_<run_id>.npy`
- the global best matrix under `grid_search_results_v1/global_best_R.npy`
- the grid-search summary under `grid_search_results_v1/grid_search_summary.json`

## RQ1: Certified evasion and collision bounds

We provide `rq1_certified_bound.py` to measure certified evasion bounds or certified collision bounds for the classical hashes `phash`, `rdphash`, `pdq`, and `rdpdq`.

The script uses a unified CLI and switches between evasion and collision mode through `--bound_type`.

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
- `--image_dir`: Directory containing evaluation images. The default is `../../diffusion/dataset_COCO/imagenet_val/`.
- `--output_csv`: Optional CSV path. If omitted, the script writes `results/evasion_bounds.csv` or `results/collision_bounds.csv`.
- `--max_images`: Optional cap on the number of sorted images used in the evaluation.

### Notes

- The script intentionally resizes images to `256x256` before hashing so every bound is measured on the same fixed pipeline.
- `rq1_evasion_bound.py` and `rq1_collision_bound.py` are deprecated entry points. Use `rq1_certified_bound.py` directly.

## RQ3: NSFW detection under image transformations and Adversarial attacks

### Image transformations

We provide `rq3_run_transformation_attack.py` to evaluate RQ3 by matching neutral images and transformed NSFW images against a reference hash database. The script applies JPEG compression, brightness adjustment, contrast adjustment, Gaussian noise, Gaussian blur, rotation, and center cropping to the NSFW set, while evaluating the neutral set without transformations.

The dataset used for this RQ3 evaluation is available here: [RQ3 dataset](https://drive.google.com/drive/folders/18XnAbbLDecRS7oU2jQ8XPyCcbJ9XMFy2?usp=sharing).

### Example usage

```bash
python rq3_run_transformation_attack.py \
    --hash_type pdq \
    --reference_dir /path/to/reference_images \
    --nsfw_dir /path/to/nsfw_images \
    --neutral_dir /path/to/neutral_images \
    --output_dir eval_results
```

### Arguments

- `--hash_type`: Supported options are `['pdq', 'phash', 'certphash', 'corepdq', 'corephash', 'neuralhash', 'kalahash', 'dinohash', 'hybridhash']`.
- `--reference_dir`: Directory containing the reference image set used to build the hash database.
- `--nsfw_dir`: Directory containing NSFW images to evaluate under image transformations.
- `--neutral_dir`: Directory containing neutral images to evaluate without transformations.
- `--output_dir`: Directory used to save the output CSV file. The script writes `<hash_type>_min_hamming_eval.csv` into this folder.

`reference_dir`, `nsfw_dir`, and `neutral_dir` should each directly contain image files rather than nested subfolders. For `corepdq` and `corephash`, make sure the redistribution matrices referenced in `rq3_run_transformation_attack.py` are available before running the evaluation.

The output CSV records the image path, class label, transformation type, transformation intensity, minimum Hamming distance, and the closest reference image path for each evaluated sample.

### Adversarial Attacks

We also provide `rq3_run_adversarial_attacks.py` to evaluate RQ3 under adversarial attacks on the NSFW set. This script attacks each NSFW image and then compares the attacked image digest against the reference database.

- In `evasion` mode, the script launches the chosen attack on each NSFW image and records the minimum Hamming distance between the attacked digest and the reference-set digests.
- In `collision` mode, the script first finds the closest reference digest for each NSFW image, then launches the collision attack toward that reference image, and finally records the minimum Hamming distance between the attacked digest and the reference-set digests.

### Example usage

```bash
python rq3_run_adversarial_attacks.py \
    --hash_type pdq \
    --attack_method nes \
    --attack_goal evasion \
    --reference_dir /path/to/reference_images \
    --nsfw_dir /path/to/nsfw_images \
    --output_dir eval_results
```

```bash
python rq3_run_adversarial_attacks.py \
    --hash_type corepdq \
    --attack_method pgd \
    --attack_goal collision \
    --reference_dir /path/to/reference_images \
    --nsfw_dir /path/to/nsfw_images \
    --output_dir eval_results
```

### Arguments

- `--hash_type`: Supported options are `['pdq', 'corepdq', 'neuralhash', 'kalahash', 'dinohash', 'hybridhash']`.
- `--attack_method`: Supported options are `['pgd', 'nes', 'squint', 'dccp']`.
- `--attack_goal`: Required. Choose `evasion` or `collision`.
- `--reference_dir`: Directory containing the reference image set used to build the hash database.
- `--nsfw_dir`: Directory containing NSFW images to attack and evaluate.
- `--output_dir`: Directory used to save the output CSV file.
- `--output_csv`: Optional output CSV filename. If omitted, the script writes `<hash_type>_<attack_method>_<attack_goal>_min_hamming_eval.csv` into `output_dir`.

`reference_dir` and `nsfw_dir` may contain images in nested subdirectories. For `corepdq`, make sure the redistribution matrix referenced in `rq3_run_adversarial_attacks.py` is available before running the evaluation.

The output CSV records the image path, class label, attack method, attack goal, epsilon, minimum Hamming distance after attack, the closest reference image path after attack, and the pre-attack nearest-reference information used for comparison.

## RQ4: Hash runtime and memory efficiency

We provide `rq4_measure_hash_efficiency.py` for command-line benchmarking. The script appends results to a text file. It excludes dataset file loading from the timed section. For `pdq`, `phash`, `corepdq`, `corephash`, and `certphash`, it measures the full classical hash pipeline from preloaded RGB arrays, including low-resolution preprocessing and digest computation. For deep hashes, it measures the hash computation from preloaded RGB arrays.

By default, it benchmarks both `cpu` and `cuda` when CUDA is available. If the dataset contains more than 100 images, the script benchmarks a deterministic 100-image subset.

### Example usage

```bash
python rq4_measure_hash_efficiency.py \
    --hash_type dinohash \
    --dataset_dir /path/to/images \
    --output_file hash_efficiency_results.txt
```

### Arguments

- `--hash_type`: Supported options are `['pdq', 'phash', 'certphash', 'corepdq', 'corephash', 'neuralhash', 'kalahash', 'dinohash', 'hybridhash']`.
- `--dataset_dir`: Directory containing benchmark images. Nested subdirectories are supported.
- `--output_file`: Text log file to append benchmark results to. Default is `hash_efficiency_results.txt`.
- `--devices`: Optional device list such as `--devices cpu cuda`. If omitted, the script uses `cpu` and adds `cuda` automatically when available.

## RQ4: Averaged per-bit entropy

We provide `rq4_measure_hash_bit_entropy.py` to measure the entropy of each bit position over a dataset of images. The script loads every image recursively, computes the binary digest for the selected classical hash, estimates the Bernoulli entropy at each bit position, and writes the per-bit entropies as a single comma-separated row into a `.txt` file.

By default, the output file is saved under `results/<hash_type>_bit_entropy.txt`. If the `results/` folder does not exist, the script creates it automatically.

### Example usage

```bash
python rq4_measure_hash_bit_entropy.py \
    --hash_type phash \
    --dataset_dir /path/to/images
```

```bash
python rq4_measure_hash_bit_entropy.py \
    --hash_type corephash \
    --dataset_dir /path/to/images \
    --output_file my_corephash_entropy.txt
```

### Arguments

- `--hash_type`: Supported options are `['pdq', 'phash', 'certphash', 'corepdq', 'corephash']`.
- `--dataset_dir`: Directory containing images. Nested subdirectories are supported.
- `--output_file`: Optional output filename or path. If you pass only a filename, it is written under `results/`. If omitted, the default is `results/<hash_type>_bit_entropy.txt`.
- `--device`: Optional runtime device passed to the classical hash wrapper.
