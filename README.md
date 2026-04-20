# CORE-PHash

This repository contains the **CORE-PHash** project.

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

### Wrapper for DCT-based perceptual hashes

We provide a unified hash wrapper `UnifiedHashWrapper` for DCT-based perceptual hashing methods, including **CertPHash**, in `hash_wrapper.py`.

#### Example Usage

```python
from hash_wrapper import UnifiedHashWrapper
import numpy as np
from PIL import Image

image_path = Image.open('/path/to/image').convert("RGB")
image = np.array(image_path)

# Load PDQ or pHash
wrapper = UnifiedHashWrapper(
    method='hash method',
    mode='use basic or CORE augmented hash',
    key="key used to sample random redistribution",
    Q_path="path/to/saved/redistribution",
    device="cpu"  # optional: set to "cuda" to run the digest stage on GPU when available
)

# Load CertPHash
wrapper = UnifiedHashWrapper(
    method='certphash',
    Q_path="path/to/saved/model",
    device="cpu"  # optional
)

binary_hash_array, coefficient_before_binarization = wrapper.get_hash(image)
```

#### Arguments

- `method`: The perceptual hash method to use. Supported options are `['pdq', 'phash', 'certphash']`.

- `mode`: Whether to enhance hash with CORE. Supported options are `['basic', 'core']`.

- `key`: If want to sample random redistribution, the key is required to seed the pseudorandom generator.

- `Q_path`: The path to a redistribution transformation matrix or the pretrained CertPHash model, if applicable.

- `device`: Optional runtime device. If omitted, the wrappers now prefer `cuda` when CUDA is available, otherwise `cpu`. Set this explicitly only when you want to override that default.

#### Output Format
This function returns a tuple containing: 
- `binary_hash_array`: A NumPy array containing integer values `0` and `1`.
- `coefficient_before_binarization`: The coefficients before binarization.

## Measure hash runtime and memory efficiency

We provide `measure_hash_efficiency.py` for command-line benchmarking. The script appends results to a text file. It excludes dataset file loading from the timed section. For `pdq`, `phash`, `corepdq`, `corephash`, and `certphash`, it measures the full classical hash pipeline from preloaded RGB arrays, including low-resolution preprocessing and digest computation. For deep hashes, it measures the hash computation from preloaded RGB arrays. By default, it benchmarks both `cpu` and `cuda` when CUDA is available. If the dataset contains more than 100 images, the script benchmarks a deterministic 100-image subset.

### Example Usage

```bash
python rq4_measure_hash_efficiency.py \
    --hash_type dinohash \
    --dataset_dir /path/to/images \
    --output_file hash_efficiency_results.txt
```

### Arguments

- `--hash_type`: Hash method to benchmark. Supported options are `['pdq', 'phash', 'certphash', 'corepdq', 'corephash', 'neuralhash', 'kalahash', 'dinohash', 'hybridhash']`.

- `--dataset_dir`: Directory containing benchmark images. Nested subdirectories are supported.

- `--output_file`: Text log file to append benchmark results to. Default is `hash_efficiency_results.txt`.

- `--devices`: Optional device list such as `--devices cpu cuda`. If omitted, the script uses `cpu` and adds `cuda` automatically when available.

## Measure averaged per-bit entropy

We provide `measure_hash_bit_entropy.py` to measure the entropy of each bit position over a dataset of images. The script loads every image recursively, computes the binary digest for the selected classical hash, estimates the Bernoulli entropy at each bit position, and writes the per-bit entropies as a single comma-separated row into a `.txt` file.

By default, the output file is saved under `results/<hash_type>_bit_entropy.txt`. If the `results/` folder does not exist, the script creates it automatically.

### Example Usage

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

- `--hash_type`: Classical hash method to evaluate. Supported options are `['pdq', 'phash', 'certphash', 'corepdq', 'corephash']`.

- `--dataset_dir`: Directory containing images. Nested subdirectories are supported.

- `--output_file`: Optional output filename or path. If you pass only a filename, it is written under `results/`. If omitted, the default is `results/<hash_type>_bit_entropy.txt`.

- `--device`: Optional runtime device passed to the classical hash wrapper.

## Optimize the redistribution matrix `R`

We provide `train_R_grid_search.py` to optimize the redistribution matrix `R` for a selected classical hash using grid search on the training objective. The script loads hash coefficients from a training set and a validation set, searches over learning-rate and surrogate-temperature hyperparameters, and saves the best matrix according to validation performance.

The script now takes both the config file path and the hash type from the command line.

### Example Usage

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

### Expected Config Structure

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



## Evaluate using adversarial attacks

We provide code to evaluate hash robustness under adversarial attacks in `run_adversarial_attacks.py`.

### Example Usage

```bash
python run_adversarial_attacks.py \
    --subsets imagenet_val \
    --method_name nes \
    --attack_goal collision \
    --hash_method rdpdq \
    --output_file nes_rdpdq_evasion_logs.csv
```
### Arguments

- `--subsets`: The dataset folder name to evaluate. The dataset folder should be a directory that directly contains image files, with no nested subfolders inside.

- `--method_name`: The adversarial attack method to use. We support `['dccp', 'pgd', 'nes', 'squint']`.

- `--attack_goal`: The attack goal. We support `['evasion', 'collision']`.

- `--hash_method`: The perceptual hash method used during evaluation. We support `['phash', 'rdphash', 'pdq', 'rdpdq', 'neuralhash', 'kalahash', 'dinohash', 'hybridhash']`.

- `--output_file`: The output CSV file used to save attack results.

## Evaluate RQ3: NSFW detection functionality under image transformations

We provide `rq3_run_transformation_attack.py` to evaluate RQ3 by matching neutral images and transformed NSFW images against a reference hash database. The script applies JPEG compression, brightness adjustment, contrast adjustment, Gaussian noise, Gaussian blur, rotation, and center cropping to the NSFW set, while evaluating the neutral set without transformations.

The dataset used for this RQ3 evaluation is available here: [RQ3 dataset](https://drive.google.com/drive/folders/18XnAbbLDecRS7oU2jQ8XPyCcbJ9XMFy2?usp=sharing).

### Example Usage

```bash
python rq3_run_transformation_attack.py \
    --hash_type pdq \
    --reference_dir /path/to/reference_images \
    --nsfw_dir /path/to/nsfw_images \
    --neutral_dir /path/to/neutral_images \
    --output_dir eval_results
```

### Arguments

- `--hash_type`: The hash method used during evaluation. Supported options are `['pdq', 'phash', 'certphash', 'corepdq', 'corephash', 'neuralhash', 'kalahash', 'dinohash', 'hybridhash']`.

- `--reference_dir`: Directory containing the reference image set used to build the hash database.

- `--nsfw_dir`: Directory containing NSFW images to evaluate under image transformations.

- `--neutral_dir`: Directory containing neutral images to evaluate without transformations.

- `--output_dir`: Directory used to save the output CSV file. The script writes `<hash_type>_min_hamming_eval.csv` into this folder.

`reference_dir`, `nsfw_dir`, and `neutral_dir` should each directly contain image files rather than nested subfolders. For `corepdq` and `corephash`, make sure the redistribution matrices referenced in `rq3_run_transformation_attack.py` are available before running the evaluation.

The output CSV records the image path, class label, transformation type, transformation intensity, minimum Hamming distance, and the closest reference image path for each evaluated sample.
