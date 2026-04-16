# CORE-PHash

This repository contains the **CORE-PHash** project.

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
    Q_path="path/to/saved/redistribution"
)

# Load CertPHash
wrapper = UnifiedHashWrapper(
    method='certphash',
    Q_path="path/to/saved/model"
)

binary_hash_array, coefficient_before_binarization = wrapper.get_hash(image)
```

#### Arguments

- `method`: The perceptual hash method to use. Supported options are `['pdq', 'phash', 'certphash']`.

- `mode`: Whether to enhance hash with CORE. Supported options are `['basic', 'core']`.

- `key`: If want to sample random redistribution, the key is required to seed the pseudorandom generator.

- `Q_path`: The path to a redistribution transformation matrix or the pretrained CertPHash model, if applicable.

#### Output Format
This function returns a tuple containing: 
- `binary_hash_array`: A NumPy array containing integer values `0` and `1`.
- `coefficient_before_binarization`: The coefficients before binarization.



## Evaluate using adversarial attacks

We provide code to evaluate hash robustness under adversatial attacks in `run_adversarial_attacks.py`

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

- `--hash_method`: The perceptual hash method used during evaluation. We support `['phash', 'corephash', 'pdq', 'corepdq', 'neuralhash', 'kalahash', 'dinohash', 'hybridhash']`.

- `--output_file`: The output CSV file used to save attack results.
