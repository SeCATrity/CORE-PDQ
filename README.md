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
