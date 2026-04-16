# DCT-based PHash Wrapper

This repository provides a unified hash wrapper for DCT-based perceptual hashing methods, including **CertPHash**, in `hash_wrapper.py`.

## Overview

The main entry point is `UnifiedHashWrapper`, which offers a consistent interface for computing:

- the **binary perceptual hash**
- the **coefficients before binarization**

This wrapper is intended for DCT-based perceptual hashes such as PDQ and CertPHash.

## File

- `hash_wrapper.py`: contains the implementation of `UnifiedHashWrapper`

## Example Usage

```python
from hash_wrapper import UnifiedHashWrapper
import numpy as np
from PIL import Image

image_path = Image.open('../../diffusion/dataset_COCO/imagenet_val/n01494475_10931.JPEG').convert("RGB")
image = np.array(image_path)

wrapper = UnifiedHashWrapper(
    method='pdq',
    mode='basic',
    key="This is the key!",
    Q_path=None
)

binary_hash_array, coefficient_before_binarization = wrapper.get_hash(image)
```

## Output Format

### `binary_hash_array`

A NumPy array containing integer values `0` and `1`.

- **Type:** `numpy.ndarray`
- **Element type:** integer
- **Meaning:** the final binarized perceptual hash

Example:
```python
array([1, 0, 1, 1, 0, ...])
```

### `coefficient_before_binarization`

The coefficients before binarization.

- **Type:** `numpy.ndarray`
- **Meaning:** the real-valued coefficients used to generate the final binary hash

Example:
```python
array([ 0.132, -1.204,  0.587, ...])
```

## Input Format

The `get_hash` function expects an image represented as a NumPy array.

### `image`

- **Type:** `numpy.ndarray`
- **Shape:** typically `(H, W, 3)` for an RGB image
- **Source:** can be loaded from a PIL image via `np.array(...)`

Example:
```python
image_path = Image.open("example.jpg").convert("RGB")
image = np.array(image_path)
```

## Wrapper Initialization

```python
wrapper = UnifiedHashWrapper(method, mode, key, Q_path)
```

### Arguments

#### `method`
Hash method to use.

- **Type:** `str`
- **Example:** `'pdq'`

#### `mode`
Hashing mode.

- **Type:** `str`
- **Example:** `'basic'`

#### `key`
Key used by the hash wrapper when required.

- **Type:** `str`
- **Example:** `"This is the key!"`

#### `Q_path`
Path to a transformation matrix or related parameter file, if applicable.

- **Type:** `str` or `None`
- **Example:** `None`

## Return Value

```python
binary_hash_array, coefficient_before_binarization = wrapper.get_hash(image)
```

This function returns a tuple:

1. `binary_hash_array`
2. `coefficient_before_binarization`

## Minimal Example

```python
from hash_wrapper import UnifiedHashWrapper
import numpy as np
from PIL import Image

img = Image.open("example.jpg").convert("RGB")
img = np.array(img)

wrapper = UnifiedHashWrapper(method='pdq', mode='basic', key="This is the key!", Q_path=None)
binary_hash_array, coefficient_before_binarization = wrapper.get_hash(img)

print(binary_hash_array)
print(coefficient_before_binarization)
```

## Notes

- `binary_hash_array` stores the final binary hash as integer `0/1` values.
- `coefficient_before_binarization` exposes the intermediate coefficients before thresholding or binarization.
- The exact hash length and coefficient dimension depend on the selected hash method and configuration.

## Suggested Citation / Naming

If this wrapper includes your certified optimized redistribution hash, you may want to explicitly mention the method name in this README once the final naming is fixed.
