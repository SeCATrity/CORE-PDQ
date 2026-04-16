# CORE-PHash

This repository contains the **CORE-PHash** project.

## Functionality 1: Unified hash wrapper for DCT-based perceptual hashes

As the first functionality of this project, we provide a unified hash wrapper for DCT-based perceptual hashing methods, including **CertPHash**, in `hash_wrapper.py`.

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

## Input Format

The `get_hash` function expects an image represented as a NumPy array.

### `image`

- **Type:** `numpy.ndarray`
- **Shape:** typically `(H, W, 3)` for an RGB image
- **Description:** an input RGB image converted from a PIL image or another image-loading pipeline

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
The perceptual hash method to use.

- **Type:** `str`
- **Example:** `'pdq'`

#### `mode`
The hashing mode.

- **Type:** `str`
- **Example:** `'basic'`

#### `key`
The key used by the hash wrapper when required.

- **Type:** `str`
- **Example:** `"This is the key!"`

#### `Q_path`
The path to a transformation matrix or related parameter file, if applicable.

- **Type:** `str` or `None`
- **Example:** `None`

## Output Format

```python
binary_hash_array, coefficient_before_binarization = wrapper.get_hash(image)
```

This function returns a tuple containing:

### `binary_hash_array`

A NumPy array containing integer values `0` and `1`.

- **Type:** `numpy.ndarray`
- **Element type:** integer
- **Description:** the final binarized perceptual hash

Example:
```python
array([1, 0, 1, 1, 0, ...])
```

### `coefficient_before_binarization`

The coefficients before binarization.

- **Type:** `numpy.ndarray`
- **Description:** the real-valued coefficients used to generate the final binary hash

Example:
```python
array([ 0.132, -1.204,  0.587, ...])
```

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
- `coefficient_before_binarization` stores the coefficients before thresholding or binarization.
- The exact hash length and coefficient dimension depend on the selected hash method and configuration.
