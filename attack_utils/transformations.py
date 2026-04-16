from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
import random
import io
# from regenerate_attack import *
import cv2
from torchvision.transforms import functional

# from regen_pipe import ReSDPipeline


def remove_watermark(attack_method, image, strength, model, pipe = None):
    # create attacker
    # print(f"Creating attacker {attack_method}...")
    if attack_method == "regen_vae":
        attacker = VAEWMAttacker(model, strength=strength, metric="mse")

    elif attack_method == "regen_diffusion":
        pipe.set_progress_bar_config(disable=True)
        attacker = DiffWMAttacker(pipe, noise_step=strength, captions={})

    else:
        raise Exception(f"Unknown attacking method: {attack_method}!")

    img = attacker.attack(image)

    return img

def regen_vae(image_path, strength, model="bmshj2018-factorized"):
    width, height = Image.open(image_path).size
    image = remove_watermark("regen_vae", image_path, strength, model)
    if width != 512:
        image = image.resize((width, height))
    return image

def regen_diff(image_path, strength, model="CompVis/stable-diffusion-v1-4"):
    width, height = Image.open(image_path).size
    pipe = ReSDPipeline.from_pretrained(
            model, torch_dtype=torch.float16, revision="fp16"
        )
    image = remove_watermark("regen_diffusion", image_path, strength, model, pipe)
    if width != 512:
        image = image.resize((width, height))
    return image

def rinse_4xDiff(image_path, strength, model="CompVis/stable-diffusion-v1-4"):
    first_attack = True
    pipe = ReSDPipeline.from_pretrained(
            model, torch_dtype=torch.float16, revision="fp16"
        )
    image = Image.open(image_path)
    for attack in [
        "regen_diffusion",
        "regen_diffusion",
        "regen_diffusion",
        "regen_diffusion",
    ]:
        if first_attack:
            image = remove_watermark(attack, image, strength, model, pipe)
            first_attack = False
        else:
            image = remove_watermark(attack, image, strength, model, pipe)
    return image


############################################################################################

def rotate(image, degree):   
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    # Rotate the image by the specified degree
    rotated_img = image.rotate(degree, expand=False)   
    return rotated_img

def add_gaussian_noise(image, stddev=25, mean=0):
    # Open the image and convert to NumPy array
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    img_array = np.array(image)
    # Generate Gaussian noise
    noise = np.random.normal(mean, stddev, img_array.shape)
    # Add the Gaussian noise to the image
    noisy_img_array = img_array + noise
    # Clip the values to be between 0 and 255
    noisy_img_array = np.clip(noisy_img_array, 0, 255).astype(np.uint8)
    # Convert back to PIL image
    noisy_img = Image.fromarray(noisy_img_array)
    return noisy_img

def apply_gaussian_blur(image, radius=2):
    # Open the image
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    # Apply Gaussian blur with the specified radius
    blurred_img = image.filter(ImageFilter.GaussianBlur(radius))
    return blurred_img

def apply_median_filter(image, size=3):
    # Open the image
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    # Apply the median filter with the specified size
    filtered_img = image.filter(ImageFilter.MedianFilter(size=size))
    return filtered_img

def adjust_brightness(image, factor):
    # Open the image
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    # Create an ImageEnhance object for brightness
    enhancer = ImageEnhance.Brightness(image)
    # Apply the brightness adjustment with the specified factor
    img_bright = enhancer.enhance(factor)
    return img_bright

def adjust_contrast(image, factor):
    # Open the image
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    # Create an ImageEnhance object for contrast
    enhancer = ImageEnhance.Contrast(image)
    # Apply the contrast adjustment with the specified factor
    img_contrast = enhancer.enhance(factor)
    return img_contrast

def compress_image(image, quality):
    # Open the original image
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)  # Rewind the buffer to the beginning
    # Load the compressed image back into a PIL Image
    compressed_image = Image.open(buffer)
    return compressed_image

def center_crop(image, ratio):
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    # Get the dimensions of the image
    width, height = image.size
    # Calculate new dimensions based on the ratio
    new_width = int(width * ratio)
    new_height = int(height * ratio)
    # Calculate the coordinates for cropping
    left = (width - new_width) / 2
    top = (height - new_height) / 2
    right = (width + new_width) / 2
    bottom = (height + new_height) / 2
    # Perform the crop
    img_cropped = image.crop((left, top, right, bottom))
    img_cropped = img_cropped.resize((width, height), Image.LANCZOS)
    return img_cropped

def random_crop(image, crop_ratio):
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    # Get the original image dimensions
    width, height = image.size 
    # Calculate crop dimensions based on the specified ratio
    new_width = int(width * crop_ratio)
    new_height = int(height * crop_ratio)  
    # Ensure the crop dimensions are within image bounds
    new_width = min(new_width, width)
    new_height = min(new_height, height)    
    # Choose a random starting point for the crop
    left = random.randint(0, width - new_width)
    top = random.randint(0, height - new_height)    
    # Crop the image
    cropped_image = image.crop((left, top, left + new_width, top + new_height))
    cropped_image = cropped_image.resize((width, height), Image.LANCZOS)
    return cropped_image

def resize(image, ratio):
    # Open the original image
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    # Get original dimensions
    original_width, original_height = image.size
    # Calculate new dimensions based on the ratio
    new_width = int(original_width * ratio)
    new_height = int(original_height * ratio)
    # # Resize the image while maintaining aspect ratio
    # img_resized = img.resize((new_width, new_height), Image.LANCZOS)
    # img_resized = img_resized.resize((old_size, old_size), Image.LANCZOS)

    img_resized = image.resize((new_width, new_height), resample=Image.BILINEAR)
    img_resized = img_resized.resize((original_width, original_height), resample=Image.BILINEAR)
    
    return img_resized

def change_hue(image, hue_shift):
    # Open the image
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    img_hue_shifted = functional.adjust_hue(image, hue_shift)
    
    # # Convert image to HSV color space
    # img_hsv = img.convert("HSV")
    # h, s, v = img_hsv.split()
    # # Convert hue channel to numpy array
    # h_array = np.array(h, dtype=np.uint8)
    # # Apply hue shift (adding hue_shift and wrap around at 255)
    # h_array = (h_array + hue_shift) % 256
    # # Create a new image with modified hue
    # new_h = Image.fromarray(h_array, mode='L')
    # img_hue_shifted = Image.merge("HSV", (new_h, s, v)).convert("RGB")
    return img_hue_shifted

def random_mask_image(image_path, ratio):
    image = Image.open(image_path)
    image_np = np.array(image)
    masked_image = image_np.copy()
    mask = np.random.rand(*masked_image.shape[:2]) < ratio
    if masked_image.ndim == 3:
        for c in range(masked_image.shape[2]):
            masked_image[:, :, c][mask] = 0  # Set masked pixels to 0
    else:
        masked_image[mask] = 0  # Grayscale image
    return Image.fromarray(masked_image)

def flip(image_path):
    image = Image.open(image_path)
    horizontal_flip = image.transpose(Image.FLIP_LEFT_RIGHT)
    return horizontal_flip


def shear_image(image, direction='h', intensity=0.2):
    # Load the image
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    width, height = image.size

    if direction == 'h':
        # Horizontal shearing
        shear_matrix = (1, intensity, 0,
                        0, 1, 0)
    elif direction == 'v':
        # Vertical shearing
        shear_matrix = (1, 0, 0,
                        intensity, 1, 0)
    else:
        raise ValueError("Invalid direction. Choose 'horizontal' or 'vertical'.")

    sheared_image = image.transform((width, height), Image.AFFINE, shear_matrix, resample=Image.BICUBIC)

    return sheared_image

def manipulation_chain(image_path, man1, man2):
    func, *args = man1
    processed_img = func(image_path, *args)
    func, *args = man2
    processed_img = func(processed_img, *args)
    return processed_img

def gamma_correction(image, gamma):
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    processed_img = functional.adjust_gamma(image, gamma)
    return processed_img

# def overlay_text(image_path):
#     image = Image.open(image_path).convert('RGB')
#     processed_img = aug_functional.overlay_text(image, color=(255, 255, 255),font_size=0.1,x_pos=0.25,y_pos=0.8)
#     return processed_img




