import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ==================================================
# Create Output Folder
# ==================================================

output_dir = os.path.join(
    os.path.dirname(__file__),
    "Assignment_05(1)_Output"
)

os.makedirs(output_dir, exist_ok=True)


# ==================================================
# Select Input Image
# ==================================================

input_path = os.path.join(
    os.path.dirname(__file__),
    "input.jpg"
)

# Check whether input image exists
if not os.path.exists(input_path):
    raise FileNotFoundError(
        "input.jpg was not found in the same folder as this Python file!"
    )


# ==================================================
# Read Grayscale Image
# ==================================================

img = cv2.imread(
    input_path,
    cv2.IMREAD_GRAYSCALE
)

if img is None:
    raise ValueError("Unable to load input.jpg!")


# ==================================================
# 1. Gaussian Noise
# ==================================================

# Convert image to float for noise calculation
img_float = img.astype(np.float32)

# Gaussian noise parameters
mean = 0
variance = 20

# Generate Gaussian noise
gaussian_noise = np.random.normal(
    mean,
    np.sqrt(variance),
    img_float.shape
)

# Add Gaussian noise
gaussian_img = img_float + gaussian_noise

# Keep pixel values between 0 and 255
gaussian_img = np.clip(
    gaussian_img,
    0,
    255
)

# Convert back to uint8
gaussian_img = gaussian_img.astype(np.uint8)


# ==================================================
# 2. Salt and Pepper Noise
# ==================================================

# Create a copy of the original image
salt_pepper_img = img.copy()

# Noise probability
probability = 0.05

# Generate random values
random_matrix = np.random.random(img.shape)

# -----------------------------
# Salt Noise
# -----------------------------

salt_pepper_img[
    random_matrix < probability / 2
] = 255


# -----------------------------
# Pepper Noise
# -----------------------------

salt_pepper_img[
    (random_matrix >= probability / 2) &
    (random_matrix < probability)
] = 0


# ==================================================
# Display Results
# ==================================================

plt.figure(figsize=(12, 8))

# Original Image
plt.subplot(1, 3, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")

# Gaussian Noise
plt.subplot(1, 3, 2)
plt.imshow(gaussian_img, cmap="gray")
plt.title("Gaussian Noise")
plt.axis("off")

# Salt and Pepper Noise
plt.subplot(1, 3, 3)
plt.imshow(salt_pepper_img, cmap="gray")
plt.title("Salt and Pepper Noise")
plt.axis("off")

plt.tight_layout()


# ==================================================
# Save Individual Images
# ==================================================

cv2.imwrite(
    os.path.join(
        output_dir,
        "Gaussian_Noise.png"
    ),
    gaussian_img
)

cv2.imwrite(
    os.path.join(
        output_dir,
        "Salt_Pepper_Noise.png"
    ),
    salt_pepper_img
)


# ==================================================
# Save Comparison Image
# ==================================================

plt.savefig(
    os.path.join(
        output_dir,
        "Noise_Comparison.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


# ==================================================
# Show Results
# ==================================================

plt.show()

plt.close()


# ==================================================
# Completion Message
# ==================================================

print("Assignment 05(1) Completed!")
print("Input image:", input_path)
print("Output folder:", output_dir)
print("Gaussian Noise image saved.")
print("Salt and Pepper Noise image saved.")
print("Noise comparison image saved.")