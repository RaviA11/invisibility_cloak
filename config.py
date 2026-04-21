import numpy as np

CAMERA_INDEX = 0
WINDOW_NAME = "Invisibility Cloak"
MIRROR_VIEW = True

BACKGROUND_SAMPLE_COUNT = 45 # Number of frames to capture for background modeling. More frames can lead to a more stable background but will take longer to capture.

# HSV color thresholds for red detection. Red is tricky because it wraps around the hue spectrum, so two ranges are utilized.
RED_LOW_1 = np.array([0, 150, 50], dtype=np.uint8)
RED_HIGH_1 = np.array([10, 255, 200], dtype=np.uint8)

RED_LOW_2 = np.array([170, 150, 50], dtype=np.uint8)
RED_HIGH_2 = np.array([180, 255, 200], dtype=np.uint8)

MORPH_KERNEL_SIZE = 3 # Size of the kernel used for morphological operations. A larger kernel will have a stronger effect on noise removal and gap filling, but may also erode finer details.
MASK_BLUR_SIZE = 15 # Size of the kernel used for Gaussian blurring of the mask. A larger blur will create softer edges for the cloak effect, but may also cause more bleeding of the background into non-cloak areas. Must be a positive odd number.

# Just some basic validation to catch possible configuration issues before the main program runs.
def validate() -> None:
    if BACKGROUND_SAMPLE_COUNT <= 0:
        raise ValueError("BACKGROUND_SAMPLE_COUNT must be greater than 0.")

    if MORPH_KERNEL_SIZE <= 0:
        raise ValueError("MORPH_KERNEL_SIZE must be greater than 0.")

    if MASK_BLUR_SIZE <= 0 or MASK_BLUR_SIZE % 2 == 0:
        raise ValueError("MASK_BLUR_SIZE must be a positive odd number.")