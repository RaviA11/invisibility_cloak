import cv2
import numpy as np
from config import (
    RED_LOW_1,
    RED_HIGH_1,
    RED_LOW_2,
    RED_HIGH_2,
    MORPH_KERNEL_SIZE,
    MASK_BLUR_SIZE,
)


def create_cloak_mask(frame: np.ndarray) -> np.ndarray:
    """
    Detect red regions in HSV space.
    Two ranges are needed because red wraps around the hue boundary.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) # Convert the input frame from BGR color space (used by OpenCV) to HSV color space. HSV is often used for color-based segmentation tasks because it separates chromatic content (hue and saturation) from intensity (value), making it easier to define color ranges for masking.

    lower_red_mask = cv2.inRange(hsv, RED_LOW_1, RED_HIGH_1) # First red range mask is created by thresholding the HSV image to get only the pixels that fall within the specified lower red hue range. This results in a binary mask where pixels in the red range are white (255) and all other pixels are black (0).
    upper_red_mask = cv2.inRange(hsv, RED_LOW_2, RED_HIGH_2) # Second red range mask is created similarly, but this time for the upper red hue range. This is necessary because red hues are represented at both the low and high ends of the hue spectrum in HSV color space, so two separate masks are necessary in order to capture the full range of red colors.

    # Here the two masks are combined to get the full range of red hues. This is a necessary step due to being red being represented at both the low and high ends of the hue spectrum in HSV color space.
    combined_mask = cv2.bitwise_or(lower_red_mask, upper_red_mask)
    return combined_mask


def refine_mask(mask: np.ndarray) -> np.ndarray:
    """
    This function performs morphological operations and blurring to clean up the raw mask.
    Morphological opening removes small noise, dilation fills in gaps, and Gaussian blur smooths edges for a more natural effect.
    """
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), dtype=np.uint8) # A structuring element (kernel) is created for morphological operations. This kernel is a square matrix of ones with dimensions defined by MORPH_KERNEL_SIZE. The kernel is used to determine the neighborhood for morphological transformations, such as opening and dilation, which help to clean up the mask by removing noise and filling gaps.

    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    dilated = cv2.dilate(opened, kernel, iterations=1)
    blurred = cv2.GaussianBlur(dilated, (MASK_BLUR_SIZE, MASK_BLUR_SIZE), 0)

    return blurred


def apply_cloak(frame: np.ndarray, background: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Replaces cloak pixels in the current frame with pixels from the saved background.
    """
    visible_area_mask = cv2.bitwise_not(mask) # The visible area mask is created by inverting the refined cloak mask. This means that the areas corresponding to the cloak (where the mask is white) will become black (0) in the visible area mask, and all other areas will become white (255). This allows for separating the cloak region from the rest of the frame when applying the effect.

    background_part = cv2.bitwise_and(background, background, mask=mask) # The background part of the output is created by applying the refined cloak mask to the saved background image. This means that only the pixels in the background that correspond to the cloak region (where the mask is white) will be retained, while all other pixels will be set to black (0). This effectively extracts the portion of the background that will be visible through the cloak.
    visible_part = cv2.bitwise_and(frame, frame, mask=visible_area_mask) # The visible part of the output is created by applying the visible area mask to the current frame. This means that only the pixels in the current frame that correspond to the non-cloak region (where the visible area mask is white) will be retained, while all other pixels will be set to black (0). This effectively extracts the portion of the current frame that will remain visible and not be replaced by the background.

    return cv2.add(background_part, visible_part)