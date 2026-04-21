import cv2
import numpy as np


def capture_background(camera: cv2.VideoCapture, n_frames: int = 45, mirror_view: bool = True) -> np.ndarray:
    """
    Collect a set of frames from the webcam and compute a median background model.
    Median is used because it is less sensitive than averaging to brief motion.
    """
    print("Capturing background. Please step out of view.")

    collected_frames = []
    captured = 0

    # Loop captures frames until it reaches the specified number of frames. Each frame is converted to float32 for more accurate median calculation later on.
    while captured < n_frames:
        ok, frame = camera.read() # ok is a boolean indicating if the frame was successfully read, and frame is the actual image data.
        if not ok: # If frame was not successfully captured, print a warning and skip to the next iteraiton of loop
            continue
        
        # If True, the frame is flipped horizontally to create a mirror view. 
        if mirror_view:
            frame = cv2.flip(frame, 1)

        # Each captured frame is converted to float32 and added to the list of collected frames. This is done to ensure that the median calculation later on is more accurate, as it can handle a wider range of values without overflow issues that can arise with uint8.
        collected_frames.append(frame.astype(np.float32))
        captured += 1 # Loop counter

    # Error to warn if no frames were captured, which would indicate a problem with the webcam or the capture process. This is important because without any frames, background model can not be created, and the cloak effect will not work at all.
    if captured == 0:
        raise RuntimeError("No background frames were captured.")

    stacked = np.stack(collected_frames, axis=0) # The list of collected frames is stacked into a single 4D array, where the first dimension indexes the individual frames, and the next three dimensions represent the height, width, and color channels of the images. This structure allows for efficient computation of the median across all captured frames.
    background = np.median(stacked, axis=0) # Computes the median
    # Clip to valid pixel range and convert back to uint8 for OpenCV compatibility
    background = np.clip(background, 0, 255).astype(np.uint8) 

    print(f"Background capture complete using {captured} frames.")
    return background