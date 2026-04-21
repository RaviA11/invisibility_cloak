import cv2
import numpy as np

from config import CAMERA_INDEX, WINDOW_NAME, MIRROR_VIEW, BACKGROUND_SAMPLE_COUNT, validate
from background_model import capture_background
from mask_utils import create_cloak_mask, refine_mask, apply_cloak


def open_camera(index: int) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(index) # Opens camera
    if not camera.isOpened(): # Checks if camera was opened successfully.
        raise RuntimeError(f"Unable to access camera at index {index}.")
    return camera


def prepare_frame(frame: np.ndarray, mirror_view: bool) -> np.ndarray:
    if mirror_view: # If True, the frame is flipped horizontally to create a mirror view. 
        return cv2.flip(frame, 1)
    return frame


def add_label(image: np.ndarray, text: str) -> np.ndarray:
    labeled = image.copy() # Creates a copy of the input image to avoid modifying the original. This is important because we want to add labels to the preview panels without altering the underlying images that are used for processing and display.
    
    # The cv2.putText function is used to add text labels to the image. The parameters specify the text to be added, its position, font, size, color, thickness, and line type. This allows for clear identification of each panel in the preview (Live, Background, Output) when they are displayed side by side.
    cv2.putText(
        labeled,
        text,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return labeled

# Allows for a side by side preview of the current live feed, captured background, and live feed with cloak effect applied.
def build_preview(live_frame: np.ndarray, background: np.ndarray, output: np.ndarray) -> np.ndarray:
    live_panel = add_label(live_frame, "Live")
    background_panel = add_label(background, "Background")
    output_panel = add_label(output, "Output")
    return cv2.hconcat([live_panel, background_panel, output_panel])

# Main loop for the invisibility cloak effect. Captures background, then continuously processes live frames to apply the cloak effect until 'q' is pressed.
def main() -> None:
    validate()
    camera = open_camera(CAMERA_INDEX)

    try:
        # Necessary to capture background for cloak to have memory of what was there before.
        background = capture_background(
            camera,
            n_frames=BACKGROUND_SAMPLE_COUNT,
            mirror_view=MIRROR_VIEW,
        )

        print("Cloak effect started. Press 'q' to quit.")

        # Main live camera loop where cloak effect takes place.
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from webcam. Exiting.")
                break

            frame = prepare_frame(frame, MIRROR_VIEW)

            # Creation and polishing of the mask, followed by application of the cloak.
            raw_mask = create_cloak_mask(frame)
            polished_mask = refine_mask(raw_mask)
            cloaked_output = apply_cloak(frame, background, polished_mask)

            # side by side preview of current live feed, captured backgound , and live feed with cloak effect applied.
            preview = build_preview(frame, background, cloaked_output)
            cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    # This condition is met after q is pressed and the loop is exited, or if an excpetion came up druing execution.
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()