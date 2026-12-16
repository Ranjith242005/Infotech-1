
import os
import cv2
import numpy as np

INPUT_PATH = "data/processed/bair_train_500.npz"
OUTPUT_DIR = "data/processed/worldforge_frames"

os.makedirs(OUTPUT_DIR, exist_ok=True)

data = np.load(INPUT_PATH)
frames = data["frames"]

print("Original dataset:", frames.shape)

processed = []

for sequence_index in range(len(frames)):
    sequence_frames = []

    for frame_index, frame in enumerate(frames[sequence_index]):
        # Convert RGB to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # Resize to 128 x 128
        resized = cv2.resize(
            frame_bgr, (128, 128),
            interpolation=cv2.INTER_LINEAR
        )

        # Normalize pixel values to [0, 1]
        normalized = resized.astype(np.float32) / 255.0

        sequence_frames.append(normalized)

        # Save individual processed frame
        filename = (
            f"seq_{sequence_index:04d}_"
            f"frame_{frame_index:03d}.jpg"
        )

        cv2.imwrite(
            os.path.join(OUTPUT_DIR, filename),
            resized,
            [cv2.IMWRITE_JPEG_QUALITY, 90]
        )

    processed.append(sequence_frames)

processed = np.asarray(processed, dtype=np.float32)

np.save(
    os.path.join(OUTPUT_DIR, "normalized_frames.npy"),
    processed
)

print("\nVideo processing completed!")
print("Processed frames:", processed.shape)
print("Normalized range:", processed.min(), processed.max())
print("Saved individual frames to:", OUTPUT_DIR)
print("Saved normalized dataset to normalized_frames.npy")
