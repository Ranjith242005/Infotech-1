
import numpy as np

DATASET_PATH = "data/processed/bair_test_sequences.npz"

print("Loading prepared sequences...")

data = np.load(DATASET_PATH)

frames = data["frames"]
actions = data["actions"]

print("\nDataset verification:")
print("Frames shape:", frames.shape)
print("Actions shape:", actions.shape)

print("\nData types:")
print("Frames:", frames.dtype)
print("Actions:", actions.dtype)

print("\nPixel range:", frames.min(), "to", frames.max())
print("First action:", actions[0, 0])

assert frames.shape == (256, 30, 64, 64, 3)
assert actions.shape == (256, 30, 4)
assert np.isfinite(actions).all()

print("\nDataset verification PASSED!")
