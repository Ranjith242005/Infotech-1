
import os
import numpy as np
from tfrecord.reader import tfrecord_loader

DATASET_PATH = "data/raw/bair_test_traj_0_to_255.tfrecords"
OUTPUT_PATH = "data/processed/bair_test_sequences.npz"

dataset = tfrecord_loader(
    DATASET_PATH,
    None,
    description=None
)

all_frames = []
all_actions = []

def frame_number(key):
    return int(key.split("/")[0])

print("Preparing BAIR image-action sequences...")

for record_index, record in enumerate(dataset):

    action_keys = sorted(
        [k for k in record if k.endswith("/action")],
        key=frame_number
    )

    image_keys = sorted(
        [k for k in record if k.endswith("/image_main/encoded")],
        key=frame_number
    )

    if len(action_keys) != len(image_keys) or not action_keys:
        print(f"Skipping record {record_index}: frame count mismatch")
        continue

    if [frame_number(k) for k in action_keys] != [
        frame_number(k) for k in image_keys
    ]:
        print(f"Skipping record {record_index}: frame indices mismatch")
        continue

    frames = []
    actions = []

    for action_key, image_key in zip(action_keys, image_keys):

        image = np.frombuffer(
            record[image_key], dtype=np.uint8
        ).reshape(64, 64, 3)

        action = np.asarray(
            record[action_key], dtype=np.float32
        ).reshape(4)

        frames.append(image)
        actions.append(action)

    all_frames.append(np.stack(frames))
    all_actions.append(np.stack(actions))

    if (record_index + 1) % 25 == 0:
        print(f"Processed {record_index + 1} records")

if not all_frames:
    raise RuntimeError("No valid sequences were found.")

frames_array = np.stack(all_frames)
actions_array = np.stack(all_actions)

os.makedirs("data/processed", exist_ok=True)

np.savez_compressed(
    OUTPUT_PATH,
    frames=frames_array,
    actions=actions_array
)

print("\nSequence preparation completed!")
print("Total sequences:", len(frames_array))
print("Frames shape:", frames_array.shape)
print("Actions shape:", actions_array.shape)
print("Saved to:", OUTPUT_PATH)
