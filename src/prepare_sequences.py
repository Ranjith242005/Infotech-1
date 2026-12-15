
import re
from tfrecord.reader import tfrecord_loader

DATASET_PATH = "data/raw/bair_test_traj_0_to_255.tfrecords"

dataset = tfrecord_loader(
    DATASET_PATH,
    None,
    description=None
)

def frame_number(key):
    return int(key.split("/")[0])

for record_index, record in enumerate(dataset):

    action_keys = sorted(
        [k for k in record if k.endswith("/action")],
        key=frame_number
    )

    image_keys = sorted(
        [k for k in record if k.endswith("/image_main/encoded")],
        key=frame_number
    )

    action_frames = [frame_number(k) for k in action_keys]
    image_frames = [frame_number(k) for k in image_keys]

    print(f"\nRecord {record_index + 1}")
    print("Action frames:", len(action_keys))
    print("Image frames:", len(image_keys))
    print("Frame indices match:", action_frames == image_frames)

    for action_key, image_key in zip(action_keys[:5], image_keys[:5]):
        action = record[action_key]

        print(
            f"Frame {frame_number(action_key)} | "
            f"Action shape: {action.shape} | "
            f"Action: {action}"
        )

    if record_index >= 2:
        break

print("\nAlignment inspection completed.")
