
import os
import numpy as np
from PIL import Image
from tfrecord.reader import tfrecord_loader

DATASET_PATH = "data/raw/bair_test_traj_0_to_255.tfrecords"

dataset = tfrecord_loader(
    DATASET_PATH,
    None,
    description=None
)

print("Extracting preview image...")

for record in dataset:
    image_key = next(
        (key for key in record if key.endswith("image_main/encoded")),
        None
    )

    if image_key is None:
        print("No main camera image found.")
        break

    image_data = record[image_key]

    image_array = np.frombuffer(
        image_data, dtype=np.uint8
    ).reshape(64, 64, 3)

    os.makedirs("outputs", exist_ok=True)

    image = Image.fromarray(image_array)
    image = image.resize((512, 512))

    image.save("outputs/preview_image.png")

    print("Preview saved: outputs/preview_image.png")
    print("Original image shape:", image_array.shape)
    break
