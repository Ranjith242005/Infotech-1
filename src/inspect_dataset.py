from pathlib import Path
import numpy as np
from PIL import Image
from tfrecord.reader import tfrecord_loader

DATASET_PATH = "data/raw/bair_test_traj_0_to_255.tfrecords"

dataset = tfrecord_loader(
    DATASET_PATH,
    None,
    description=None
)

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

for index, record in enumerate(dataset):

    print("\nWORLD FORGE - IMAGE DECODING")
    print("=" * 45)

    for key, value in record.items():

        if "image_main/encoded" in key:

            print("Image feature:", key)
            print("Byte length:", len(value))

            if len(value) == 64 * 64 * 3:

                image_array = np.frombuffer(
                    value, dtype=np.uint8
                ).reshape(64, 64, 3)

                image = Image.fromarray(image_array, mode="RGB")

                image.save(output_dir / "preview_image.png")

                print("Image dimensions:", image.size)
                print("Image mode:", image.mode)
                print("Pixel range:",
                      image_array.min(),
                      image_array.max())

                print("SUCCESS: Image decoded!")

            else:
                print("Unexpected image byte length.")

        elif "action" in key or "endeffector_pos" in key:
            print("\nFeature:", key)
            print("Values:", value)

    break

print("\nInspection completed.")