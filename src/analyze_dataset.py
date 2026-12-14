from tfrecord.reader import tfrecord_loader
import numpy as np

DATASET_PATH = "data/raw/bair_test_traj_0_to_255.tfrecords"

dataset = tfrecord_loader(
    DATASET_PATH,
    None,
    description=None
)

for index, record in enumerate(dataset):

    print(f"\n========== RECORD {index + 1} ==========")

    for key, value in record.items():

        print(f"\nFeature: {key}")

        if isinstance(value, np.ndarray):
            print("Shape:", value.shape)
            print("Values:", value[:5])

        elif isinstance(value, bytes):
            print("Type: Encoded image/data")
            print("Bytes:", len(value))

        else:
            print("Type:", type(value))
            print("Value:", value)

    if index >= 4:
        break

print("\nDataset analysis completed.")