
import tensorflow_datasets as tfds

print("Checking BAIR dataset information...")

builder = tfds.builder("bair_robot_pushing_small")

print("\nDataset:", builder.name)
print("Description:", builder.info.description)
print("\nAvailable splits:")

for split_name, split_info in builder.info.splits.items():
    print(f"{split_name}: {split_info.num_examples} examples")

print("\nDataset metadata check completed.")
