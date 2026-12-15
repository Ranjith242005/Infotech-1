
import os
import re
import tarfile

ARCHIVE = r"D:\WorldForge_Datasets\BAIR\sample\shard-00000.tar"
OUTPUT = r"D:\WorldForge_Datasets\BAIR\subset"

LIMIT = 500

pattern = re.compile(
    r"softmotion30_44k/train/(action_pos|video_main)/(\d+)\.(npz|mp4)$"
)

os.makedirs(OUTPUT, exist_ok=True)

with tarfile.open(ARCHIVE, "r") as tar:
    members = []

    for item in tar.getmembers():
        if item.isfile():
            match = pattern.fullmatch(item.name)
            if match:
                members.append((int(match.group(2)), item))

    # Select the first 500 unique sequence IDs.
    sequence_ids = sorted(set(number for number, _ in members))[:LIMIT]
    selected_ids = set(sequence_ids)

    selected = [
        item for number, item in members
        if number in selected_ids
    ]

    print("Sequences selected:", len(sequence_ids))
    print("Files selected:", len(selected))

    for item in selected:
        relative = item.name.split("softmotion30_44k/train/", 1)[1]
        destination = os.path.join(OUTPUT, relative)

        os.makedirs(os.path.dirname(destination), exist_ok=True)

        source = tar.extractfile(item)
        if source:
            with source, open(destination, "wb") as output:
                output.write(source.read())

print("Extraction completed!")
print("Dataset location:", OUTPUT)
