from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class WorldForgeDataset(Dataset):
    def __init__(self, data_path, context_frames=4):
        self.data = np.load(data_path)
        self.latents = self.data["latents"].astype(np.float32)
        self.actions = self.data["actions"].astype(np.float32)

        self.context_frames = context_frames
        self.samples = []

        sequence_count, frame_count = self.latents.shape[:2]

        for sequence_index in range(sequence_count):
            for target_index in range(context_frames, frame_count):
                self.samples.append(
                    (sequence_index, target_index)
                )

        print("Sequences:", sequence_count)
        print("Context frames:", context_frames)
        print("Total training samples:", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sequence_index, target_index = self.samples[index]

        context = self.latents[
            sequence_index,
            target_index - self.context_frames:target_index
        ]

        action = self.actions[
            sequence_index, target_index - 1
        ]

        target = self.latents[
            sequence_index, target_index
        ]

        return (
            torch.from_numpy(context.copy()),
            torch.from_numpy(action.copy()),
            torch.from_numpy(target.copy())
        )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    path = root / "data" / "processed" / "bair_train_500_latents.npz"

    dataset = WorldForgeDataset(path)

    context, action, target = dataset[0]

    print("Context shape:", context.shape)
    print("Action shape:", action.shape)
    print("Target shape:", target.shape)