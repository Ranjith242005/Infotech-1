
import torch
import torch.nn as nn


class VideoTokenizer(nn.Module):
    def __init__(self, latent_channels=64):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, latent_channels, 3, padding=1),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                latent_channels, 64, 4,
                stride=2, padding=1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                64, 32, 4,
                stride=2, padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def encode(self, frames):
        return self.encoder(frames)

    def decode(self, latents):
        return self.decoder(latents)

    def forward(self, frames):
        latents = self.encode(frames)
        reconstructed = self.decode(latents)
        return reconstructed, latents


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = VideoTokenizer().to(device)

    sample = torch.rand(2, 3, 64, 64).to(device)

    reconstructed, latents = model(sample)

    print("Device:", device)
    print("Input shape:", sample.shape)
    print("Latent shape:", latents.shape)
    print("Reconstructed shape:", reconstructed.shape)
    print("Tokenizer test completed!")
