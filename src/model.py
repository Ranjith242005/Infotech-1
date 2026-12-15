
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, timesteps):
        half = self.dim // 2

        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(
                half, device=timesteps.device
            ).float()
            / max(half - 1, 1)
        )

        angles = (
            timesteps.float().unsqueeze(1)
            * frequencies.unsqueeze(0)
        )

        embedding = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=1
        )

        if embedding.shape[1] < self.dim:
            embedding = F.pad(
                embedding,
                (0, self.dim - embedding.shape[1])
            )

        return self.mlp(embedding)


class ActionConditionedDiT(nn.Module):
    """
    Predict noise in the next-frame latent.

    previous_latents: [B, 64, 16, 16]
    noisy_latents:    [B, 64, 16, 16]
    timesteps:        [B]
    actions:          [B, 4]

    output:           [B, 64, 16, 16]
    """

    def __init__(
        self,
        latent_channels=64,
        action_dim=4,
        hidden_dim=128,
        depth=4,
        num_heads=4,
        patch_size=2
    ):
        super().__init__()

        self.patch_size = patch_size
        self.latent_channels = latent_channels

        # Combine previous-frame and noisy next-frame latents.
        self.patch_embed = nn.Conv2d(
            latent_channels * 2,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(1, 64, hidden_dim)
        )

        self.time_embedding = TimeEmbedding(hidden_dim)

        self.action_embedding = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=depth
        )

        self.output_norm = nn.LayerNorm(hidden_dim)

        self.output_projection = nn.ConvTranspose2d(
            hidden_dim,
            latent_channels,
            kernel_size=patch_size,
            stride=patch_size
        )

        nn.init.normal_(
            self.position_embedding,
            std=0.02
        )

    def forward(
        self,
        previous_latents,
        noisy_latents,
        timesteps,
        actions
    ):

        if previous_latents.shape != noisy_latents.shape:
            raise ValueError(
                "Previous and noisy latents must have matching shapes."
            )

        batch_size, channels, height, width = noisy_latents.shape

        if channels != self.latent_channels:
            raise ValueError("Unexpected latent channel count.")

        if actions.shape != (batch_size, 4):
            raise ValueError("Actions must have shape [B, 4].")

        if timesteps.ndim == 0:
            timesteps = timesteps.expand(batch_size)

        # Combine previous frame and noisy target frame.
        combined_latents = torch.cat(
            [previous_latents, noisy_latents],
            dim=1
        )

        tokens = self.patch_embed(combined_latents)

        token_height, token_width = tokens.shape[-2:]
        tokens = tokens.flatten(2).transpose(1, 2)

        if tokens.shape[1] != self.position_embedding.shape[1]:
            raise ValueError(
                "Expected 16x16 latent input and patch size 2."
            )

        # Add timestep and action conditioning.
        condition = (
            self.time_embedding(timesteps)
            + self.action_embedding(actions)
        )

        tokens = (
            tokens
            + self.position_embedding
            + condition.unsqueeze(1)
        )

        tokens = self.transformer(tokens)
        tokens = self.output_norm(tokens)

        tokens = tokens.transpose(1, 2).reshape(
            batch_size,
            -1,
            token_height,
            token_width
        )

        predicted_noise = self.output_projection(tokens)

        return predicted_noise


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Testing WorldForge Context-Aware DiT")
    print("Device:", device)

    model = ActionConditionedDiT().to(device)

    previous_latents = torch.randn(
        1, 64, 16, 16, device=device
    )

    noisy_latents = torch.randn(
        1, 64, 16, 16, device=device
    )

    timesteps = torch.randint(
        0, 1000, (1,), device=device
    )

    actions = torch.randn(
        1, 4, device=device
    )

    with torch.no_grad():
        prediction = model(
            previous_latents,
            noisy_latents,
            timesteps,
            actions
        )

    print("Previous latent:", previous_latents.shape)
    print("Noisy latent:", noisy_latents.shape)
    print("Action:", actions.shape)
    print("Predicted noise:", prediction.shape)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("Context-aware DiT test completed successfully!")
