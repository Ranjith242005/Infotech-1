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
            * torch.arange(half, device=timesteps.device).float()
            / max(half - 1, 1)
        )
        angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
        embedding = torch.cat(
            [torch.sin(angles), torch.cos(angles)], dim=1
        )
        if embedding.shape[1] < self.dim:
            embedding = F.pad(embedding, (0, self.dim - embedding.shape[1]))
        return self.mlp(embedding)


class ActionConditionedDiT(nn.Module):
    def __init__(
        self,
        latent_channels=64,
        context_frames=4,
        action_dim=4,
        hidden_dim=128,
        depth=4,
        num_heads=4,
        patch_size=2
    ):
        super().__init__()

        self.latent_channels = latent_channels
        self.context_frames = context_frames
        self.patch_size = patch_size

        self.patch_embed = nn.Conv2d(
            latent_channels * (context_frames + 1),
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
            layer, num_layers=depth
        )

        self.output_norm = nn.LayerNorm(hidden_dim)

        self.output_projection = nn.ConvTranspose2d(
            hidden_dim,
            latent_channels,
            kernel_size=patch_size,
            stride=patch_size
        )

        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(self, context_latents, noisy_latents, timesteps, actions):
        batch_size = noisy_latents.shape[0]

        expected_context = (
            batch_size,
            self.context_frames,
            self.latent_channels,
            16,
            16
        )

        if tuple(context_latents.shape) != expected_context:
            raise ValueError(
                f"Expected context {expected_context}, got {tuple(context_latents.shape)}"
            )

        if noisy_latents.shape != (
            batch_size, self.latent_channels, 16, 16
        ):
            raise ValueError("Unexpected noisy latent shape.")

        if actions.shape != (batch_size, 4):
            raise ValueError("Actions must have shape [B, 4].")

        if timesteps.ndim == 0:
            timesteps = timesteps.expand(batch_size)

        context = context_latents.reshape(
            batch_size,
            self.context_frames * self.latent_channels,
            16,
            16
        )

        combined = torch.cat([context, noisy_latents], dim=1)

        tokens = self.patch_embed(combined)
        height, width = tokens.shape[-2:]
        tokens = tokens.flatten(2).transpose(1, 2)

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
            batch_size, -1, height, width
        )

        return self.output_projection(tokens)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActionConditionedDiT().to(device)

    context = torch.randn(2, 4, 64, 16, 16, device=device)
    noisy = torch.randn(2, 64, 16, 16, device=device)
    timestep = torch.randint(0, 1000, (2,), device=device)
    action = torch.randn(2, 4, device=device)

    output = model(context, noisy, timestep, action)
    print("Context:", context.shape)
    print("Predicted noise:", output.shape)
    print("Device:", device)
    print("DiT model test successful.")