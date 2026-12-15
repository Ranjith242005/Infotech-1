
import torch
import torch.nn as nn


class ActionConditionedDenoiser(nn.Module):
    """
    Lightweight action-conditioned latent denoiser.

    Input:
        noisy_latents: [B, T, 64, 16, 16]
        actions:       [B, T, 4]
        timesteps:     [B]

    Output:
        predicted_noise: [B, T, 64, 16, 16]
    """

    def __init__(
        self,
        latent_channels=64,
        action_dim=4,
        hidden_dim=128,
        num_timesteps=1000
    ):
        super().__init__()

        self.time_embedding = nn.Embedding(
            num_timesteps, 32
        )

        self.action_embedding = nn.Sequential(
            nn.Linear(action_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

        self.input_layer = nn.Conv2d(
            latent_channels + 64,
            hidden_dim,
            kernel_size=3,
            padding=1
        )

        self.network = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.ReLU(),

            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(hidden_dim, latent_channels, 3, padding=1)
        )

        self.num_timesteps = num_timesteps

    def forward(self, noisy_latents, actions, timesteps):

        batch_size, frames, channels, height, width = (
            noisy_latents.shape
        )

        if actions.shape != (batch_size, frames, 4):
            raise ValueError("Actions must have shape [B, T, 4]")

        time_features = self.time_embedding(timesteps.long())
        action_features = self.action_embedding(actions)

        time_features = time_features.unsqueeze(1).expand(
            -1, frames, -1
        )

        condition = torch.cat(
            [time_features, action_features], dim=-1
        )

        latent_frames = noisy_latents.reshape(
            batch_size * frames,
            channels,
            height,
            width
        )

        condition = condition.reshape(
            batch_size * frames, 64, 1, 1
        ).expand(-1, -1, height, width)

        combined = torch.cat([latent_frames, condition], dim=1)

        features = self.input_layer(combined)
        predicted_noise = self.network(features)

        return predicted_noise.reshape(
            batch_size, frames, channels, height, width
        )
