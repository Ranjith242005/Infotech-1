
import os
import torch
import numpy as np
from PIL import Image

from model import ActionConditionedDiT
from video_tokenizer import VideoTokenizer


# ---------------- CONFIGURATION ----------------

INPUT_IMAGE = "data/input/start.png"
OUTPUT_IMAGE = "outputs/generated_next_frame.png"

TOKENIZER_PATH = "checkpoints/video_tokenizer.pth"
MODEL_PATH = "checkpoints/worldforge_dit_testprototype.pth"

LATENT_CHANNELS = 64
DIFFUSION_STEPS = 1000
INFERENCE_STEPS = 50

# Initial neutral action.
# These are raw BAIR action values, not calibrated movement commands.
ACTION = [0.0, 0.0, 0.0, 0.0]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- LOAD IMAGE ----------------

def load_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Starting image not found: {path}"
        )

    image = Image.open(path).convert("RGB")
    image = image.resize((64, 64))

    array = np.asarray(image).copy()

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1).float() / 255.0

    return tensor.unsqueeze(0).to(DEVICE)


# ---------------- LOAD CHECKPOINTS ----------------

def load_models():
    tokenizer = VideoTokenizer(
        latent_channels=LATENT_CHANNELS
    ).to(DEVICE)

    tokenizer_checkpoint = torch.load(
        TOKENIZER_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if "model_state_dict" in tokenizer_checkpoint:
        tokenizer_checkpoint = tokenizer_checkpoint[
            "model_state_dict"
        ]

    tokenizer.load_state_dict(tokenizer_checkpoint)
    tokenizer.eval()

    model = ActionConditionedDiT(
        latent_channels=64,
        action_dim=4,
        hidden_dim=128,
        depth=4,
        num_heads=4,
        patch_size=2
    ).to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Both models loaded successfully.")

    return tokenizer, model


# ---------------- DIFFUSION SAMPLING ----------------

@torch.no_grad()
def generate_latent(model, previous_latents, action):

    betas = torch.linspace(
        1e-4,
        0.02,
        DIFFUSION_STEPS,
        device=DEVICE
    )

    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    # Begin from random noise.
    noisy_latents = torch.randn_like(previous_latents)

    time_indices = torch.linspace(
        DIFFUSION_STEPS - 1,
        0,
        INFERENCE_STEPS,
        device="cpu"
    ).long().tolist()

    for index, timestep in enumerate(time_indices):

        t = torch.tensor(
            [timestep],
            device=DEVICE,
            dtype=torch.long
        )

        predicted_noise = model(
            previous_latents,
            noisy_latents,
            t,
            action
        )

        alpha_bar = alpha_bars[timestep]

        predicted_clean = (
            noisy_latents
            - torch.sqrt(1.0 - alpha_bar) * predicted_noise
        ) / torch.sqrt(alpha_bar)

        if index + 1 < len(time_indices):
            next_timestep = time_indices[index + 1]
            alpha_bar_previous = alpha_bars[next_timestep]
        else:
            alpha_bar_previous = torch.tensor(
                1.0,
                device=DEVICE
            )

        # Deterministic DDIM update.
        noisy_latents = (
            torch.sqrt(alpha_bar_previous) * predicted_clean
            + torch.sqrt(1.0 - alpha_bar_previous)
            * predicted_noise
        )

    return noisy_latents


# ---------------- GENERATE NEXT FRAME ----------------

def main():

    os.makedirs("outputs", exist_ok=True)

    print("Device:", DEVICE)
    print("Loading starting image...")

    image = load_image(INPUT_IMAGE)

    tokenizer, model = load_models()

    action = torch.tensor(
        [ACTION],
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        previous_latents = tokenizer.encode(image)

        print("Starting latent shape:", previous_latents.shape)

        generated_latents = generate_latent(
            model,
            previous_latents,
            action
        )

        generated_image = tokenizer.decode(
            generated_latents
        )

    generated_image = generated_image.clamp(0, 1)

    output = generated_image[0].cpu()
    output = output.permute(1, 2, 0).numpy()
    output = (output * 255).astype(np.uint8)

    Image.fromarray(output).save(OUTPUT_IMAGE)

    print("\nFrame generation completed!")
    print("Saved image:", OUTPUT_IMAGE)


if __name__ == "__main__":
    main()
