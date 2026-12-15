
import torch
import numpy as np
from PIL import Image

from video_tokenizer import VideoTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the trained tokenizer
tokenizer = VideoTokenizer(latent_channels=64).to(device)

checkpoint = torch.load(
    "checkpoints/video_tokenizer.pth",
    map_location=device,
    weights_only=True
)

tokenizer.load_state_dict(checkpoint)
tokenizer.eval()

# Load original image
image = Image.open("data/input/start.png").convert("RGB")
image = image.resize((64, 64))

array = np.asarray(image).copy()
tensor = torch.from_numpy(array)
tensor = tensor.permute(2, 0, 1).float() / 255.0
tensor = tensor.unsqueeze(0).to(device)

# Reconstruct using tokenizer
with torch.no_grad():
    reconstructed, latents = tokenizer(tensor)
    mse = torch.mean((reconstructed - tensor) ** 2).item()

psnr = 10 * np.log10(1.0 / max(mse, 1e-10))

print("Reconstruction MSE:", round(mse, 6))
print("Reconstruction PSNR:", round(psnr, 2), "dB")

# Save reconstruction
result = reconstructed[0].cpu()
result = result.permute(1, 2, 0).numpy()
result = (result.clip(0, 1) * 255).astype(np.uint8)

Image.fromarray(result).save(
    "outputs/tokenizer_reconstruction.png"
)

print("Reconstruction saved successfully.")
print("Latent shape:", tuple(latents.shape))
