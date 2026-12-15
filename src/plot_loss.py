
import os
import numpy as np
import matplotlib.pyplot as plt

path = "outputs/diffusion_loss_history.npy"

if not os.path.exists(path):
    raise FileNotFoundError("Loss history file not found.")

losses = np.load(path)

epochs = range(1, len(losses) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, losses, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Average Training Loss")
plt.title("WorldForge Diffusion Training Loss")
plt.xticks(list(epochs))
plt.grid(True)
plt.tight_layout()

os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/diffusion_loss_curve.png", dpi=150)
plt.show()

print("Epoch losses:", losses)
print("Loss graph saved to outputs/diffusion_loss_curve.png")
