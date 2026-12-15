
import os
import cv2
import numpy as np

BASE = r"D:\WorldForge_Datasets\BAIR\subset"

sequence_id = "1000"

video_path = os.path.join(
    BASE, "video_main", sequence_id + ".mp4"
)
action_path = os.path.join(
    BASE, "action_pos", sequence_id + ".npz"
)

os.makedirs("outputs/bair_preview", exist_ok=True)

# Read actions
data = np.load(action_path)
actions = data["action"]
positions = data["endeffector_pos"]

# Read video
cap = cv2.VideoCapture(video_path)

frames = []
while True:
    success, frame = cap.read()
    if not success:
        break
    frames.append(frame)

cap.release()

print("Frames extracted:", len(frames))
print("Actions shape:", actions.shape)
print("Positions shape:", positions.shape)

# Save first, middle and last frames
for index in [0, 15, 29]:
    if index < len(frames):
        path = f"outputs/bair_preview/frame_{index}.png"
        cv2.imwrite(path, frames[index])
        print("Saved:", path)

print("\nAction statistics:")
print("Minimum:", actions.min(axis=0))
print("Maximum:", actions.max(axis=0))
print("Mean:", actions.mean(axis=0))

print("\nSequence preview completed!")
