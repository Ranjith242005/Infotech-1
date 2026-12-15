
import os
import cv2
import numpy as np

SOURCE = r"D:\WorldForge_Datasets\BAIR\subset"
OUTPUT = "data/processed/bair_train_500.npz"

frames_list = []
actions_list = []

action_dir = os.path.join(SOURCE, "action_pos")
video_dir = os.path.join(SOURCE, "video_main")

action_files = sorted(
    f for f in os.listdir(action_dir) if f.endswith(".npz")
)

print("Training sequences found:", len(action_files))

for count, filename in enumerate(action_files, start=1):

    sequence_id = os.path.splitext(filename)[0]

    action_path = os.path.join(action_dir, filename)
    video_path = os.path.join(video_dir, sequence_id + ".mp4")

    if not os.path.exists(video_path):
        continue

    data = np.load(action_path)
    actions = data["action"].astype(np.float32)

    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    if len(frames) != 30 or actions.shape != (30, 4):
        continue

    frames_list.append(np.asarray(frames, dtype=np.uint8))
    actions_list.append(actions)

    if count % 50 == 0:
        print("Processed:", count, "/", len(action_files))

if not frames_list:
    raise RuntimeError("No valid sequences were processed.")

frames_array = np.stack(frames_list)
actions_array = np.stack(actions_list)

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

np.savez_compressed(
    OUTPUT,
    frames=frames_array,
    actions=actions_array
)

print("\nPreparation completed!")
print("Frames shape:", frames_array.shape)
print("Actions shape:", actions_array.shape)
print("Saved to:", OUTPUT)

