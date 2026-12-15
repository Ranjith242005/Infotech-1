
import os
import glob
import numpy as np

BASE = r"D:\WorldForge_Datasets\BAIR\subset"

action_files = sorted(
    glob.glob(os.path.join(BASE, "action_pos", "*.npz"))
)

video_files = sorted(
    glob.glob(os.path.join(BASE, "video_main", "*.mp4"))
)

print("Action files:", len(action_files))
print("Video files:", len(video_files))

if not action_files or not video_files:
    raise FileNotFoundError("Extracted dataset files not found.")

# Inspect first action file
data = np.load(action_files[0])

print("\nAction file:", os.path.basename(action_files[0]))
print("Available keys:", data.files)

for key in data.files:
    array = data[key]
    print(
        key,
        "| Shape:", array.shape,
        "| Data type:", array.dtype
    )

# Inspect first video file
video_path = video_files[0]

print("\nVideo file:", os.path.basename(video_path))
print("Video size (MB):", round(os.path.getsize(video_path) / 1e6, 3))

try:
    import cv2

    video = cv2.VideoCapture(video_path)

    print("Video opened:", video.isOpened())
    print("Frame count:", int(video.get(cv2.CAP_PROP_FRAME_COUNT)))
    print("FPS:", video.get(cv2.CAP_PROP_FPS))
    print("Width:", int(video.get(cv2.CAP_PROP_FRAME_WIDTH)))
    print("Height:", int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    video.release()

except ImportError:
    print("OpenCV is not installed yet.")
