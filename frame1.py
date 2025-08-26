import cv2
import os
import numpy as np

# ==============================
# 📌 USER INPUTS
video_path = "Videos/D24DIT091.mp4"  # Change this to your video file name
output_folder = "dataset/raw_images/D24DIT091_face"  # Change this to your desired output folder
base_filename = "frame"  # Change this to your desired base filename
frames_to_extract = 30  # Change this to your desired number of frames
# ==============================

# Ensure output folder exists
os.makedirs(output_folder, exist_ok=True)

def extract_frames(video_file, num_frames=25):
    """Extract evenly spaced frames from a video."""
    cap = cv2.VideoCapture(video_file)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_ids = np.linspace(0, total_frames-1, num_frames, dtype=int)
    frames = []
    idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx in frame_ids:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames

# Process video
print(f"[INFO] Extracting {frames_to_extract} frames from: {video_path}")
frames = extract_frames(video_path, frames_to_extract)

# Save frames
for i, frame in enumerate(frames):
    frame_path = os.path.join(output_folder, f"{base_filename}_frame{i+1:03d}.jpg")
    cv2.imwrite(frame_path, frame)

print(f"[✅] Saved {len(frames)} frames in '{output_folder}' with base name '{base_filename}'")
