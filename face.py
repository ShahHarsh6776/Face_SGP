import os
from PIL import Image
from facenet_pytorch import MTCNN
import torch

input_frames_folder = 'dataset/23DIT039_face'
output_faces_folder = 'dataset/23DIT039'

os.makedirs(output_faces_folder, exist_ok=True)

# Initialize MTCNN
mtcnn = MTCNN(image_size=160, margin=20, keep_all=False, post_process=True)

for filename in os.listdir(input_frames_folder):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        frame_path = os.path.join(input_frames_folder, filename)
        img = Image.open(frame_path).convert('RGB')

        face_tensor = mtcnn(img)
        if face_tensor is not None and isinstance(face_tensor, torch.Tensor):
            # Convert tensor to image
            face_np = (face_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
            face_img = Image.fromarray(face_np, mode='RGB')

            output_path = os.path.join(output_faces_folder, f"face_{filename}")
            face_img.save(output_path)
            print(f"[✅] Cropped face saved: {output_path}")
        else:
            print(f"[⚠️] No face detected in {filename}")

print("[DONE] Face cropping finished.")
