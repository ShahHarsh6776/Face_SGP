import os
import cv2
from tqdm import tqdm
import insightface

# Initialize insightface app
app = insightface.app.FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

def detect_and_crop_faces():
    input_dir = "dataset"    # Default input folder
    output_dir = "cropped_faces"        # Default output folder
    os.makedirs(output_dir, exist_ok=True)

    for student_folder in tqdm(os.listdir(input_dir), desc="Processing Students"):
        student_path = os.path.join(input_dir, student_folder)

        # Skip if not a folder (fix for WinError 267)
        if not os.path.isdir(student_path):
            continue

        save_path = os.path.join(output_dir, student_folder)
        os.makedirs(save_path, exist_ok=True)

        for img_name in os.listdir(student_path):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            img_path = os.path.join(student_path, img_name)
            image = cv2.imread(img_path)

            if image is None:
                continue

            faces = app.get(image)
            for idx, face in enumerate(faces):
                x1, y1, x2, y2 = [int(i) for i in face.bbox]
                cropped = image[y1:y2, x1:x2]
                if cropped.size == 0:
                    continue

                face_filename = f"{os.path.splitext(img_name)[0]}_face{idx}.jpg"
                cv2.imwrite(os.path.join(save_path, face_filename), cropped)

    print(f"✅ Face cropping complete. Output saved to '{output_dir}'")

if __name__ == "__main__":
    detect_and_crop_faces()
