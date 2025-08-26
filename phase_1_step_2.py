import os
import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis

# Initialize FaceAnalysis with GPU support
app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0)

# Paths
cropped_faces_path = 'dataset/raw_images'
embedding_save_path = 'dataset/embeddings.pkl'

# Load existing embeddings if the file exists
if os.path.exists(embedding_save_path):
    with open(embedding_save_path, 'rb') as f:
        embedding_data = pickle.load(f)
    existing_embeddings = embedding_data.get("embeddings", [])
    existing_labels = embedding_data.get("labels", [])
    print(f"🔁 Loaded existing embeddings: {len(existing_labels)}")
else:
    existing_embeddings = []
    existing_labels = []
    print("🆕 Starting with empty embedding dataset.")

# Flatten the arrays if needed
if isinstance(existing_embeddings, np.ndarray):
    existing_embeddings = list(existing_embeddings)

# Convert to set for duplicate prevention
existing_pairs = set(zip(existing_labels, [tuple(e) for e in existing_embeddings]))

# New data to append
new_embeddings = []
new_labels = []

total_images = 0
failed_images = 0

# Loop through each student folder
for student_folder in os.listdir(cropped_faces_path):
    student_path = os.path.join(cropped_faces_path, student_folder)
    if not os.path.isdir(student_path):
        continue

    student_id = student_folder.replace('_face', '')

    for image_file in os.listdir(student_path):
        image_path = os.path.join(student_path, image_file)
        img = cv2.imread(image_path)

        if img is None:
            print(f"[⚠️] Failed to read: {image_path}")
            failed_images += 1
            continue

        total_images += 1
        faces = app.get(img)

        if faces:
            embedding = faces[0].embedding
            pair_key = (student_id, tuple(embedding))

            if pair_key not in existing_pairs:
                new_embeddings.append(embedding)
                new_labels.append(student_id)
                existing_pairs.add(pair_key)
        else:
            print(f"[❌] No face detected in: {image_path}")
            failed_images += 1

# Merge new data
all_embeddings = existing_embeddings + new_embeddings
all_labels = existing_labels + new_labels

# Save updated embeddings
updated_data = {
    "embeddings": np.array(all_embeddings),
    "labels": all_labels
}

with open(embedding_save_path, 'wb') as f:
    pickle.dump(updated_data, f)

print(f"\n✅ Added {len(new_labels)} new embeddings.")
print(f"📦 Total embeddings saved: {len(all_labels)}")
print(f"📷 Total images processed: {total_images}")
print(f"❌ Total failures: {failed_images}")
