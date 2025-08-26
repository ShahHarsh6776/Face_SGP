import cv2
import numpy as np
import pickle
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

# Load known face embeddings
with open("dataset/face_classifier.pkl", "rb") as f:
    known_data = pickle.load(f)

known_ids = []
known_embeddings = []

for student_id, embeddings in known_data.items():
    # Make sure embeddings are valid arrays
    valid_embeddings = [e for e in embeddings if isinstance(e, np.ndarray) and e.ndim == 1]
    if not valid_embeddings:
        continue

    mean_embedding = np.mean(valid_embeddings, axis=0)
    known_ids.append(student_id)
    known_embeddings.append(mean_embedding)

known_embeddings = np.array(known_embeddings)

# Initialize FaceAnalysis
app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

# Input and output video
input_video_path = "Videos/sample_1.mp4"
output_video_path = "output_video_annotated.mp4"

cap = cv2.VideoCapture(input_video_path)
if not cap.isOpened():
    print("❌ Error: Unable to open video file.")
    exit()

# Video properties
frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Define video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        bbox = face.bbox.astype(int)
        embedding = face.embedding.reshape(1, -1)

        similarities = cosine_similarity(embedding, known_embeddings)
        best_idx = np.argmax(similarities)
        best_score = similarities[0][best_idx]

        if best_score > 0.6:
            label = f"{known_ids[best_idx]} ({best_score:.2f})"
            color = (0, 255, 0)
        else:
            label = f"Unknown ({best_score:.2f})"
            color = (0, 0, 255)

        # Draw bounding box and label
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
        cv2.putText(frame, label, (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    out.write(frame)

cap.release()
out.release()
print(f"✅ Annotated video saved to: {output_video_path}")
