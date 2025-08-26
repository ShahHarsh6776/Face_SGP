import cv2
import pickle
import numpy as np
import os
from insightface.app import FaceAnalysis
from sklearn.preprocessing import LabelEncoder

# --------- Config ---------
input_folder = 'predict/sample_2'     # Folder containing input images
output_folder = 'predict/results_s_2'      # Folder to save predicted images
classifier_path = 'dataset/face_classifier.pkl'
confidence_threshold = 0.7
use_gpu = True
# --------------------------

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Load face detection & embedding model
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
app = FaceAnalysis(name='buffalo_l', providers=providers)
app.prepare(ctx_id=0 if use_gpu else -1)

# Load classifier
with open(classifier_path, 'rb') as f:
    classifier, label_encoder = pickle.load(f)

# Process each image in the input folder
for image_name in os.listdir(input_folder):
    if image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        input_path = os.path.join(input_folder, image_name)
        output_path = os.path.join(output_folder, f"predicted_{image_name}")

        # Read image
        image = cv2.imread(input_path)
        if image is None:
            print(f"❌ Cannot load image: {input_path}")
            continue

        # Detect faces
        faces = app.get(image)

        # Predict each face
        for face in faces:
            bbox = face.bbox.astype(int)
            embedding = face.embedding.reshape(1, -1)

            # Predict label
            probabilities = classifier.predict_proba(embedding)
            max_prob = np.max(probabilities)
            predicted_label = label_encoder.inverse_transform([np.argmax(probabilities)])[0]

            # Display name or unknown
            label_text = predicted_label if max_prob > confidence_threshold else "Unknown"

            # Draw on image
            cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            cv2.putText(image, label_text, (bbox[0], bbox[1] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Save result
        cv2.imwrite(output_path, image)
        print(f"✅ Processed {image_name} -> {output_path}")

print(f"✅ All predictions completed. Results saved in: {output_folder}")
