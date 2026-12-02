import cv2
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
names = []

person_folders = sorted(os.listdir(DATASET_DIR))

for person_id, person_name in enumerate(person_folders):

    person_path = os.path.join(DATASET_DIR, person_name)

    if not os.path.isdir(person_path):
        continue

    names.append(person_name)

    for image_name in os.listdir(person_path):

        image_path = os.path.join(person_path, image_name)
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        image = cv2.resize(image, (200, 200))

        faces.append(image)
        labels.append(person_id)

if len(faces) == 0:
    print("No training images found!")
else:
    recognizer.train(faces, np.array(labels))

    model_path = os.path.join(BASE_DIR, "trainer.yml")
    recognizer.save(model_path)

    print("Training completed successfully!")
    print("Total training images:", len(faces))
    print("Person names:", names)
    print("Model saved as trainer.yml")
