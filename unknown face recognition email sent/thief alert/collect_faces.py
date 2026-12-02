import cv2
import os

# Get project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset folder
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

# Load Haar Cascade from OpenCV installation
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    print("Error: Face detector not loaded!")
    exit()

# Enter person's name
name = input("Enter person name: ")

folder = os.path.join(DATASET_DIR, name)
os.makedirs(folder, exist_ok=True)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Camera not opening!")
    exit()

count = 0

print("Look at the camera.")
print("Press Q to stop.")

while True:
    ret, frame = camera.read()

    if not ret:
        print("Camera frame not received.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:
        count += 1

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        image_path = os.path.join(folder, f"{count}.jpg")
        cv2.imwrite(image_path, face)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.putText(
            frame, f"Images: {count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

    cv2.imshow("Face Collection", frame)

    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print("Face collection completed!")
print("Total images collected:", count)
