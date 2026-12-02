
import cv2
import os
import time
import smtplib
import mimetypes
from email.message import EmailMessage
from datetime import datetime

# ---------------- EMAIL SETTINGS ----------------
EMAIL = "m.madhusri2015@gmail.com"
PASSWORD = "gcbc xaud fdpv tczs"
SEND_TO_EMAIL = "m.madhusri2015@gmail.com"

# ---------------- PROJECT PATHS ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "trainer.yml")

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)

# Your trained person's name and ID
names = {
    0: "madhu"
}

# Load face detector
cascade_path = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    raise RuntimeError("Face detector could not be loaded!")

# ---------------- EMAIL FUNCTION ----------------
def send_email(photo_path, video_path):

    message = EmailMessage()
    message["Subject"] = "Security Alert - Unknown Person Detected"
    message["From"] = EMAIL
    message["To"] = SEND_TO_EMAIL

    message.set_content(
        "Alert! An unknown person was detected.\n"
        "The captured photo and 10-second video are attached."
    )

    for file_path in [photo_path, video_path]:

        mime_type, _ = mimetypes.guess_type(file_path)

        if mime_type is None:
            mime_type = "application/octet-stream"

        main_type, sub_type = mime_type.split("/", 1)

        with open(file_path, "rb") as file:
            message.add_attachment(
                file.read(),
                maintype=main_type,
                subtype=sub_type,
                filename=os.path.basename(file_path)
            )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(EMAIL, PASSWORD)
        server.send_message(message)

    print("Security alert email sent successfully!")

# ---------------- CAMERA ----------------
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Webcam not available!")

last_alert_time = 0
alert_cooldown = 60

print("Security monitoring started.")
print("Press Q to stop.")

while True:

    ret, frame = camera.read()

    if not ret:
        print("Camera frame not received!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(50, 50)
    )

    unknown_detected = False

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        person_id, confidence = recognizer.predict(face)

        # Adjust threshold after testing
        if confidence < 65 and person_id in names:
            label = names[person_id]
            color = (0, 255, 0)
        else:
            label = "UNKNOWN PERSON"
            color = (0, 0, 255)
            unknown_detected = True

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            color,
            2
        )

        cv2.putText(
            frame,
            label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Security Monitoring System", frame)

    current_time = time.time()

    if unknown_detected and (
        current_time - last_alert_time >= alert_cooldown
    ):

        last_alert_time = current_time

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        photo_path = os.path.join(
            BASE_DIR, f"unknown_{timestamp}.jpg"
        )

        video_path = os.path.join(
            BASE_DIR, f"unknown_{timestamp}.avi"
        )

        # Capture photo
        cv2.imwrite(photo_path, frame)
        print("Unknown person photo captured.")

        # Record 10-second video
        height, width = frame.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"XVID")

        video_writer = cv2.VideoWriter(
            video_path,
            fourcc,
            20.0,
            (width, height)
        )

        print("Recording 10-second video...")

        start_time = time.time()

        while time.time() - start_time < 10:

            ret, video_frame = camera.read()

            if not ret:
                break

            video_writer.write(video_frame)

            cv2.imshow("Security Monitoring System", video_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        video_writer.release()

        print("Video recording completed.")

        # Send email
        try:
            send_email(photo_path, video_path)

        except Exception as error:
            print("Email sending failed:", error)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Security monitoring stopped.")
