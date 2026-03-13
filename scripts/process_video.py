import cv2
import dlib
import numpy as np
import tensorflow as tf
from imutils import face_utils
import time
from scipy.spatial import distance as dist
from threading import Thread

# Load the trained model
model = tf.keras.models.load_model(r"C:\eye-blink-morse-code\models\eye_blink_model.h5")

# Initialize Dlib's face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(r"C:\eye-blink-morse-code\models\shape_predictor_68_face_landmarks.dat")

# Eye landmark indexes
(left_start, left_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(right_start, right_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# Morse Code Dictionary
MORSE_CODE_DICT = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E",
    "..-.": "F", "--.": "G", "....": "H", "..": "I", ".---": "J",
    "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O",
    ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T",
    "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y",
    "--..": "Z", "-----": "0", ".----": "1", "..---": "2",
    "...--": "3", "....-": "4", ".....": "5", "-....": "6",
    "--...": "7", "---..": "8", "----.": "9"
}

current_sequence = ""
decoded_message = ""
blink_start_time = None
last_blink_time = None

BLINK_THRESHOLD_CNN = 0.7  # Adjust based on model performance
EAR_THRESHOLD = 0.2  # Adjust this to detect blinks more accurately
SHORT_BLINK_TIME = 0.45  # Short blink (dot)
LONG_BLINK_TIME = 2.7  # Long blink (dash)
WORD_PAUSE_TIME = 4.0  # Time before adding a space

# Function to calculate Eye Aspect Ratio (EAR)
def calculate_ear(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Function to preprocess eye images for CNN
def preprocess_eye(eye, gray):
    (x, y, w, h) = cv2.boundingRect(eye)
    eye_img = gray[y:y + h, x:x + w]
    eye_img = cv2.resize(eye_img, (64, 64))
    eye_img = cv2.cvtColor(eye_img, cv2.COLOR_GRAY2RGB)
    eye_img = eye_img.astype("float32") / 255.0
    eye_img = np.expand_dims(eye_img, axis=0)
    return eye_img

# Start video capture
cap = cv2.VideoCapture()  # Use 0 for webcam or provide a video file path

if not cap.isOpened():
    print("Error: Couldn't open video stream.")
    exit()

# Skip every nth frame (for example, skip every 2nd frame)
frame_skip = 2
frame_count = 0

# Start video frame processing in a separate thread
def process_frame(frame):
    global current_sequence, decoded_message, blink_start_time, last_blink_time

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    for face in faces:
        # Get facial landmarks
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        # Extract eye regions
        left_eye = shape[left_start:left_end]
        right_eye = shape[right_start:right_end]

        # Calculate EAR for both eyes
        left_ear = calculate_ear(left_eye)
        right_ear = calculate_ear(right_eye)

        # Preprocess eye images for CNN
        left_eye_img = preprocess_eye(left_eye, gray)
        right_eye_img = preprocess_eye(right_eye, gray)

        # CNN prediction
        left_prediction = model.predict(left_eye_img)[0][0]
        right_prediction = model.predict(right_eye_img)[0][0]

        # Blink detection based on EAR and CNN
        is_blink = (left_ear < EAR_THRESHOLD and right_ear < EAR_THRESHOLD) or \
                   (left_prediction > BLINK_THRESHOLD_CNN and right_prediction > BLINK_THRESHOLD_CNN)

        current_time = time.time()

        if is_blink:
            if blink_start_time is None:
                blink_start_time = current_time
        else:
            if blink_start_time is not None:
                blink_duration = current_time - blink_start_time
                blink_start_time = None

                # Convert blink to Morse Code
                if blink_duration < SHORT_BLINK_TIME:
                    current_sequence += "."
                elif blink_duration < LONG_BLINK_TIME:
                    current_sequence += "-"
                else:
                    # Decode Morse Code
                    if current_sequence in MORSE_CODE_DICT:
                        decoded_message += MORSE_CODE_DICT[current_sequence]
                        print(f"Detected Letter: {MORSE_CODE_DICT[current_sequence]}")
                    else:
                        print(f"Invalid Morse Code: {current_sequence}")

                    current_sequence = ""  # Reset after decoding

                last_blink_time = current_time  # Store last blink time

        # Check if a long pause occurs for word separation
        if last_blink_time and (current_time - last_blink_time > WORD_PAUSE_TIME):
            if current_sequence:
                if current_sequence in MORSE_CODE_DICT:
                    decoded_message += MORSE_CODE_DICT[current_sequence]
                print(f"Detected Letter: {MORSE_CODE_DICT.get(current_sequence, '?')}")
                current_sequence = ""  # Reset sequence
            decoded_message += " "
            print("Space added between words")
            last_blink_time = None  # Reset

        # Display Morse Code and status
        cv2.putText(frame, f"Sequence: {current_sequence}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Decoded: {decoded_message}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Eye Blink Morse Code Translator", frame)

# Start processing frames in a thread
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame_count += 1

    if frame_count % frame_skip == 0:
        # Start processing this frame in a separate thread
        thread = Thread(target=process_frame, args=(frame,))
        thread.start()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Print final detected Morse Code message
print("\nFinal Detected Morse Code Message:", decoded_message)
