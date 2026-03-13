import cv2
import dlib
import numpy as np
import tensorflow as tf
import time
from threading import Thread, Lock
from imutils import face_utils
from scipy.spatial import distance as dist

# Load trained CNN model (.h5)
model = tf.keras.models.load_model(r"C:\eye-blink-morse-code\models\eye_blink_model.h5")

# Initialize Dlib's face detector & landmark predictor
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

BLINK_THRESHOLD_CNN = 0.7  
EAR_THRESHOLD = 0.25 

SHORT_BLINK_TIME = 0.5  # Increased for better detection
LONG_BLINK_TIME =1.5 
LETTER_GAP_TIME = 2.0  # Gap between letters
WORD_PAUSE_TIME = 3 # Gap between words

# Lock for multi-threading
lock = Lock()
frame_to_process = None
prediction_result = None

# Function to calculate EAR
def calculate_ear(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# Function to preprocess eye images for CNN
def preprocess_eye(eye, gray):
    (x, y, w, h) = cv2.boundingRect(eye)
    eye_img = gray[y:y + h, x:x + w]
    eye_img = cv2.resize(eye_img, (64, 64))
    eye_img = cv2.cvtColor(eye_img, cv2.COLOR_GRAY2RGB)
    eye_img = eye_img.astype("float32") / 255.0
    eye_img = np.expand_dims(eye_img, axis=0)
    return eye_img

# Function to process frames in a separate thread
def process_frame():
    global frame_to_process, prediction_result, current_sequence, decoded_message, blink_start_time, last_blink_time

    while True:
        if frame_to_process is not None:
            with lock:
                frame = frame_to_process.copy()
                frame_to_process = None

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector(gray)

            for face in faces:
                shape = predictor(gray, face)
                shape = face_utils.shape_to_np(shape)

                left_eye = shape[left_start:left_end]
                right_eye = shape[right_start:right_end]

                left_ear = calculate_ear(left_eye)
                right_ear = calculate_ear(right_eye)

                left_eye_img = preprocess_eye(left_eye, gray)
                right_eye_img = preprocess_eye(right_eye, gray)

                left_pred = model.predict(left_eye_img)[0][0]
                right_pred = model.predict(right_eye_img)[0][0]

                # Blink Detection (EAR + CNN)
                is_blink = (left_ear < EAR_THRESHOLD and right_ear < EAR_THRESHOLD) or \
                           (left_pred > BLINK_THRESHOLD_CNN and right_pred > BLINK_THRESHOLD_CNN)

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
                            if current_sequence in MORSE_CODE_DICT:
                                decoded_message += MORSE_CODE_DICT[current_sequence]
                                print(f"Detected Letter: {MORSE_CODE_DICT[current_sequence]}")
                            else:
                                print(f"Invalid Morse Code: {current_sequence}")

                            current_sequence = ""

                        last_blink_time = current_time

                # **Letter Gap Handling**
                if last_blink_time and (current_time - last_blink_time > LETTER_GAP_TIME):
                    if current_sequence:
                        if current_sequence in MORSE_CODE_DICT:
                            decoded_message += MORSE_CODE_DICT[current_sequence]
                        print(f"Detected Letter: {MORSE_CODE_DICT.get(current_sequence, '?')}")
                        current_sequence = ""
                    last_blink_time = None  

                # **Word Gap Handling**
                if last_blink_time and (current_time - last_blink_time > WORD_PAUSE_TIME):
                    decoded_message += " "
                    print("Space added between words")
                    last_blink_time = None  

                with lock:
                    prediction_result = (current_sequence, decoded_message)

# Start processing frames in a thread
thread = Thread(target=process_frame, daemon=True)
thread.start()

# Start video capture
cap = cv2.VideoCapture(r"C:\Users\Lenovo\OneDrive\Desktop\opencv\video.mp4")
time.sleep(2.0)

frame_skip = 3  # Process every 3rd frame to slow down video speed

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if cap.get(cv2.CAP_PROP_POS_FRAMES) % frame_skip == 0:  
        with lock:
            frame_to_process = frame.copy()

    # Display results
    if prediction_result is not None:
        current_sequence, decoded_message = prediction_result
        cv2.putText(frame, f"Sequence: {current_sequence}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Decoded: {decoded_message}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Eye Blink Morse Code Translator", frame)

    time.sleep(0.05)  # Small delay to slow down processing

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\nFinal Detected Morse Code Message:", decoded_message)
