import cv2
import numpy as np
import tensorflow as tf
import dlib
from imutils import face_utils

# Load the trained model
model = tf.keras.models.load_model(r"C:\eye-blink-morse-code\models\eye_blink_model.h5")

# Initialize face detector (Dlib's frontal face detector)
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(r"C:\eye-blink-morse-code\models\shape_predictor_68_face_landmarks.dat")

# Define the regions of the eyes from the face landmarks
(left_start, left_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(right_start, right_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# Preprocess eye image for model prediction
def preprocess_eye(eye, gray):
    (x, y, w, h) = cv2.boundingRect(eye)
    eye_img = gray[y:y + h, x:x + w]
    eye_img = cv2.resize(eye_img, (64, 64))  # Resize the image to match model input
    eye_img = cv2.cvtColor(eye_img, cv2.COLOR_GRAY2RGB)  # Convert grayscale to RGB
    eye_img = eye_img.astype("float32") / 255.0  # Normalize the image
    eye_img = np.expand_dims(eye_img, axis=0)  # Add batch dimension
    return eye_img

# Start video capture from webcam
cap = cv2.VideoCapture(0)

# Initialize counters for accuracy calculation
correct_predictions = 0
total_predictions = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert frame to grayscale
    faces = detector(gray)  # Detect faces in the frame

    for face in faces:
        # Get facial landmarks
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        # Extract the left and right eye regions
        left_eye = shape[left_start:left_end]
        right_eye = shape[right_start:right_end]

        # Preprocess both eyes and predict whether they are open or closed
        left_eye_img = preprocess_eye(left_eye, gray)
        right_eye_img = preprocess_eye(right_eye, gray)

        # Predict the blink state for both eyes
        left_prediction = model.predict(left_eye_img)[0][0]
        right_prediction = model.predict(right_eye_img)[0][0]

        # Determine the actual state of the eye manually (for testing accuracy)
        # Manually label your eyes: 1 = Closed, 0 = Open (you can label them as you see them)
        actual_left_state = 1  # Example: 1 for closed, 0 for open (you label it)
        actual_right_state = 0  # Example: 1 for closed, 0 for open (you label it)

        # Update counters for correct predictions
        if (left_prediction > 0.5 and actual_left_state == 1) or (left_prediction <= 0.5 and actual_left_state == 0):
            correct_predictions += 1
        total_predictions += 1

        if (right_prediction > 0.5 and actual_right_state == 1) or (right_prediction <= 0.5 and actual_right_state == 0):
            correct_predictions += 1
        total_predictions += 1

        # Display the prediction on the frame (whether the eyes are open or blinking)
        left_eye_state = "Blinking" if left_prediction > 0.5 else "Open"
        right_eye_state = "Blinking" if right_prediction > 0.5 else "Open"
        
        cv2.putText(frame, f"Left Eye: {left_eye_state}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.putText(frame, f"Right Eye: {right_eye_state}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # Calculate and display accuracy after every frame
    if total_predictions > 0:
        accuracy = (correct_predictions / total_predictions) * 100
        cv2.putText(frame, f"Accuracy: {accuracy:.2f}%", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Display the resulting frame with predictions
    cv2.imshow("Eye Blink Detection", frame)

    # Exit the loop if the 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close the OpenCV window
cap.release()
cv2.destroyAllWindows()
