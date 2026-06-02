import cv2
import numpy as np
import os
import mediapipe as mp
from tensorflow.keras.models import load_model

# 1. Initialize MediaPipe Holistic
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# 2. Load the trained AI Brain
model = load_model('action.h5')

# 3. Target Words List (Replace these with your actual label meanings if known, 
# otherwise we will display the predicted label index number)
SEQUENCE_LENGTH = 30
sequence = []
sentence = []
predictions = []
threshold = 0.4 # Minimum confidence percentage to display a word

def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, lh, rh])

cap = cv2.VideoCapture(0)

print("📷 Opening webcam... Stand back so the AI can see your upper body!")
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror the frame and flip color space
        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        # Process frame with MediaPipe
        results = holistic.process(image)
        
        # Draw skeleton landmarks on the screen for feedback
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        
        # 4. Core Prediction Logic
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-SEQUENCE_LENGTH:] # Keep only the last 30 frames
        
        if len(sequence) == SEQUENCE_LENGTH:
            # Reshape data to match expected input: (1, 30, 258)
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            predicted_class = np.argmax(res)
            confidence = res[predicted_class]
            
            # Render prediction text on the window if confidence passes threshold
            if confidence > threshold:
                cv2.putText(image, f'Class: {predicted_class} ({confidence*100:.1f}%)', (10, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Show frame
        cv2.imshow('VoxA Live Testing Window', image)
        
        # Break gracefully by pressing 'q'
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()