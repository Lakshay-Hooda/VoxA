import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import json

# 1. Initialize Tools
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
model = tf.keras.models.load_model('action.h5')

with open("Datasets(MS-ASL)/MSASL_classes.json", 'r') as f:
    actions = json.load(f)

# 2. Setup Variables
SEQUENCE_LENGTH = 30
sequence = []
threshold = 0.5 
current_prediction = "Waiting for hands..." # Default text

cap = cv2.VideoCapture(0)
print("📷 Opening webcam... Stand back so the AI can see your upper body!")

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 3. Process Image
        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)

        # 4. Draw Landmarks
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # 5. Extract Coordinates
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
        
        # 6. Core AI Prediction
        keypoints = np.concatenate([pose, lh, rh])
        sequence.append(keypoints)
        sequence = sequence[-SEQUENCE_LENGTH:]

        if len(sequence) == SEQUENCE_LENGTH:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            predicted_class_index = np.argmax(res)
            confidence = res[predicted_class_index]

            predicted_word = actions[predicted_class_index]
            print(f"Terminal Output -> {predicted_word} ({confidence*100:.1f}%)") 

            # Only update the text on the screen if it is highly confident
            if confidence > threshold:
                current_prediction = f"{predicted_word.capitalize()} ({confidence*100:.1f}%)"
            else:
                current_prediction = f"Thinking... ({confidence*100:.1f}%)"

        # 7. THE HUD (This will ALWAYS draw, regardless of confidence)
        cv2.rectangle(image, (0,0), (640, 60), (0,0,0), -1)
        cv2.putText(image, current_prediction, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Show frame
        cv2.imshow('VoxA Live Testing Window', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()