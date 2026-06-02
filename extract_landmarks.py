import cv2
import mediapipe as mp
import numpy as np
import os
import time

mp_holistic = mp.solutions.holistic
VIDEO_DIR = "asl_dataset"
OUTPUT_DIR = "extracted_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, lh, rh])

def watchdog_pipeline():
    print("🤖 Watchdog Mode Activated: Scanning for new videos...")
    
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            # Get all mp4 files
            video_files = [f for f in os.listdir(VIDEO_DIR) if f.endswith('.mp4')]
            
            # Filter for videos that DO NOT have a matching .npy file yet
            unprocessed_videos = [f for f in video_files if not os.path.exists(os.path.join(OUTPUT_DIR, f.replace('.mp4', '.npy')))]
            
            if not unprocessed_videos:
                # If there are no new videos, sleep for 5 seconds and check again
                time.sleep(5)
                continue
                
            for video_name in unprocessed_videos:
                video_path = os.path.join(VIDEO_DIR, video_name)
                save_path = os.path.join(OUTPUT_DIR, video_name.replace('.mp4', '.npy'))
                
                # Small safety buffer to ensure ffmpeg is finished writing the file
                time.sleep(1) 
                
                cap = cv2.VideoCapture(video_path)
                frames_data = []
                
                # If the video fails to open (still downloading), skip and try again next loop
                if not cap.isOpened():
                    continue 

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break 
                    
                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image.flags.writeable = False 
                    results = holistic.process(image)
                    
                    keypoints = extract_keypoints(results)
                    frames_data.append(keypoints)
                    
                cap.release()
                
                # Only save if we successfully extracted frames (avoids saving corrupt empty files)
                if len(frames_data) > 0:
                    np.save(save_path, np.array(frames_data))
                    print(f"✅ Extracted coordinates for: {video_name}")

if __name__ == "__main__":
    try:
        watchdog_pipeline()
    except KeyboardInterrupt:
        print("\nWatchdog safely shut down.")