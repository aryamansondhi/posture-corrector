import cv2
import mediapipe as mp
import numpy as np

# 1. Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Setup the Pose function (static_image_mode=False means it treats it as a video stream)
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    # Flip for mirror view
    frame = cv2.flip(frame, 1)

    # 2. Color Conversion (CRITICAL STEP)
    # OpenCV uses BGR (Blue-Green-Red). MediaPipe wants RGB.
    # If you skip this, the AI looks at a blue person and gets confused.
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 3. The AI Processing
    # This single line sends the image frame to Google's model
    results = pose.process(frame_rgb)

    # 4. Draw the Skeleton
    if results.pose_landmarks:
        # Draw the dots (landmarks) and the lines (connections)
        mp_drawing.draw_landmarks(
            frame, 
            results.pose_landmarks, 
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2), # Green dots
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)  # Red lines
        )

    cv2.imshow("AI Posture Corrector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()