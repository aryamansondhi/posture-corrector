import cv2
import mediapipe as mp
import numpy as np

# Initialize modules
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b):
    """
    Calculates the angle of the line connecting points a and b 
    relative to the vertical Y-axis.
    """
    a = np.array(a) # Point A (Shoulder)
    b = np.array(b) # Point B (Ear)
    
    # Calculate the angle in degrees
    radians = np.arctan2(b[1] - a[1], b[0] - a[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    # Normalize to vertical axis (90 degrees is horizontal)
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

cap = cv2.VideoCapture(0)

# Setup Pose with higher confidence to reduce jitter
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Flip image for mirror view
        frame = cv2.flip(frame, 1)
        
        # Recolor to RGB for MediaPipe
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        results = pose.process(image)
        
        # Recolor back to BGR for OpenCV
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Extract Landmarks
        try:
            landmarks = results.pose_landmarks.landmark
            
            # Get coordinates for Left Ear and Left Shoulder
            # (MediaPipe Indexes: 7=Left Ear, 11=Left Shoulder)
            l_ear = [landmarks[mp_pose.PoseLandmark.LEFT_EAR.value].x,
                     landmarks[mp_pose.PoseLandmark.LEFT_EAR.value].y]
            
            l_shldr = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                       landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]

            # Calculate Angle
            # We map coordinates to pixel values for display
            h, w, _ = image.shape
            ear_pixel = tuple(np.multiply(l_ear, [w, h]).astype(int))
            shldr_pixel = tuple(np.multiply(l_shldr, [w, h]).astype(int))
            
            # Compute the angle
            angle = calculate_angle(l_shldr, l_ear)
            
            # VISUALIZATION LOGIC
            color = (0, 255, 0) # Green (Good)
            status = "GOOD"
            
            # Threshold: If angle drops below 80 deg (relative to horizontal), it's forward head posture
            # (You might need to tune this number based on your camera angle)# --- FIXED LOGIC ---
            # Calculate how far the neck is leaning from perfect vertical (90 degrees)
            # This works regardless of whether you face Left or Right.
            neck_inclination = abs(angle - 90)
            
            # Threshold: If you tilt more than 15 degrees either way, it's bad.
            # (90 +/- 15 means safe zone is 75 to 105)
            if neck_inclination > 15:
                color = (0, 0, 255) # Red (Bad)
                status = f"SLOUCHING! ({int(neck_inclination)} deg)"
            else:
                color = (0, 255, 0) # Green (Good)
                status = "GOOD"

            # Draw the specific line we are tracking
            cv2.line(image, shldr_pixel, ear_pixel, color, 3)
            
            # Put text on screen
            cv2.putText(image, str(int(angle)), 
                       (shldr_pixel[0] + 10, shldr_pixel[1] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            cv2.putText(image, status, 
                       (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        except Exception as e:
            pass

        cv2.imshow('AI Posture Coach', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()