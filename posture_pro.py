import cv2
import mediapipe as mp
import numpy as np

# --- CONFIGURATION ---
print("---------------------------------------")
print("  🤖 AI POSTURE CALIBRATION  ")
print("---------------------------------------")
direction = input("Which way are you facing? (Enter 'L' for Left, 'R' for Right): ").strip().upper()

if direction not in ['L', 'R']:
    print("⚠️ Invalid input. Defaulting to LEFT (L).")
    direction = 'L'

print(f"✅ Mode Set: FACING {direction}")
print("📷 Opening Camera...")

# Initialize Modules
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b):
    a = np.array(a) # Shoulder
    b = np.array(b) # Ear
    radians = np.arctan2(b[1] - a[1], b[0] - a[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

cap = cv2.VideoCapture(0)

# Setup Pose
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Flip and Recolor
        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Get Dimensions for UI
        h, w, _ = image.shape
        
        # Default Status
        status = "No Person"
        color = (255, 255, 255)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            
            # Extract Landmarks
            # 7=Left Ear, 8=Right Ear
            # 11=Left Shoulder, 12=Right Shoulder
            
            if direction == 'L':
                # Facing Left: Use Left Ear/Shoulder
                ear = [landmarks[7].x, landmarks[7].y]
                shldr = [landmarks[11].x, landmarks[11].y]
            else:
                # Facing Right: Use Right Ear/Shoulder
                ear = [landmarks[8].x, landmarks[8].y]
                shldr = [landmarks[12].x, landmarks[12].y]

            # Calculate Angle
            angle = calculate_angle(shldr, ear)
            
            # --- THE NEW LOGIC ---
            # Perfect Vertical is 90 degrees.
            
            if direction == 'L':
                # FACING LEFT
                # Angle > 90 means leaning forward (Slouching)
                # Angle < 90 means leaning back (Resting)
                
                # STRICT THRESHOLD: If you go past 105 degrees, ALERT.
                if angle > 105: 
                    status = f"SLOUCHING! ({int(angle)})"
                    color = (0, 0, 255) # Red
                else:
                    status = f"GOOD ({int(angle)})"
                    color = (0, 255, 0) # Green

            else:
                # FACING RIGHT
                # Angle < 90 means leaning forward (Slouching)
                # Angle > 90 means leaning back (Resting)
                
                # STRICT THRESHOLD: If you drop below 75 degrees, ALERT.
                if angle < 75: 
                    status = f"SLOUCHING! ({int(angle)})"
                    color = (0, 0, 255) # Red
                else:
                    status = f"GOOD ({int(angle)})"
                    color = (0, 255, 0) # Green

            # Visualization
            ear_pixel = tuple(np.multiply(ear, [w, h]).astype(int))
            shldr_pixel = tuple(np.multiply(shldr, [w, h]).astype(int))
            
            cv2.line(image, shldr_pixel, ear_pixel, color, 4)
            cv2.circle(image, ear_pixel, 5, color, -1)
            cv2.putText(image, status, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
            
            # Show Direction Mode
            cv2.putText(image, f"Mode: Facing {direction}", (w - 250, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv2.imshow('Pro Posture Corrector', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()