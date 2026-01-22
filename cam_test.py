import cv2
import time

# 1. Access the default camera (Index 0 is usually the webcam)
cap = cv2.VideoCapture(0)

# Check if camera opened successfully
if not cap.isOpened():
    print("❌ Error: Could not open camera.")
    exit()

print("✅ Camera accessed! Press 'q' to quit.")

# 2. The Loop (Video is just fast images)
while True:
    # Read a frame from the camera
    success, frame = cap.read()
    
    if not success:
        print("⚠️ Failed to read frame.")
        break

    # 3. Flip it (so it acts like a mirror, not a reverse camera)
    frame = cv2.flip(frame, 1)

    # 4. Show the frame in a window named "Posture Corrector"
    cv2.imshow("Posture Corrector", frame)

    # 5. Quit logic: Wait 1ms and check if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup: Release the camera and close windows
cap.release()
cv2.destroyAllWindows()