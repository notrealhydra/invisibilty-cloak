import cv2
import numpy as np
import time

# Start webcam
cap = cv2.VideoCapture(0)
time.sleep(2)

# Capture empty background
print("Step out of the camera view! Capturing background in 3 seconds...")
time.sleep(3)

background = None
for _ in range(60):
    ret, frame = cap.read()
    if ret:
        background = np.flip(frame, axis=1)

print("Done! Step back in with your red cloth.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = np.flip(frame, axis=1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Detect red cloth
    mask1 = cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([170, 120, 70]), np.array([180, 255, 255]))
    cloak_mask = mask1 + mask2

    # Smooth the cloth edges
    kernel = np.ones((3, 3), np.uint8)
    cloak_mask = cv2.morphologyEx(cloak_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    cloak_mask = cv2.dilate(cloak_mask, kernel, iterations=1)

    # Replace cloth with saved background
    inverse_mask = cv2.bitwise_not(cloak_mask)
    cloak_area = cv2.bitwise_and(background, background, mask=cloak_mask)
    visible_area = cv2.bitwise_and(frame, frame, mask=inverse_mask)
    final_output = cv2.addWeighted(cloak_area, 1, visible_area, 1, 0)

    cv2.imshow("Invisibility Cloak", final_output)

    # Press 'q' to close the webcam window
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
