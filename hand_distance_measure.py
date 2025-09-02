import cv2 as cv
from cvzone.HandTrackingModule import HandDetector
import math

# Webcam setup
cap = cv.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

detector = HandDetector(detectionCon=0.8, maxHands=1)

# Calibration values
REAL_WIDTH_CM = 8 
FOCAL_LENGTH = 800 

while True:
    success, img = cap.read()
    hands, img = detector.findHands(img)

    if hands:
        landmark_list = hands[0]['lmList']

        # Get coordinates of lm5 and lm17(Extreme ends of hands)
        x1, y1, _ = landmark_list[5]
        x2, y2, _ = landmark_list[17]

        # Calculate pixel distance between landmarks
        pixel_distance = int(math.hypot(x2 - x1, y2 - y1))

        # Estimate distance from camera
        if pixel_distance != 0:
            distance_cm = (REAL_WIDTH_CM * FOCAL_LENGTH) / pixel_distance
            distance_cm = int(round(distance_cm, 2))

            # Display distance on screen
            cv.putText(img, f"Distance: {distance_cm} cm", (50, 100),
                       cv.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 3)

            cv.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv.circle(img, (x1, y1), 10, (0, 0, 255), cv.FILLED)
            cv.circle(img, (x2, y2), 10, (0, 0, 255), cv.FILLED)

            print(f"Pixel Distance: {pixel_distance}, Estimated Distance: {distance_cm} cm")

    # Show the image
    cv.imshow("Image", img)

    # Exit on 'q' key
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
