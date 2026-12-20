from pathlib import Path
import cv2
import numpy as np
# from picamera2 import Picamera2
from ultralytics import YOLO


# ============================================================
# YOLO MODEL
# ============================================================

# Lightweight pose model for Raspberry Pi
model = YOLO(str(Path(__file__).with_name("yolo11n-pose.pt")))


# ============================================================
# USB WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()


# ============================================================
# PI CAMERA VERSION
# Uncomment this and comment out the USB webcam section above
# ============================================================

# picam2 = Picamera2()
#
# config = picam2.create_preview_configuration(
#     main={"size": (640, 480), "format": "RGB888"}
# )
#
# picam2.configure(config)
# picam2.start()


# ============================================================
# RED DETECTION SETTINGS
# ============================================================

# Red wraps around the HSV hue range, so use two ranges.

# Lower red range
red_lower1 = np.array([0, 100, 100])
red_upper1 = np.array([10, 255, 255])

# Upper red range
red_lower2 = np.array([170, 100, 100])
red_upper2 = np.array([179, 255, 255])

# Ignore tiny red regions/noise
MIN_RED_AREA = 300

kernel = np.ones((5, 5), np.uint8)


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # USB WEBCAM
    # --------------------------------------------------------

    success, frame = cap.read()

    if not success:
        print("Error: Could not read frame")
        break


    # --------------------------------------------------------
    # PI CAMERA
    # Use this instead when using Picamera2
    # --------------------------------------------------------

    # frame = picam2.capture_array()


    # ========================================================
    # YOLO POSE DETECTION
    # ========================================================

    results = model(
        frame,
        verbose=False,
        imgsz=320
    )

    result = results[0]

    # Creates a copy of the frame with skeletons drawn
    annotated_frame = result.plot()


    # --------------------------------------------------------
    # ACCESS POSE KEYPOINTS
    # --------------------------------------------------------

    if result.keypoints is not None:

        # [num_people, 17, 2]
        keypoints_xy = result.keypoints.xy

        # [num_people, 17]
        confidence_scores = result.keypoints.conf

        # Uncomment if needed
        # print(keypoints_xy)


    # ========================================================
    # RED OBJECT DETECTION
    # ========================================================

    # Convert ORIGINAL webcam frame from BGR -> HSV
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Create the two red masks
    red_mask1 = cv2.inRange(
        hsv_frame,
        red_lower1,
        red_upper1
    )

    red_mask2 = cv2.inRange(
        hsv_frame,
        red_lower2,
        red_upper2
    )

    # Combine them into one red mask
    red_mask = cv2.bitwise_or(
        red_mask1,
        red_mask2
    )

    # Expand detected regions slightly and reduce small holes
    red_mask = cv2.dilate(
        red_mask,
        kernel,
        iterations=1
    )


    # ========================================================
    # FIND RED OBJECTS
    # ========================================================

    contours, _ = cv2.findContours(
        red_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    red_object_count = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        # Ignore tiny red areas
        if area > MIN_RED_AREA:

            red_object_count += 1

            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)

            # Draw rectangle onto the YOLO annotated image
            cv2.rectangle(
                annotated_frame,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )

            # Label it
            cv2.putText(
                annotated_frame,
                "Red Object",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )


    # ========================================================
    # DISPLAY OBJECT COUNT
    # ========================================================

    cv2.putText(
        annotated_frame,
        f"Red objects: {red_object_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(
        "YOLO Pose + Red Object Detection",
        annotated_frame
    )

    # Optional: see exactly what the red detector sees
    # cv2.imshow("Red Mask", red_mask)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

# Pi Camera:
# picam2.stop()

cv2.destroyAllWindows()