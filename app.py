import cv2
import mediapipe as mp
import numpy as np

mp_face = mp.solutions.face_detection
mp_selfie = mp.solutions.selfie_segmentation

face_detection = mp_face.FaceDetection(model_selection=0)
segment = mp_selfie.SelfieSegmentation(model_selection=1)

cap = cv2.VideoCapture(0)

filter_mode = "normal"

print("Press:")
print("1 - Normal")
print("2 - Cartoon")
print("3 - Blur Background")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- Cartoon Filter ---
    if filter_mode == "cartoon":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)

        edges = cv2.adaptiveThreshold(gray, 255,
                                      cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 9)

        color = cv2.bilateralFilter(frame, 9, 300, 300)
        frame = cv2.bitwise_and(color, color, mask=edges)

    # --- Background Blur ---
    if filter_mode == "blur":
        result = segment.process(rgb)
        mask = result.segmentation_mask
        blur = cv2.GaussianBlur(frame, (55, 55), 0)
        condition = mask > 0.5
        frame = np.where(condition[..., None], frame, blur)

    cv2.imshow("Snap Filter App", frame)

    key = cv2.waitKey(1)

    if key == ord('1'):
        filter_mode = "normal"
    elif key == ord('2'):
        filter_mode = "cartoon"
    elif key == ord('3'):
        filter_mode = "blur"
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()