import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)

cap = cv2.VideoCapture(0)

filter_mode = "normal"

print("1 - Normal")
print("2 - Cartoon")
print("3 - Blur")
print("4 - Anime")
print("5 - AR Dog Filter")

def anime_filter(frame):
    # Smooth colors
    smooth = cv2.bilateralFilter(frame, 9, 75, 75)

    # Increase saturation
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.multiply(hsv[:, :, 1], 1.4)
    anime = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Soft glow
    blur = cv2.GaussianBlur(anime, (0, 0), 5)
    anime = cv2.addWeighted(anime, 1.2, blur, -0.2, 0)

    return anime


def overlay_image(background, overlay, x, y, w, h):
    overlay = cv2.resize(overlay, (w, h))
    h_img, w_img, _ = overlay.shape

    for i in range(h_img):
        for j in range(w_img):
            if overlay[i, j][3] != 0:
                background[y+i, x+j] = overlay[i, j][:3]

    return background


dog_filter = cv2.imread("filters/dog_ears.png", cv2.IMREAD_UNCHANGED)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if filter_mode == "anime":
        frame = anime_filter(frame)

    if filter_mode == "dog":
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                h, w, _ = frame.shape

                left_eye = face_landmarks.landmark[33]
                right_eye = face_landmarks.landmark[263]

                x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
                x2, y2 = int(right_eye.x * w), int(right_eye.y * h)

                ear_width = abs(x2 - x1) * 3
                ear_height = ear_width

                x = min(x1, x2) - ear_width // 4
                y = min(y1, y2) - ear_height

                frame = overlay_image(frame, dog_filter, x, y, ear_width, ear_height)

    cv2.imshow("Snap Filter PRO", frame)

    key = cv2.waitKey(1)

    if key == ord('1'):
        filter_mode = "normal"
    elif key == ord('4'):
        filter_mode = "anime"
    elif key == ord('5'):
        filter_mode = "dog"
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()