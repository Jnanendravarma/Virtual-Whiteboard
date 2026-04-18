import cv2
import mediapipe as mp
import numpy as np
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.85,
    min_tracking_confidence=0.85
)

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

canvas = None

prev_x, prev_y = 0, 0
color = (255,255,255)
brush_thickness = 5

prev_time = time.time()
clear_start_time = None

# smoothing
smooth_x, smooth_y = 0, 0
alpha = 0.7

colors = [
    (255,255,255),
    (0,0,255),
    (255,0,0),
    (0,255,0),
    (0,255,255),
    (255,0,255),
    (0,165,255),
    (0,0,0)
]

panel_x = 540  # right panel start

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (640,480))

    if canvas is None:
        canvas = np.zeros_like(frame)

    # 🎨 COLOR PALETTE (TOP)
    for i, col in enumerate(colors):
        cv2.rectangle(frame, (i*80, 0), ((i+1)*80, 80), col, -1)

    selected_index = colors.index(color)
    cv2.rectangle(frame, (selected_index*80, 0),
                  ((selected_index+1)*80, 80), (255,255,255), 3)

    # 👉 RIGHT SIDE PANEL
    # CLEAR
    cv2.rectangle(frame, (panel_x, 80), (640, 140), (50,50,50), -1)
    cv2.putText(frame, "CLEAR", (panel_x+5,120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

    # SAVE
    cv2.rectangle(frame, (panel_x, 150), (640, 210), (50,50,50), -1)
    cv2.putText(frame, "SAVE", (panel_x+15,190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

    # BRUSH -
    cv2.rectangle(frame, (panel_x, 220), (640, 280), (100,100,100), -1)
    cv2.putText(frame, "-", (panel_x+35,260),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    # BRUSH +
    cv2.rectangle(frame, (panel_x, 290), (640, 350), (100,100,100), -1)
    cv2.putText(frame, "+", (panel_x+35,330),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    # Brush display
    cv2.putText(frame, f"Brush: {brush_thickness}", (380,120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    # FPS
    curr_time = time.time()
    fps = int(1/(curr_time - prev_time))
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {fps}", (500,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            h, w, _ = frame.shape

            # 👉 SMOOTHING
            raw_x = int(hand_landmarks.landmark[8].x * w)
            raw_y = int(hand_landmarks.landmark[8].y * h)

            smooth_x = int(alpha * smooth_x + (1 - alpha) * raw_x)
            smooth_y = int(alpha * smooth_y + (1 - alpha) * raw_y)

            x, y = smooth_x, smooth_y

            # Cursor
            cv2.circle(frame, (x, y), 15, color, 2)

            # Finger states
            index_up = hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y
            middle_up = hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y

            # 🎨 Color select
            if y < 80:
                idx = x // 80
                if idx < len(colors):
                    color = colors[idx]

            # 👉 PANEL BUTTONS
            if panel_x < x < 640:

                if 80 < y < 140:  # CLEAR
                    canvas = np.zeros_like(frame)

                elif 150 < y < 210:  # SAVE
                    filename = f"drawing_{int(time.time())}.png"
                    cv2.imwrite(filename, canvas)
                    print("Saved:", filename)

                elif 220 < y < 280:  # -
                    brush_thickness = max(1, brush_thickness - 1)

                elif 290 < y < 350:  # +
                    brush_thickness += 1

            # ✋ Gesture clear (hold)
            all_down = (
                hand_landmarks.landmark[8].y > hand_landmarks.landmark[6].y and
                hand_landmarks.landmark[12].y > hand_landmarks.landmark[10].y
            )

            if all_down:
                if clear_start_time is None:
                    clear_start_time = time.time()
                elif time.time() - clear_start_time > 2:
                    canvas = np.zeros_like(frame)
                    print("Gesture Clear!")
                    clear_start_time = None
            else:
                clear_start_time = None

            # Distance
            dist = ((x - prev_x)**2 + (y - prev_y)**2)**0.5
            if dist < 5:
                continue

            # 🚫 Pen UP (move)
            if index_up and middle_up:
                prev_x, prev_y = x, y
                continue

            # ✍️ Pen DOWN (draw)
            if index_up and not middle_up and dist < 50 and y > 80 and x < panel_x:
                cv2.line(canvas, (prev_x, prev_y), (x, y),
                         color, brush_thickness, cv2.LINE_AA)

            # reset
            if not index_up:
                prev_x, prev_y = x, y
                continue

            prev_x, prev_y = x, y

    output = cv2.add(frame, canvas)
    cv2.imshow("Virtual Whiteboard", output)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()