import cv2
import numpy as np
import mediapipe as mp
import time
import random
import math
from collections import deque

BLUR_KERNEL_SIZE = 51
BLUR_SIGMA = 0
SMOOTHING_WINDOW = 10
SMOOTHING_THRESHOLD = 0.6
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
WINDOW_NAME = "Hand Gesture App"

MP_MAX_HANDS = 2
MP_MIN_DETECTION_CONF = 0.7
MP_MIN_TRACKING_CONF = 0.6

COLOR_HINT = (200, 200, 200)

LOVE_SMOOTH_WINDOW = 5
LOVE_SMOOTH_THRESHOLD = 0.4
LOVE_PARTICLE_COUNT = 18
LOVE_PARTICLE_RESPAWN_PROB = 0.05


LOVE_HANDS_THUMB_DIST_RATIO = 0.35
LOVE_HANDS_INDEX_DIST_RATIO = 0.35
LOVE_HANDS_MIN_GAP_RATIO = 0.25
LOVE_HANDS_MAX_WRIST_DIST_RATIO = 3.0

RAINBOW_SPEED = 4.0
RAINBOW_LANDMARK_RADIUS = 6
RAINBOW_LINE_THICKNESS = 3

RESIZE_STEP = 60
MIN_WINDOW_W = 480
MIN_WINDOW_H = 270
MAX_WINDOW_W = 2560
MAX_WINDOW_H = 1440

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def get_finger_states(hand_landmarks):
    lm = hand_landmarks.landmark

    thumb_tip_x = lm[4].x
    thumb_mcp_x = lm[2].x
    thumb_up = abs(thumb_tip_x - thumb_mcp_x) > 0.04

    index_up = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y
    ring_up = lm[16].y < lm[14].y
    pinky_up = lm[20].y < lm[18].y

    return {
        "thumb": thumb_up,
        "index": index_up,
        "middle": middle_up,
        "ring": ring_up,
        "pinky": pinky_up,
    }


def is_peace_sign(hand_landmarks):
    fingers = get_finger_states(hand_landmarks)
    return (
        fingers["index"]
        and fingers["middle"]
        and not fingers["ring"]
        and not fingers["pinky"]
    )


def _euclidean_dist(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def is_love_hands_shape(results, frame_w, frame_h):

    if results.multi_hand_landmarks is None or len(results.multi_hand_landmarks) < 2:
        return False

    hand_a, hand_b = results.multi_hand_landmarks[0], results.multi_hand_landmarks[1]

    thumb_tip_a = hand_a.landmark[4]
    thumb_tip_b = hand_b.landmark[4]
    index_tip_a = hand_a.landmark[8]
    index_tip_b = hand_b.landmark[8]
    wrist_a = hand_a.landmark[0]
    wrist_b = hand_b.landmark[0]

    hand_size_a = _euclidean_dist(wrist_a, hand_a.landmark[9])
    hand_size_b = _euclidean_dist(wrist_b, hand_b.landmark[9])
    avg_hand_size = (hand_size_a + hand_size_b) / 2
    if avg_hand_size < 1e-6:
        return False

    thumb_dist_norm = _euclidean_dist(thumb_tip_a, thumb_tip_b) / avg_hand_size
    thumbs_touching = thumb_dist_norm < LOVE_HANDS_THUMB_DIST_RATIO

    index_dist_norm = _euclidean_dist(index_tip_a, index_tip_b) / avg_hand_size
    indexes_touching = index_dist_norm < LOVE_HANDS_INDEX_DIST_RATIO

    thumbs_mid_x = (thumb_tip_a.x + thumb_tip_b.x) / 2
    thumbs_mid_y = (thumb_tip_a.y + thumb_tip_b.y) / 2
    index_mid_x = (index_tip_a.x + index_tip_b.x) / 2
    index_mid_y = (index_tip_a.y + index_tip_b.y) / 2
    gap_between_tips = math.hypot(thumbs_mid_x - index_mid_x, thumbs_mid_y - index_mid_y) / avg_hand_size
    has_heart_gap = gap_between_tips > LOVE_HANDS_MIN_GAP_RATIO

    index_above_thumb = index_mid_y < thumbs_mid_y

    wrist_dist_norm = _euclidean_dist(wrist_a, wrist_b) / avg_hand_size
    wrists_not_too_far = wrist_dist_norm < LOVE_HANDS_MAX_WRIST_DIST_RATIO

    return (
        thumbs_touching
        and indexes_touching
        and has_heart_gap
        and index_above_thumb
        and wrists_not_too_far
    )


def get_hand_top_px(hand_landmarks, frame_w, frame_h):
    top_lm = min(hand_landmarks.landmark, key=lambda p: p.y)
    return int(top_lm.x * frame_w), int(top_lm.y * frame_h)


def get_love_hands_center_px(results, frame_w, frame_h):
    hand_a, hand_b = results.multi_hand_landmarks[0], results.multi_hand_landmarks[1]
    thumb_tip_a = hand_a.landmark[4]
    thumb_tip_b = hand_b.landmark[4]
    index_tip_a = hand_a.landmark[8]
    index_tip_b = hand_b.landmark[8]
    cx = (thumb_tip_a.x + thumb_tip_b.x + index_tip_a.x + index_tip_b.x) / 4
    cy = (thumb_tip_a.y + thumb_tip_b.y + index_tip_a.y + index_tip_b.y) / 4
    return int(cx * frame_w), int(cy * frame_h)


def apply_blur(frame):
    ksize = BLUR_KERNEL_SIZE
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(frame, (ksize, ksize), BLUR_SIGMA)


def draw_status_overlay(frame, win_w, win_h):
    h, w = frame.shape[:2]

    size_text = f"{win_w}x{win_h}"
    cv2.putText(frame, size_text, (w - 150, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_HINT, 1, cv2.LINE_AA)

    hints = "[+/-] Resize  [F] Fullscreen  [Q] Quit"
    cv2.putText(frame, hints, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_HINT, 1, cv2.LINE_AA)


def _hsv_to_bgr(h_deg, s=1.0, v=1.0):
    h = (h_deg % 360) / 60.0
    i = int(h)
    f = h - i
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))

    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q

    return int(b * 255), int(g * 255), int(r * 255)


def draw_rainbow_skeleton(frame, results, t):
    if not results.multi_hand_landmarks:
        return

    h, w = frame.shape[:2]
    connections = mp_hands.HAND_CONNECTIONS

    for hand_lm in results.multi_hand_landmarks:
        lm = hand_lm.landmark
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]

        for idx, (a, b) in enumerate(connections):
            hue = (t * RAINBOW_SPEED * 30 + idx * 12) % 360
            color = _hsv_to_bgr(hue, s=0.9, v=1.0)
            cv2.line(frame, pts[a], pts[b], color, RAINBOW_LINE_THICKNESS, cv2.LINE_AA)

        for idx, (px, py) in enumerate(pts):
            hue = (t * RAINBOW_SPEED * 45 + idx * 18) % 360
            color = _hsv_to_bgr(hue, s=1.0, v=1.0)
            cv2.circle(frame, (px, py), RAINBOW_LANDMARK_RADIUS + 2, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), RAINBOW_LANDMARK_RADIUS, color, -1, cv2.LINE_AA)


def draw_heart_shape(frame, center, scale, color):
    cx, cy = center
    points = []
    steps = 40
    for i in range(steps):
        theta = (i / steps) * 2 * math.pi
        x = 16 * (math.sin(theta) ** 3)
        y = -(13 * math.cos(theta) - 5 * math.cos(2 * theta) - 2 * math.cos(3 * theta) - math.cos(4 * theta))
        px = int(cx + x * scale)
        py = int(cy + y * scale)
        points.append((px, py))

    pts_np = np.array(points, dtype=np.int32)
    cv2.fillPoly(frame, [pts_np], color, cv2.LINE_AA)
    cv2.polylines(frame, [pts_np], True, (255, 255, 255), 1, cv2.LINE_AA)


class LoveParticles:
    def __init__(self, count, frame_w, frame_h):
        self.count = count
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.particles = [self._random_particle() for _ in range(count)]

    def _random_particle(self):
        return {
            "x": random.randint(20, self.frame_w - 20),
            "y": random.randint(60, self.frame_h - 20),
            "scale": random.uniform(0.5, 1.2),
            "color": random.choice([(60, 20, 230), (180, 80, 255), (130, 50, 245)]),
        }

    def update_and_draw(self, frame):
        for p in self.particles:
            if random.random() < LOVE_PARTICLE_RESPAWN_PROB:
                p.update(self._random_particle())
            draw_heart_shape(frame, (p["x"], p["y"]), p["scale"], p["color"])


class GestureSmoothing:
    def __init__(self, window_size=SMOOTHING_WINDOW, threshold=SMOOTHING_THRESHOLD):
        self.window = deque(maxlen=window_size)
        self.threshold = threshold

    def update(self, detected):
        self.window.append(1 if detected else 0)
        if len(self.window) == 0:
            return False
        ratio = sum(self.window) / len(self.window)
        return ratio >= self.threshold


def run_app():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka kamera index={CAMERA_INDEX}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    win_w, win_h = FRAME_WIDTH, FRAME_HEIGHT
    is_fullscreen = False

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, win_w, win_h)

    print("Kamera berhasil dibuka.")
    print("Peace sign (V)  -> BLUR ON/OFF")
    print("Love hands (🫶) -> partikel hati di layar")
    print("[+/-] resize window | [F] fullscreen | [Q] keluar\n")

    blur_smoother = GestureSmoothing(SMOOTHING_WINDOW, SMOOTHING_THRESHOLD)
    blur_active = False
    start_time = time.perf_counter()

    love_smoother = GestureSmoothing(LOVE_SMOOTH_WINDOW, LOVE_SMOOTH_THRESHOLD)
    love_particles = LoveParticles(LOVE_PARTICLE_COUNT, FRAME_WIDTH, FRAME_HEIGHT)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MP_MAX_HANDS,
        min_detection_confidence=MP_MIN_DETECTION_CONF,
        min_tracking_confidence=MP_MIN_TRACKING_CONF,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Gagal membaca frame dari kamera. Keluar...")
                break

            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]

            now = time.perf_counter()
            t_elapsed = now - start_time

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = hands.process(rgb_frame)
            rgb_frame.flags.writeable = True

            peace_raw = False
            peace_hand_count = 0

            if results.multi_hand_landmarks:
                for hand_lm in results.multi_hand_landmarks:
                    if is_peace_sign(hand_lm):
                        peace_raw = True
                        peace_hand_count += 1

            love_raw = peace_hand_count == 0 and is_love_hands_shape(results, frame_w, frame_h)

            smoothed_blur = blur_smoother.update(peace_raw)
            smoothed_love = love_smoother.update(love_raw)

            blur_active = smoothed_blur

            if blur_active:
                frame = apply_blur(frame)

            draw_rainbow_skeleton(frame, results, t_elapsed)

            if love_raw and smoothed_love:
                love_particles.update_and_draw(frame)
                heart_center = get_love_hands_center_px(results, frame_w, frame_h)
                draw_heart_shape(frame, heart_center, 2.0, (80, 30, 240))

            draw_status_overlay(frame, win_w, win_h)

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q'):
                print("Keluar dari aplikasi.")
                break

            elif key == ord('f') or key == ord('F'):
                is_fullscreen = not is_fullscreen
                if is_fullscreen:
                    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                else:
                    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(WINDOW_NAME, win_w, win_h)

            elif key == ord('+') or key == ord('='):
                if not is_fullscreen:
                    win_w = min(win_w + RESIZE_STEP, MAX_WINDOW_W)
                    win_h = min(win_h + int(RESIZE_STEP * 9 / 16), MAX_WINDOW_H)
                    cv2.resizeWindow(WINDOW_NAME, win_w, win_h)

            elif key == ord('-') or key == ord('_'):
                if not is_fullscreen:
                    win_w = max(win_w - RESIZE_STEP, MIN_WINDOW_W)
                    win_h = max(win_h - int(RESIZE_STEP * 9 / 16), MIN_WINDOW_H)
                    cv2.resizeWindow(WINDOW_NAME, win_w, win_h)

    cap.release()
    cv2.destroyAllWindows()
    print("Resource dibebaskan. Program selesai.")


if __name__ == "__main__":
    run_app()