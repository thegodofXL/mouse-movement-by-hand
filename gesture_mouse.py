import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# Khởi tạo Kalman Filter
class KalmanFilter:
    def __init__(self, dt=0.1, std_acc=1, x_std_meas=0.1, y_std_meas=0.1):
        self.dt = dt
        self.x = np.array([[0], [0], [0], [0]])  # [x, y, vx, vy]
        self.A = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
        self.Q = np.array([
            [(dt**4)/4, 0, (dt**3)/2, 0],
            [0, (dt**4)/4, 0, (dt**3)/2],
            [(dt**3)/2, 0, dt**2, 0],
            [0, (dt**3)/2, 0, dt**2]
        ]) * std_acc**2
        self.R = np.array([[x_std_meas**2, 0], [0, y_std_meas**2]])
        self.P = np.eye(4)

    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x[0:2]

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[0:2]

# Khởi tạo MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=1)

# Lấy kích thước màn hình
screen_width, screen_height = pyautogui.size()

# Khởi tạo biến
DEBOUNCE_TIME = 0.3
last_click_time = 0
calibrated = False
calibration_samples = []

# Mở camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Khởi tạo Kalman Filter
kf = KalmanFilter()

# Biến để lưu trữ trạng thái scroll
scroll_active = False
last_scroll_y = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame.shape[:2]

    # Xử lý bàn tay
    hand_results = hands.process(rgb_frame)
    if hand_results.multi_hand_landmarks:
        landmarks = hand_results.multi_hand_landmarks[0].landmark
        
        # Lấy tọa độ đầu ngón trỏ
        index_tip_x = int(landmarks[8].x * w)
        index_tip_y = int(landmarks[8].y * h)

        if not calibrated:
            calibration_samples.append((index_tip_x, index_tip_y))
            if len(calibration_samples) >= 30:
                avg_x = np.mean([x for x, y in calibration_samples])
                avg_y = np.mean([y for x, y in calibration_samples])
                kf.x = np.array([[avg_x], [avg_y], [0], [0]])
                calibrated = True
        else:
            # Dự đoán và cập nhật Kalman Filter
            predicted = kf.predict()
            measured = np.array([[index_tip_x], [index_tip_y]])
            estimated = kf.update(measured)

            # Chuyển đổi tọa độ sang màn hình
            screen_x = np.interp(estimated[0][0], [0, w], [0, screen_width])
            screen_y = np.interp(estimated[1][0], [0, h], [0, screen_height])
            pyautogui.moveTo(screen_x, screen_y, _pause=False)

        # Lấy tọa độ các đầu ngón tay
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]

        # Tính khoảng cách giữa các ngón tay
        thumb_index_dist = np.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)
        thumb_middle_dist = np.hypot(thumb_tip.x - middle_tip.x, thumb_tip.y - middle_tip.y)
        index_middle_dist = np.hypot(index_tip.x - middle_tip.x, index_tip.y - middle_tip.y)

        # Kiểm tra cử chỉ và thực hiện hành động tương ứng
        current_time = time.time()
        if thumb_index_dist < 0.05 and (current_time - last_click_time) > DEBOUNCE_TIME:
            pyautogui.click(button='left')
            last_click_time = current_time
        elif thumb_middle_dist < 0.05 and (current_time - last_click_time) > DEBOUNCE_TIME:
            pyautogui.click(button='right')
            last_click_time = current_time
        elif thumb_index_dist < 0.05 and thumb_middle_dist < 0.05 and index_middle_dist < 0.05:
            if not scroll_active:
                scroll_active = True
                last_scroll_y = middle_tip.y
            else:
                delta_y = middle_tip.y - last_scroll_y
                scroll_amount = int(delta_y * 1500)  # Tăng hệ số để scroll mượt hơn
                pyautogui.scroll(scroll_amount)
                last_scroll_y = middle_tip.y
        else:
            scroll_active = False

    # Hiển thị thông tin
    cv2.putText(frame, f"Xác nhận tay thành công: {calibrated}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.namedWindow("Index Finger Tracking Mouse", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Index Finger Tracking Mouse", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow("Index Finger Tracking Mouse", frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('c'):
        calibrated = False
        calibration_samples = []

cap.release()
cv2.destroyAllWindows()