import cv2
import mediapipe as mp # type: ignore
import math
import subprocess

class handDetector:
    def __init__(self, maxHands=1, detectionCon=0.7):
        self.maxHands = maxHands
        self.detectionCon = detectionCon

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(max_num_hands=self.maxHands,
                                        min_detection_confidence=self.detectionCon)
        self.mpDraw = mp.solutions.drawing_utils

    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, draw=True):
        lmList = []
        if self.results.multi_hand_landmarks:
            hand = self.results.multi_hand_landmarks[0]
            h, w, c = img.shape
            for id, lm in enumerate(hand.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append((id, cx, cy))
                if draw and id in [4, 8]:  # Thumb and Index fingertip
                    cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)
        return lmList

def set_volume_mac(volume_percent):
    # Clamp between 0 and 100
    volume_percent = max(0, min(100, int(volume_percent)))
    subprocess.call(["osascript", "-e", f"set volume output volume {volume_percent}"])

def main():
    cap = cv2.VideoCapture(0)
    detector = handDetector()

    while True:
        success, img = cap.read()
        if not success:
            break

        img = detector.findHands(img)
        lmList = detector.findPosition(img, draw=True)

        if len(lmList) >= 9:
            x1, y1 = lmList[4][1], lmList[4][2]   # Thumb tip
            x2, y2 = lmList[8][1], lmList[8][2]   # Index finger tip

            # Draw line and circle
            cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.circle(img, (cx, cy), 8, (0, 0, 255), cv2.FILLED)

            length = math.hypot(x2 - x1, y2 - y1)  # Distance between fingers

            # Convert length to volume percentage (adjust range as needed)
            vol = int((length - 30) * (100 / 150))  # Map 30–180px to 0–100%
            vol = max(0, min(100, vol))
            set_volume_mac(vol)

            cv2.putText(img, f'Volume: {vol}%', (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Hand Volume Control", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()