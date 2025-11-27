import cv2
import mediapipe as mp
import math
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)
def fingers_up(hand):
    tips = [4, 8, 12, 16, 20]
    fingers = []
    fingers.append(1 if hand.landmark[4].x < hand.landmark[3].x else 0)
    for tip in tips[1:]:
        fingers.append(1 if hand.landmark[tip].y < hand.landmark[tip - 2].y else 0)
    return fingers
def classify_gesture(hand, multi_hands):
    f = fingers_up(hand)
    thumb = hand.landmark[4]
    index = hand.landmark[8]
    middle = hand.landmark[12]
    ring = hand.landmark[16]
    pinky = hand.landmark[20]
    if f == [1, 0, 0, 0, 0]:
        return "👍 Thumbs Up"
    if f == [0, 1, 1, 0, 0]:
        return "✌️ Victory"
    if f == [0, 1, 0, 0, 0]:
        return "👉 Pointer"
    if f == [1, 1, 1, 1, 1]:
        return "✋ Open Palm"
    if f == [0, 0, 0, 0, 0]:
        return "👊 Fist / Raised Fist ✊"
    if dist(thumb, index) < 0.04:
        return "👌 OK"
    if f == [1, 0, 0, 0, 1]:
        return "🤙 Call Me / Shaka"
    if f == [0, 1, 0, 0, 1]:
        return "🤘 Rock"
    if f == [1, 1, 0, 0, 1]:
        return "🤟 I Love You"
    if f == [1, 1, 0, 0, 0]:
        return "🔫 Finger Gun"
    if f == [1, 1, 0, 0, 0] and index.y < middle.y:
        return "🫵 L Shape"
    if dist(thumb, index) < 0.02 and f[2:] == [0, 0, 0]:
        return "💖 Mini Heart"
    if dist(index, middle) < 0.03 and f[0] == 1 and f[4] == 1:
        return "🫰 Korean Finger Heart"
    if f == [0, 1, 1, 1, 1] and dist(middle, ring) > 0.05:
        return "🖖 Spock"
    if len(multi_hands) == 2:
        h1 = multi_hands[0].landmark
        h2 = multi_hands[1].landmark
        if dist(h1[8], h2[8]) < 0.08 and dist(h1[4], h2[4]) < 0.1:
            return "❤️ Heart"
    return "Unknown"
cap = cv2.VideoCapture(0)
with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7) as hands:
    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        gesture = "NO HAND"

        if result.multi_hand_landmarks:
            for handLm in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, handLm, mp_hands.HAND_CONNECTIONS)
            gesture = classify_gesture(result.multi_hand_landmarks[0],
                                       result.multi_hand_landmarks)
        cv2.putText(frame, gesture, (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 255), 3)
        cv2.putText(frame, "Press Q to Quit", (10, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
        cv2.imshow(" Hand Gesture Detector ", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
