import cv2
import mediapipe as mp
import random
import time


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


stable_frames_required = 10
stable_count = 0
last_gesture = None

computer_move = None
round_active = False
round_result = ""

moves = ["rock", "paper", "scissors"]


def detect_gesture(hand_landmarks):
    fingertips = [8, 12, 16, 20]  
    thumb_tip = 4
    
    fingers = []

   
    for tip in fingertips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    
    if hand_landmarks.landmark[thumb_tip].x > hand_landmarks.landmark[thumb_tip - 2].x:
        fingers.append(1)
    else:
        fingers.append(0)

    
    if sum(fingers) == 0:
        return "rock"
    elif sum(fingers) == 5:
        return "paper"
    elif fingers[0] == 1 and fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 0:
        return "scissors"
    else:
        return "unknown"



def get_winner(player, computer):
    if player == computer:
        return "Draw!"
    elif (player == "rock" and computer == "scissors") or \
         (player == "paper" and computer == "rock") or \
         (player == "scissors" and computer == "paper"):
        return "You Win!"
    else:
        return "Computer Wins!"



cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:

    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        player_move = "None"

        if result.multi_hand_landmarks:
            for handLms in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

                gesture = detect_gesture(handLms)

                
                if gesture == last_gesture:
                    stable_count += 1
                else:
                    stable_count = 0
                last_gesture = gesture

                if stable_count >= stable_frames_required:
                    player_move = gesture
                else:
                    player_move = "..."

        
        if not round_active and player_move in moves:
            computer_move = random.choice(moves)
            round_result = get_winner(player_move, computer_move)
            round_active = True
            round_start_time = time.time()

        
        if round_active and time.time() - round_start_time > 2:
            round_active = False
            computer_move = None
            round_result = ""

      
        cv2.putText(frame, f"Your Move: {player_move}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if computer_move:
            cv2.putText(frame, f"Computer: {computer_move}", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.putText(frame, f"Result: {round_result}", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)

        cv2.imshow("Rock Paper Scissors - Hand Gesture Game", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
