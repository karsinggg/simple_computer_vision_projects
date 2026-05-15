import cv2
import mediapipe as mp 
import time 

prev_time = 0
curr_time = 0

cam = cv2.VideoCapture(0) # the number->web cam number(0 is the laptop built-in cam)

mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils


while True:
    success, img = cam.read()

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # to change the img capture to RGB as mediapipe works with RGB image(opencv is BGR)
    results = hands.process(imgRGB)
    # print(results.multi_hand_landmarks)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            for id, lm in enumerate(handLms.landmark):  # the ids are the points of each part of hands
                # print(id, lm)
                h, w, c = img.shape
                cx, cy = int(lm.x*w), int(lm.y*h)
                print(id, cx, cy)
                if id == 0: 
                    cv2.circle(img, (cx, cy), 25, (255,0, 255), cv2.FILLED)
                elif id == 4: # id 4 -> thumb point
                    cv2.circle(img, (cx, cy), 15, (255,0, 255), cv2.FILLED)


            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

    curr_time = time.time()
    fps = 1/(curr_time-prev_time)
    prev_time = curr_time

    cv2.putText(img, f"fps: {str(int(fps))}", (10, 70), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

    cv2.imshow("Image", img)
    cv2.waitKey(1)