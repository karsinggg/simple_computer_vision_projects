import cv2
import mediapipe as mp 
import time 

prev_time = 0
curr_time = 0

cam = cv2.VideoCapture(0) # the number->web cam number(0 is the laptop built-in cam)

mpPose = mp.solutions.pose
pose = mpPose.Pose()
mpDraw = mp.solutions.drawing_utils

while True: 
    success, img = cam.read()

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # to change the img capture to RGB as mediapipe works with RGB image(opencv is BGR)
    results = pose.process(imgRGB)
    # print(results)
    # print(results.pose_landmarks)
    if results.pose_landmarks:
        for id, lm in enumerate(results.pose_landmarks.landmark):  # the ids are the points of each part of hands
            # print(id, lm)
            h, w, c = img.shape # to get the height, width for the video dimension
            cx, cy = int(lm.x*w), int(lm.y*h) # get the point coordinate x and y 
            print(id, cx, cy)
            cv2.circle(img, (cx, cy), 10, (255,0, 255), cv2.FILLED)
        mpDraw.draw_landmarks(img, results.pose_landmarks, mpPose.POSE_CONNECTIONS)
        
    curr_time = time.time()
    fps = 1/(curr_time-prev_time)
    prev_time = curr_time

    cv2.putText(img, f"fps: {str(int(fps))}", (10, 70), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

    cv2.imshow("Image", img)
    cv2.waitKey(1)
