import cv2
import mediapipe as mp 
import time 

class HandDetector():
    def __init__(self, staticMode=False, maxHands=2, model_complexity=1, detect_confidence=0.5, track_confidence=0.5):
        self.static_mode = staticMode
        self.max_hands = maxHands
        self.model_complexity = model_complexity
        self.detectCon = detect_confidence
        self.trackCon = track_confidence

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(self.static_mode, self.max_hands, self.model_complexity, self.detectCon, self.trackCon)
        self.mpDraw = mp.solutions.drawing_utils

    def findHands(self, img, is_draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # to change the img capture to RGB as mediapipe works with RGB image(opencv is BGR)
        self.results = self.hands.process(imgRGB)
        # print(results.multi_hand_landmarks)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if is_draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        
        return img
    
    def findPosition(self, img, hand_lmIndex=[], handNum=0, is_draw=True):
        lmList = []
        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNum]
            for id, lm in enumerate(myHand.landmark):  # the ids are the points of each part of hands
            #     # print(id, lm)
                h, w, c = img.shape
                cx, cy = int(lm.x*w), int(lm.y*h)
                # print(id, cx, cy)
                lmList.append([id, cx, cy])
                if is_draw:
                    for index in hand_lmIndex:
                        if id == index: 
                            cv2.circle(img, (cx, cy), 15, (255,0, 255), cv2.FILLED)
        return lmList

                #-------- To print the landmarks coordinate --------
                # for id, lm in enumerate(handLms.landmark):  # the ids are the points of each part of hands
                #     # print(id, lm)
                #     h, w, c = img.shape
                #     cx, cy = int(lm.x*w), int(lm.y*h)
                #     print(id, cx, cy)
                #     if id == 0: 
                #         cv2.circle(img, (cx, cy), 25, (255,0, 255), cv2.FILLED)
                #     elif id == 4: # id 4 -> thumb point
                #         cv2.circle(img, (cx, cy), 15, (255,0, 255), cv2.FILLED)


def main():
    prev_time = 0
    curr_time = 0
    cam = cv2.VideoCapture(0) # the number->web cam number(0 is the laptop built-in cam)

    hand_detector = HandDetector()
    while True:
        success, img = cam.read()

        img = hand_detector.findHands(img)
        landmark_list = hand_detector.findPosition(img)
        if len(landmark_list) != 0:
            print(landmark_list[4]) # this print out the list of info for landmark number 4 only 

        curr_time = time.time()
        fps = 1/(curr_time-prev_time)
        prev_time = curr_time

        cv2.putText(img, f"fps: {str(int(fps))}", (10, 70), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
        cv2.imshow("Image", img)
        cv2.waitKey(1)


if __name__ == '__main__':
    main()