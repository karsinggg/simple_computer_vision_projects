import cv2
import time
import os
import handTrack_module as htm

wCam, hCam = 640, 480

folderPath = 'C:/Users/Acer/OneDrive/Pictures/karina'
myList = os.listdir(folderPath)
overlayList = []
for imgPath in myList:
    image = cv2.imread(f"{folderPath}/{imgPath}")
    overlayList.append(image)

tipIds = [4, 8, 12, 16, 20]

def main():
    prev_time = 0
    curr_time = 0

    cam = cv2.VideoCapture(0) # the number->web cam number(0 is the laptop built-in cam)
    cam.set(3, wCam)
    cam.set(4, hCam)

    hand_detector = htm.HandDetector(detect_confidence=0.75)
    while True: 
        success, img = cam.read()

        img = hand_detector.findHands(img)
        lmList = hand_detector.findPosition(img)

        fingers_status = []
        if len(lmList) != 0:

            if lmList[tipIds[0]][1] > lmList[tipIds[0]-1][1]: # special case for thumb
                fingers_status.append(1)
            else: 
                fingers_status.append(0)

            for i in range(1,5):
                if lmList[tipIds[i]][2] < lmList[tipIds[i]-2][2]:
                    # print("index finger is opened")
                    fingers_status.append(1)
                else: 
                    # print("index finger is closed")
                    fingers_status.append(0)
            # print(fingers_status)
            total_openFingers = fingers_status.count(1)
            print(total_openFingers)
            cv2.putText(img, f"{total_openFingers}", (10, 400), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)

            h, w, c = overlayList[total_openFingers].shape
            img[0:h, 0:w] = overlayList[total_openFingers]

        curr_time = time.time()
        fps = 1/(curr_time-prev_time)
        prev_time = curr_time

        cv2.putText(img, f"fps: {str(int(fps))}", (10, 70), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        cv2.imshow("Image", img)
        cv2.waitKey(1) # 1ms delay

if __name__ == '__main__':
    main()