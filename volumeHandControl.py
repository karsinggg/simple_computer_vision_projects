import cv2
import time
import numpy as np
import handTrack_module as htm 
import math
import pycaw
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume


devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = interface.QueryInterface(IAudioEndpointVolume)
# volume.GetMute()
# volume.GetMasterVolumeLevel()

volume_range = volume.GetVolumeRange()
minVolume = volume_range[0]
maxVolume = volume_range[1]
# print(minVolume, maxVolume) # -96.0 and 0.0
# volume.SetMasterVolumeLevel(-20.0, None) # this is the function that sets the pc volume

# print(int(volBar))
# print(volBar[0])

wCam, hCam = 640, 480

def main():
    prev_time = 0
    curr_time = 0

    cam = cv2.VideoCapture(0) # the number->web cam number(0 is the laptop built-in cam)
    cam.set(3, wCam)
    cam.set(4, hCam)

    volBar = np.interp(volume.GetMasterVolumeLevel(), [-96.0, 0.0], [400, 150])
    volPer = np.interp(volume.GetMasterVolumeLevel(), [-96.0, 0.0], [0, 100])

    hand_detector = htm.HandDetector(detect_confidence=0.75)
    while True: 
        success, img = cam.read()

        img = hand_detector.findHands(img)
        lmList = hand_detector.findPosition(img, hand_lmIndex=[4, 8])
        if len(lmList) != 0:
            # print(lmList[4], lmList[8])
            x1, y1 = lmList[4][1], lmList[4][2]
            x2, y2 = lmList[8][1], lmList[8][2]
            cx, cy = (x1+x2)//2, (y1+y2)//2
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.circle(img, (cx, cy), 15, (0,0,255), cv2.FILLED)

            length = math.hypot(x2-x1, y2-y1)
            # print(length)

            vol = np.interp(length, [25, 200], [-96, 0])
            volBar = np.interp(length, [25, 200], [400, 150])
            volPer = np.interp(length, [25, 200], [0, 100])
            print(length, vol)

            volume.SetMasterVolumeLevel(vol, None)

            # hand length range -> 20-200
            if length<20:
                cv2.circle(img, (cx, cy), 15, (0,255,255), cv2.FILLED)

        cv2.rectangle(img, (50, 150), (85, 400), (0,255,0), 3)
        cv2.rectangle(img, (50, int(volBar)), (85, 400), (0,255,0), cv2.FILLED)
        cv2.putText(img, f"{int(volPer)}%", (40, 450), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        curr_time = time.time()
        fps = 1/(curr_time-prev_time)
        prev_time = curr_time

        cv2.putText(img, f"fps: {str(int(fps))}", (10, 70), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        cv2.imshow("Image", img)
        cv2.waitKey(1) # 1ms delay


if __name__ == '__main__':
    main()