import cv2
import mediapipe as mp 
import time 

class PoseDetector():
    def __init__(self, static_image_mode=False, model_complexity=1, smooth_landmarks=True, 
                enable_segmentation=False, smooth_segmentation=True, min_detection_confidence=0.5,
                min_tracking_confidence=0.5):
        self.staticImageMode = static_image_mode
        self.model_complexity = model_complexity
        self.smooth_landmarks = smooth_landmarks
        self.enable_segmentation = enable_segmentation
        self.smooth_segmentation = smooth_segmentation
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self.mpPose = mp.solutions.pose  # this is to get the pose module
        self.pose = self.mpPose.Pose() # to get the class Pose() from the module
        self.mpDraw = mp.solutions.drawing_utils # get module

    def findPose(self, img, is_draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # to change the img capture to RGB as mediapipe works with RGB image(opencv is BGR)
        self.results = self.pose.process(imgRGB)
        # print(results)
        # print(results.pose_landmarks)
        if self.results.pose_landmarks:
            if is_draw:
                self.mpDraw.draw_landmarks(img, self.results.pose_landmarks, self.mpPose.POSE_CONNECTIONS)
        return img

    def findPosition(self, img, is_draw=True):
        lmList = []
        if self.results.pose_landmarks:
            for id, lm in enumerate(self.results.pose_landmarks.landmark):  # the ids are the points of each part of hands
                # print(id, lm)
                h, w, c = img.shape # to get the height, width for the video dimension
                cx, cy = int(lm.x*w), int(lm.y*h) # get the point coordinate x and y 
                # print(id, cx, cy)
                lmList.append([id, cx, cy])
                if is_draw:
                    cv2.circle(img, (cx, cy), 10, (255,0, 255), cv2.FILLED)
        return lmList


def main():
    prev_time = 0
    curr_time = 0

    cam = cv2.VideoCapture(0) # the number->web cam number(0 is the laptop built-in cam)

    pose_detector = PoseDetector()
    while True: 
        success, img = cam.read()

        img = pose_detector.findPose(img)
        landmark_list = pose_detector.findPosition(img)

        if len(landmark_list) != 0:
            print(landmark_list[0])

        curr_time = time.time()
        fps = 1/(curr_time-prev_time)
        prev_time = curr_time

        cv2.putText(img, f"fps: {str(int(fps))}", (10, 70), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        cv2.imshow("Image", img)
        cv2.waitKey(1) # 1ms delay


if __name__ == '__main__':
    main()