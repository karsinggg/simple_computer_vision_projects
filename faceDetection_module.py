import cv2
import mediapipe as mp 
import time 

class FaceDetector():
    def __init__(self, min_detection_confidence=0.5, model_selection=0):
        self.min_detection_confidence = min_detection_confidence
        self.model_selection = model_selection

        self.mpFaceDetection = mp.solutions.face_detection  # this is to get the pose module
        self.face_detection = self.mpFaceDetection.FaceDetection() # to get the class Pose() from the module
        self.mpDraw = mp.solutions.drawing_utils # get module

    def findFace(self, img, is_draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # to change the img capture to RGB as mediapipe works with RGB image(opencv is BGR)
        self.results = self.face_detection.process(imgRGB)
        bboxs = []
        if self.results.detections:
            for id, detection in enumerate(self.results.detections):  # the ids are the points of each part of hands
                # print(id, detection)
                # print(detection.score) # detection value
                # print(detection.location_data.relative_bounding_box)
                boundingBoxClass = detection.location_data.relative_bounding_box
                # self.mpDraw.draw_detection(img, detection) # built-in draw function
                h, w, c = img.shape # to get the height, width for the video dimension
                boundingBox = int(boundingBoxClass.xmin * w), int(boundingBoxClass.ymin * h), \
                            int(boundingBoxClass.width * w), int(boundingBoxClass.height * h)
                bboxs.append([id, boundingBox, detection.score])
                if is_draw:
                    # cv2.rectangle(img, boundingBox, (0, 255, 0), 2) # normal draw
                    img = self.dectectedDraw(img, boundingBox)
                    cv2.putText(img, f"{int(detection.score[0]*100)}%", (boundingBox[0], boundingBox[1]-20), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
        return img, bboxs
    
    def dectectedDraw(self, img, bbox, len=30, thickness=5, rectangle_thickness=1):
        x, y, w, h = bbox
        x1, y1 = x+w, y+h

        cv2.rectangle(img, bbox, (0, 255, 0), rectangle_thickness)
        # Top left
        cv2.line(img, (x,y), (x+len, y), (0, 255, 0), thickness)
        cv2.line(img, (x,y), (x, y+len), (0, 255, 0), thickness)
        # Bottom right
        cv2.line(img, (x1,y1), (x1-len, y1), (0, 255, 0), thickness)
        cv2.line(img, (x1,y1), (x1, y1-len), (0, 255, 0), thickness)

        return img


def main():
    prev_time = 0
    curr_time = 0

    cam = cv2.VideoCapture(0) # the number->web cam number(0 is the laptop built-in cam)

    face_detector = FaceDetector()
    while True: 
        success, img = cam.read()

        img, bbox = face_detector.findFace(img)
        if len(bbox) != 0:
            print(bbox)

        curr_time = time.time()
        fps = 1/(curr_time-prev_time)
        prev_time = curr_time

        cv2.putText(img, f"fps: {str(int(fps))}", (10, 70), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        cv2.imshow("Image", img)
        cv2.waitKey(1) # 1ms delay


if __name__ == '__main__':
    main()