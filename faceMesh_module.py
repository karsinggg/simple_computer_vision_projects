import cv2
import mediapipe as mp 
import time 

class FaceMeshDetector():
    def __init__(self, static_image_mode=False, max_num_faces=1, refine_landmarks=False,
               min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.static_image_mode = static_image_mode
        self.max_num_faces = max_num_faces
        self.refine_landmarks = refine_landmarks
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self.mpFaceMesh = mp.solutions.face_mesh  # this is to get the pose module
        self.face_mesh = self.mpFaceMesh.FaceMesh() # to get the class FaceMesh() from the module
        self.mpDraw = mp.solutions.drawing_utils # get module
        self.drawSpec = self.mpDraw.DrawingSpec(thickness=1, circle_radius=2)

    def findFace(self, img, is_draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # to change the img capture to RGB as mediapipe works with RGB image(opencv is BGR)
        self.results = self.face_mesh.process(imgRGB)
        faces = []
        if self.results.multi_face_landmarks:
            for faceLms in self.results.multi_face_landmarks:
                if is_draw:
                    self.mpDraw.draw_landmarks(img, faceLms, self.mpFaceMesh.FACEMESH_CONTOURS, self.drawSpec, self.drawSpec)

                face = []
                for id, lm in enumerate(faceLms.landmark):
                    h, w, c = img.shape
                    x, y = int(lm.x*w), int(lm.y*h)
                    # cv2.putText(img, str(id), (x, y), cv2.FONT_HERSHEY_PLAIN, 0.7, (0, 255, 0), 1)# this is to show corresponding indexes for each points
                    print(id, x, y)
                    face.append([x,y]) 
                faces.append(face)
        return img, faces
    
    # def dectectedDraw(self, img, bbox, len=30, thickness=5, rectangle_thickness=1):
    #     x, y, w, h = bbox
    #     x1, y1 = x+w, y+h

    #     cv2.rectangle(img, bbox, (0, 255, 0), rectangle_thickness)
    #     # Top left
    #     cv2.line(img, (x,y), (x+len, y), (0, 255, 0), thickness)
    #     cv2.line(img, (x,y), (x, y+len), (0, 255, 0), thickness)
    #     # Bottom right
    #     cv2.line(img, (x1,y1), (x1-len, y1), (0, 255, 0), thickness)
    #     cv2.line(img, (x1,y1), (x1, y1-len), (0, 255, 0), thickness)

    #     return img


def main():
    prev_time = 0
    curr_time = 0

    cam = cv2.VideoCapture(0) # the number->web cam number(0 is the laptop built-in cam)

    faceMesh_detector = FaceMeshDetector()
    while True: 
        success, img = cam.read()

        img, faces = faceMesh_detector.findFace(img)
        if len(faces) != 0:
            print(len(faces)) # len(faces)-> number of faces; len(faces[0]) -> the number of tracked points in one face, where faces[0] is the list of tracked points

        curr_time = time.time()
        fps = 1/(curr_time-prev_time)
        prev_time = curr_time

        cv2.putText(img, f"fps: {str(int(fps))}", (10, 70), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        cv2.imshow("Image", img)
        cv2.waitKey(1) # 1ms delay


if __name__ == '__main__':
    main()