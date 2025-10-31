import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
from boxmot import BotSort
from pathlib import Path

frame_width, frame_height = 1280,720
# modelPath = "./yolo-head-detection.pt"
modelPath = "./yolov8s.pt"
fps = 25
model = YOLO(modelPath,verbose=False)

def calculate_color_based_on_id(id):
  colors = [[255, 0, 0], # Red
          [0, 255, 0], # Green|
          [0, 0, 255], # Blue
          [255, 255, 0], # Yellow
          [255, 0, 255], # Magenta
          [0, 255, 255], # Cyan
          [128, 128, 128], # Gray
          [255, 255, 255], # White
          [0, 0, 0], # Black
          [192, 192, 192]]
  return colors[id % len(colors) ]



cap = cv2.VideoCapture(0)
# cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,frame_width)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,frame_height)
ret, frame = cap.read() 
tracker = BotSort(reid_weights=Path('osnet_x0_25_msmt17.pt'),half=False,device="cpu",fp16=False,track_buffer=fps*15,frame_rate=fps,fuse_first_associate=True)
thickness = 2
color = (0,0,255)
# cap_out = cv2.VideoWriter(f"output_videos/botsort_{filename}", cv2.VideoWriter_fourcc(*'MP4V'), cap.get(cv2.CAP_PROP_FPS),
#                           (frame.shape[1], frame.shape[0]))
count = 0
id_set = set()
while(cap.isOpened()):
    count +=1 
    detections = model.predict(frame,verbose=False)[0]
    # results = []
    if not ret:
        break

    # if np.array(detections.boxes.data.tolist()).ndim < 2:
    #     results = [[0, 0, 0, 0, 0.0922948837280273, 0]] 
    try:
        ts = tracker.update(np.array(detections.boxes.data.tolist()), frame)
        xyxys = ts[:,0:4].astype('int') # float64 to int
        ids = ts[:, 4].astype('int') # float64 to int 
        confs = ts[:, 5]
        clss = ts[:, 6]
        if ts.shape[0] != 0:
            for xyxy, id, conf, cls in zip(xyxys, ids, confs, clss):

                if cls != 0 or conf < 0.7:
                    continue
                id_set.add(id)
                cv2.rectangle(
                    frame,
                    (xyxy[0], xyxy[1]),
                    (xyxy[2], xyxy[3]),
                    calculate_color_based_on_id(id),
                    thickness
                )
                cv2.putText(
                    frame,
                    f'id: {id}',
                    (xyxy[0], xyxy[1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    calculate_color_based_on_id(id),
                    thickness
                )
            cv2.putText(
                    frame,
                    f'Count: {len(id_set)}',
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0,0,0),
                    thickness
                )
            cv2.putText(
                    frame,
                    f'Frame: {count}',
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0,0,0),
                    thickness
                )
            
            cv2.imshow('Frame', frame)

            # cap_out.write(frame)

    except Exception as e:
        #  print("Error:",e)
         pass
    ret, frame = cap.read()         
    if cv2.waitKey(25) & 0xFF == ord('q'): 
            break

cap.release() 
cv2.destroyAllWindows() 
print(f"botsort_{filename}")
print(len(id_set),id_set)