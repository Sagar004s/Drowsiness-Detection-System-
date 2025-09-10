import numpy as np
import pandas as pd
import os
import mediapipe as mp
import threading
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import customtkinter as ctk
from PIL import Image
from playsound import playsound
from datetime import datetime
from collections import deque

def overlay_image(background,overlay,x,y):
    bh,bw=background.shape[:2]
    oh,ow=overlay.shape[:2]


    if x + ow > bw or y + oh > bh:
        ow = min(ow, bw - x)
        oh = min(oh, bh - y)
        overlay = overlay[0:oh, 0:ow]

    if x+ow>bw or y+ow>bh:
        overlay=overlay[0:max(0,bh-y),(0,bw-x)]

    # for c in range(0,3):
    #     background[y:y+oh,x:x+ow,c] = overlay[:,:,c]*(overlay[:,:,3]/255.0)+\
    #     background[y:y+oh,x:x+ow,c]*(1.0- overlay[:,:,3]/255.0)

CAPTURE_DURATION=10
SAVE_DEBUG_IMAGES=True
alert_display_start_time=None

class DrowsinessDetector(nn.Module):
    def __init__(self):
        super(DrowsinessDetector, self).__init__()
        self.conv_layers=nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.fc_layers=nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*8*8,256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256,2),
            )
        
    def forward(self, x):
        x=self.conv_layers(x)
        x=self.fc_layers(x)
        return x


device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=DrowsinessDetector().to(device)
model.load_state_dict(torch.load('./model/drowsiness_detector.pth',map_location=device))
model.eval()

transform=transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((64,64)),
    transforms.ToTensor(),
])

mp_face_mesh=mp.solutions.face_mesh
face_mesh=mp_face_mesh.FaceMesh(refine_landmarks=True)

show_alert_message=False

def alert_user():
    global show_alert_message
    show_alert_message=True
    threading.Thread(target=playsound,args=("alert.mp3",),daemon=True).start()

def save_debug_image(folder_name,eye_img):
    if not SAVE_DEBUG_IMAGES:
        return
    os.makedirs(folder_name, exist_ok=True)
    timestamp=datetime.now().strftime("%H%m%d_%H%M%S_%f")
    filename=os.path.join(folder_name,f"eye_{timestamp}.png")
    cv2.imwrite(filename,eye_img)

def crop_eye_and_draw(eye_indices,landmarks,frame,frame_w,frame_h,color=(255,255,0)):
    exs=[int(landmarks[i].x*frame_w) for i in eye_indices]
    eys=[int(landmarks[i].y*frame_h) for i in eye_indices]

    ex_min,ex_max=max(min(exs)-5,0),min(max(exs)+5,frame_w)
    ey_min,ey_max=min(eys),max(eys)

    eye_height=ey_max-ey_min
    ey_center=(ey_max+ey_min)//2
    ey_min=max(ey_center-eye_height //2,0)
    ey_max=min(ey_center+eye_height//2,frame_h)

    eye_img=frame[ey_min:ey_max,ex_min:ex_max]
    cv2.rectangle(frame,(ex_min,ey_min), (ex_min,ey_max),color,1)
    return eye_img

def start_detection():
    global show_alert_message,alert_display_start_time
    cap=cv2.VideoCapture(0)
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    buffer_size=int(fps*CAPTURE_DURATION)
    print(f"Buffer size for {CAPTURE_DURATION}s :{buffer_size} frames")

    left_eye_pts=[33,133,160,159,158,157,173,246]
    right_eye_pts=[362,263,387,386,385,384,398,466]
    prediction_buffer=deque(maxlen=buffer_size)

    mp_face_mesh=mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
        )
    
    siren_img=cv2.imread("siren.png",cv2.IMREAD_UNCHANGED)
    if siren_img is None:
        raise FileNotFoundError("could not load image . make sure 'siren.png' exists.")
    if siren_img.shape[2] != 4:
        raise ValueError("siren image must have 4 channels (BGRA) for transparency.")
    siren_img=cv2.resize(siren_img,(50,50))

    while True:
        ret,frame=cap.read()
        if not ret:
            break

        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        results=mp_face_mesh.process(rgb)
        status="Face Not Detected"
        preds=[]

        if results.multi_face_landmarks:
            h,w,_=frame.shape
            landmarks=results.multi_face_landmarks[0].landmark

            def extract_eye(eye_indices):
                x_coords=[int(landmarks[i].x*w) for i in eye_indices]
                y_coords=[int(landmarks[i].y*h) for i in eye_indices]
                x_min,x_max=max(min(x_coords) -5,0),min(max(x_coords) +5,w)
                y_min,y_max=max(min(y_coords) -5,0),min(max(y_coords) +5,h)
                eye_img=frame[y_min:y_max,x_min:x_max]
                if eye_img.shape[0] < 10 or eye_img.shape[1] < 10:
                    return None
                eye_img_resized=cv2.resize(eye_img, (64,64))
                return eye_img_resized
            
            left_eye_img=extract_eye(left_eye_pts)
            right_eye_img=extract_eye(right_eye_pts)


            for eye_img_data, label in zip([left_eye_img, right_eye_img], ['left', 'right']):
                if eye_img_data is not None:
                    save_debug_image(f"./debug_eyes/{label}", eye_img_data)
                    eye_pil = Image.fromarray(eye_img_data)
                    input_tensor = transform(eye_pil).unsqueeze(0).to(device)
                    with torch.no_grad():
                        output = model(input_tensor)
                        pred = torch.argmax(output, 1).item()
                        preds.append(pred)


            

            if preds:
                avg_pred=round(sum(preds)/len(preds))
                prediction_buffer.append(avg_pred)
                status="Eyes Closed" if avg_pred == 0 else "Eyes Open"
            else:
                status="Eyes Undetected"
        else:
            status="Face Not Detected"

        if len(prediction_buffer)==buffer_size:
            closed_ratio=prediction_buffer.count(0)/buffer_size
            print(f"Closed ratio: {closed_ratio:.2f}")
            if closed_ratio >=0.7:
                status="DROWSY - ALERT!"
                alert_user()
                alert_display_start_time=datetime.now()
                prediction_buffer.clear()

        color=(0,255,0) if "Open" in status else (0,0,255)
        cv2.putText(frame,status,(30,30),cv2.FONT_HERSHEY_SIMPLEX,1,color,2)
        if show_alert_message:
            cv2.putText(frame,"ALERT! , You seem sleepy, please don't drive !",(30,80),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
            overlay_image(frame,siren_img,x=frame.shape[1]-60,y=10)
            if alert_display_start_time and (datetime.now() - alert_display_start_time).total_seconds() > 3:
                show_alert_message=False
                alert_display_start_time=None

        cv2.imshow("Drive Drowsiness Detection",frame)
        key=cv2.waitKey(1) & 0xFF

        if key == ord("q") or cv2.getWindowProperty("Drive Drosiness Detection",cv2.WND_PROP_VISIBLE)<1:
            # print("Exiting detection...")
            continue

    cap.release()
    cv2.destroyAllWindows()

def run_gui():
    ctk.set_appearance_mode("Dark")
    ctk.set_default_color_theme("dark-blue")

    app=ctk.CTk()
    app.title("Driver Drowsiness Detection")

    title=ctk.CTkLabel(app,text="Drowsiness DeTECTION",font=("Arial",24))
    title.pack(pady=20)

    start_button=ctk.CTkButton(app,text="Start Detection",command=start_detection,font=("Arial",16))
    start_button.pack(pady=20)

    quit_button=ctk.CTkButton(app,text="Exit",command=app.destroy,font=("Arial",16))
    quit_button.pack(pady=20)

    app.mainloop()

if __name__ == "__main__":
    run_gui()




        
    


