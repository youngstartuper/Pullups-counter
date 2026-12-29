import cv2, time, torch
from ultralytics import YOLO

model = YOLO('yolo26n-pose.pt')
cap = cv2.VideoCapture('pullups.mp4')

stage = 'down'
reps = 0
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
period = 1.0 / fps # One frame's duration
w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
start = time.monotonic()
frame_idx = 0 # Total cycles, in 2 sec 30 fps video: frame_idx = 60

while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame, verbose=False)
    kpts = results[0].keypoints.xy[0]
    
    # Left
    l_v1 = kpts[5] - kpts[7]
    l_v2 = kpts[9] - kpts[7]
    l_numer = torch.dot(l_v1, l_v2)
    l_denom = torch.linalg.norm(l_v1) * torch.linalg.norm(l_v2) + 1e-6
    l = torch.clamp(l_numer / l_denom, -1.0, 1.0)
    l_res = torch.rad2deg(torch.acos(l)).item()
    
    # Right
    r_v1 = kpts[6] - kpts[8]
    r_v2 = kpts[10] - kpts[8]
    r_numer = torch.dot(r_v1, r_v2)
    r_denom = torch.linalg.norm(r_v1) * torch.linalg.norm(r_v2) + 1e-6
    r = torch.clamp(r_numer / r_denom, -1.0, 1.0)
    r_res = torch.rad2deg(torch.acos(r)).item()
    
    if stage == 'down' and l_res < 40 and r_res < 40:
        stage = 'up'
        reps += 1
        
    if l_res > 170 and r_res > 170:
        stage = 'down'
    
    annotated_frame = results[0].plot()
    
    pos_l = (int(kpts[7][0]), int(kpts[7][1]))
    cv2.putText(annotated_frame, f'{int(l_res)} deg', pos_l, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    pos_r = (int(kpts[8][0]), int(kpts[8][1]))
    cv2.putText(annotated_frame, f'{int(r_res)} deg', pos_r, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    cv2.putText(annotated_frame, f'{reps} reps', (116, 52), cv2.FONT_HERSHEY_TRIPLEX, 0.8, (67, 67, 67), 2)
    
    cv2.imshow('Pull-ups', annotated_frame)
        
    target = start + frame_idx * period # Start of current frame
    remaining_ms = int((target - time.monotonic()) * 1000)
    wait_ms = max(1, remaining_ms)
    if (cv2.waitKey(wait_ms) & 0xFF) == ord('q'):
        break
    frame_idx += 1
    
cap.release()
cv2.destroyAllWindows()