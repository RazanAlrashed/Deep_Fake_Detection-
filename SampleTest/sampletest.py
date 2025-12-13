import torch
import cv2
import numpy as np
from pathlib import Path
from torchvision import transforms

# CONFIGURATION

CHECKPOINT_PATH = "/content/drive/MyDrive/checkpoints/best.pth"
VIDEO_PATH = "/content/drive/MyDrive/samplevid.mp4"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# MODEL DEFINITION

model = CNN_GRU_Detector(backbone_name="resnet18", pretrained=False, hidden_size=256)
ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
model.load_state_dict(ckpt['model_state'])
model.to(DEVICE)
model.eval()
print("Model loaded successfully!")
# VIDEO READING FUNCTION

def load_video_frames(video_path, max_frames=32, resize=(224,224)):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_idxs = np.linspace(0, total-1, num=max_frames, dtype=int)

    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        if i in frame_idxs:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, resize)
            frames.append(frame)
    cap.release()

    if len(frames) == 0:
        raise ValueError("No frames read from video.")

    # Convert to tensor
    frames = np.stack(frames)  # [T, H, W, C]
    frames = frames.astype(np.float32) / 255.0

    # Normalize 
    transform = transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    frames = torch.from_numpy(frames).permute(0,3,1,2)  
    frames = transform(frames)
    return frames
# LOAD VIDEO AND PREPROCESS

frames = load_video_frames(VIDEO_PATH)
frames = frames.unsqueeze(0).to(DEVICE) 

# PREDICT

with torch.no_grad():
    logits = model(frames)
    prob = torch.sigmoid(logits).item()
    pred = 1 if prob > 0.5 else 0

print("Prediction Result:")
print(f"Probability of being fake: {prob:.4f}")
print(f"Predicted label: {'FAKE' if pred==1 else 'REAL'}")
