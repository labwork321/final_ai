import cv2
import os
import glob
import mediapipe as mp
import numpy as np
from tqdm import tqdm
import random

# Configuration
CONFIG = {
    "raw_dir": "raw_dataset", # input: raw_dataset/real, raw_dataset/fake
    "output_dir": "dataset",  # output: dataset/train/real, dataset/val/real...
    "sample_rate": 4,         # Extract 1 frame every 4 frames (More data)
    "val_split": 0.2,         # 20% validation
    "img_size": 224,          # EfficientNet-B0 input size (Matches train.py)
    "max_frames_per_video": 200 # Process more frames per video
}

def setup_dirs():
    for split in ["train", "val"]:
        for label in ["real", "fake"]:
            os.makedirs(os.path.join(CONFIG["output_dir"], split, label), exist_ok=True)

def process_video(video_path, label, face_mesh):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    extracted = 0
    frame_idx = 0
    
    # Deterministic Split (Hash-based) to prevent leakage
    # 20% of videos go to VAL, 80% to TRAIN
    # Python's hash() can vary between runs, so use md5 for true stability, 
    # but for this local session, a seeded random or simple modulo on bytes is enough.
    # Let's use a stable hash on the filename.
    import hashlib
    hash_object = hashlib.md5(video_name.encode())
    hex_dig = hash_object.hexdigest()
    # Take last char, convert to int (0-15). If < 3 (roughly 20%), it's val.
    if int(hex_dig[-1], 16) < 3: 
        split = "val"
    else:
        split = "train"
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        if frame_idx % CONFIG["sample_rate"] == 0 and extracted < CONFIG["max_frames_per_video"]:
            # Detect Face
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)
            
            if results.multi_face_landmarks:
                # Take largest face
                # For simplicity, just taking the first one
                lm = results.multi_face_landmarks[0]
                h, w, _ = frame.shape
                
                # BBox
                x_vals = [l.x * w for l in lm.landmark]
                y_vals = [l.y * h for l in lm.landmark]
                x1, x2 = int(min(x_vals)), int(max(x_vals))
                y1, y2 = int(min(y_vals)), int(max(y_vals))
                
                # Pad (20%)
                pad_x = (x2 - x1) * 0.2
                pad_y = (y2 - y1) * 0.2
                x1 = max(0, int(x1 - pad_x))
                y1 = max(0, int(y1 - pad_y))
                x2 = min(w, int(x2 + pad_x))
                y2 = min(h, int(y2 + pad_y))
                
                # Crop and Resize
                if x2 > x1 and y2 > y1:
                    face = frame[y1:y2, x1:x2]
                    try:
                        face = cv2.resize(face, (CONFIG["img_size"], CONFIG["img_size"]))
                        
                        # Save
                        save_name = f"{video_name}_frame{frame_idx}.jpg"
                        save_path = os.path.join(CONFIG["output_dir"], split, label, save_name)
                        cv2.imwrite(save_path, face)
                        extracted += 1
                    except Exception as e:
                        print(f"Error saving {video_name}: {e}")
                        pass
        
        frame_idx += 1
        if extracted >= CONFIG["max_frames_per_video"]:
            break
            
    cap.release()

def main():
    if not os.path.exists(CONFIG["raw_dir"]):
        print(f"Error: '{CONFIG['raw_dir']}' not found.")
        print("Please create:")
        print("  raw_dataset/real  (put MP4s here)")
        print("  raw_dataset/fake  (put MP4s here)")
        return

    setup_dirs()
    
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True, 
        max_num_faces=1,
        min_detection_confidence=0.5
    )
    
    for label in ["real", "fake"]:
        video_files = glob.glob(os.path.join(CONFIG["raw_dir"], label, "*.*")) # mp4, avi, etc
        print(f"Processing {len(video_files)} {label} videos...")
        
        for vid in tqdm(video_files):
            process_video(vid, label, face_mesh)
            
    print("\nProcessing Complete!")
    print(f"Images saved to '{CONFIG['output_dir']}'")
    print("You can now run 'python train.py'")

if __name__ == "__main__":
    main()
