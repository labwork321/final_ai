import cv2
import os
from ultralytics import YOLO
from tqdm import tqdm

class DatasetTool:
    def __init__(self, output_dir="datasets"):
        self.output_dir = output_dir
        self.yolo = YOLO("yolov8n.pt")

    def create_structure(self):
        """Creates the required folder structure."""
        paths = [
            "train/real", "train/fake",
            "val/real", "val/fake"
        ]
        created = []
        for p in paths:
            full_path = os.path.join(self.output_dir, p)
            os.makedirs(full_path, exist_ok=True)
            created.append(full_path)
        print(f"Created dataset structure in {self.output_dir}")
        return created

    def process_video(self, video_path, label, max_frames=50):
        """
        Extracts faces from a video and saves them as images.
        Auto-splits into train (80%) and val (20%).
        label: 'real' or 'fake'
        """
        if label not in ["real", "fake"]:
            print("Error: Label must be 'real' or 'fake'")
            return
            
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_interval = max(1, total_frames // max_frames)
        
        count = 0
        saved_count = 0
        
        pbar = tqdm(total=total_frames, desc=video_name)
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            if count % frame_interval == 0:
                # Decide Split (Deterministic based on count)
                split = "train" if (saved_count % 5 != 0) else "val" # 4 train, 1 val = 80/20
                
                save_dir = os.path.join(self.output_dir, split, label)
                os.makedirs(save_dir, exist_ok=True)

                # Detect Faces
                results = self.yolo(frame, classes=[0], verbose=False)
                
                for r in results:
                    for i, box in enumerate(r.boxes.xyxy):
                        x1, y1, x2, y2 = map(int, box[:4])
                        
                        # Padding
                        h, w, _ = frame.shape
                        x1 = max(0, x1 - 10)
                        y1 = max(0, y1 - 10)
                        x2 = min(w, x2 + 10)
                        y2 = min(h, y2 + 10)
                        
                        face_img = frame[y1:y2, x1:x2]
                        if face_img.size > 0:
                            fname = f"{video_name}_frame{count}_face{i}.jpg"
                            cv2.imwrite(os.path.join(save_dir, fname), face_img)
                            saved_count += 1
            
            count += 1
            pbar.update(1)
            
        cap.release()
        pbar.close()
        print(f"Extracted {saved_count} faces from {video_name}")

def interactive_mode():
    tool = DatasetTool()
    tool.create_structure()
    
    print("\n=== Dataset Preparation Tool (Auto-Split 80/20) ===")
    print("1. Process a Single Video")
    print("2. Bulk Process Directory")
    choice = input("Choice (1/2): ")
    
    if choice == "1":
        path = input("Enter video path: ").strip('"')
        label = input("Is this Real or Fake? (real/fake): ").lower()
        tool.process_video(path, label)
        
    elif choice == "2":
        source_dir = input("Enter directory containing videos: ").strip('"')
        label = input("Are these videos Real or Fake? (real/fake): ").lower()
        
        videos = [f for f in os.listdir(source_dir) if f.endswith(('.mp4', '.avi', '.mov'))]
        print(f"Found {len(videos)} videos.")
        for v in videos:
            tool.process_video(os.path.join(source_dir, v), label)

if __name__ == "__main__":
    interactive_mode()
