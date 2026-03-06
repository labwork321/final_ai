import os
import shutil
import glob
import random

def force_fix():
    # 1. Check Real
    train_real = "dataset/train/real"
    val_real = "dataset/val/real"
    
    files = glob.glob(os.path.join(train_real, "*.jpg"))
    print(f"Found {len(files)} files in {train_real}")
    
    # Group by video
    groups = {}
    for f in files:
        # real (14)_frame20.jpg -> real (14)
        name = os.path.basename(f).split("_frame")[0]
        if name not in groups: groups[name] = []
        groups[name].append(f)
        
    unique_videos = list(groups.keys())
    print(f"Unique Real Videos: {len(unique_videos)}")
    
    # Force move 20% (at least 1)
    num_to_move = max(1, int(len(unique_videos) * 0.2))
    
    # Deterministic shuffle
    unique_videos.sort()
    random.seed(999) 
    random.shuffle(unique_videos)
    
    to_move = unique_videos[:num_to_move]
    print(f"Moving {len(to_move)} videos to val/real: {to_move}")
    
    for v in to_move:
        for fpath in groups[v]:
            dest = os.path.join(val_real, os.path.basename(fpath))
            shutil.move(fpath, dest)
            
    print("Done.")

if __name__ == "__main__":
    force_fix()
