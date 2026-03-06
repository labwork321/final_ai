import os
import shutil
import glob
import random

def fix_split():
    base_dir = "dataset"
    val_ratio = 0.2
    
    for label in ["real", "fake"]:
        train_dir = os.path.join(base_dir, "train", label)
        val_dir = os.path.join(base_dir, "val", label)
        
        if not os.path.exists(train_dir): continue
        if not os.path.exists(val_dir): os.makedirs(val_dir)
        
        # Get all files
        files = glob.glob(os.path.join(train_dir, "*.jpg"))
        
        # Group by video name to avoid leakage
        # Filename format: {video_name}_frame{idx}.jpg
        video_groups = {}
        for f in files:
            basename = os.path.basename(f)
            # Find the last underscore which precedes 'frame'
            # But wait, video name might have underscores. 
            # The script uses f"{video_name}_frame{frame_idx}.jpg"
            # So splitting by "_frame" is safer.
            if "_frame" in basename:
                video_name = basename.rsplit("_frame", 1)[0]
                if video_name not in video_groups:
                    video_groups[video_name] = []
                video_groups[video_name].append(f)
        
        videos = list(video_groups.keys())
        # Shuffle deterministically
        videos.sort()
        random.seed(42)
        random.shuffle(videos)
        
        num_val = int(len(videos) * val_ratio)
        val_videos = videos[:num_val]
        
        print(f"[{label}] Moving {len(val_videos)} videos ({num_val}/{len(videos)}) to VAL...")
        
        for v in val_videos:
            for f_path in video_groups[v]:
                f_name = os.path.basename(f_path)
                dest = os.path.join(val_dir, f_name)
                shutil.move(f_path, dest)
                
    print("Split correction complete.")

if __name__ == "__main__":
    fix_split()
