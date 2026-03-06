import cv2
import numpy as np
import torch
from PIL import Image, ImageChops, ImageEnhance
import os
import yaml

# Import VisualDetector to reuse the deepfake AI model without changing video pipeline code
from ..detectors.visual import VisualDetector

class ImageAnalyzer:
    def __init__(self, config_path="config.yaml"):
        # Determine device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load configuration
        self.config = {}
        try:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_file = os.path.join(base_dir, config_path)
            if os.path.exists(config_file):
                with open(config_file, "r") as f:
                    self.config = yaml.safe_load(f)
        except Exception as e:
            print(f"ImageAnalyzer config error: {e}")
            
        # Initialize Detectors for Hybrid Ensemble
        # 1. Visual (Swin/EffNet Ensemble)
        from ..detectors.visual import VisualDetector
        vis_config = self.config.get("modules", {}).get("visual", {})
        self.visual_detector = VisualDetector(vis_config, self.device)
        
        # 2. Frequency (FFT/Spectral Fingerprints)
        from ..detectors.frequency import FrequencyDetector
        freq_config = self.config.get("modules", {}).get("frequency", {})
        self.frequency_detector = FrequencyDetector(freq_config)
        
        # 3. Fusion Engine
        from .fusion import FusionEngine
        fusion_config = self.config.get("fusion", {})
        self.fusion_engine = FusionEngine(fusion_config)

    def analyze_image(self, image_path):
        try:
            # 1. Forensic Layer: ELA & Noise Analysis
            # Checks for compression levels and sensor noise distribution
            original = Image.open(image_path).convert('RGB')
            
            temp_path = "temp_ela.jpg"
            original.save(temp_path, 'JPEG', quality=90)
            resaved = Image.open(temp_path).convert('RGB')
            
            ela_image = ImageChops.difference(original, resaved)
            extrema = ela_image.getextrema()
            max_diff = max([ex[1] for ex in extrema]) if extrema else 1
            scale = 255.0 / (max_diff + 1e-6)
            
            ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
            ela_np = np.array(ela_image)
            mean_diff = np.mean(ela_np)
            
            # ELA Score (Real images have low/consistent diff)
            # Standard social media images often have mean_diff ~10-15
            # Dividing by 60.0 makes the penalty very light for real files.
            ela_score = max(0.5, 1.0 - (mean_diff / 60.0)) 
            
            # 2. Hybrid AI Analysis
            frame = cv2.imread(image_path)
            if frame is None:
                raise ValueError(f"Could not read image from {image_path}")
            
            # Detect faces for targeted forensic analysis
            faces = self.visual_detector.detect_faces(frame)
            
            if not faces:
                # Analyze full image if no faces
                visual_prob = self.visual_detector.analyze(frame)
                freq_prob = self.frequency_detector.analyze(frame)
                
                signals = {
                    "visual": visual_prob,
                    "frequency": freq_prob,
                    "ela": float(ela_score)
                }
                
                final_score, label, breakdown = self.fusion_engine.fuse("full_image", signals, reset_history=True)
            else:
                # If faces exist, we aggregate or pick the most synthetic looking one
                results = []
                for face_id, face_data in faces.items():
                    aligned = face_data["aligned"]
                    bbox = face_data["bbox"]
                    x1, y1, x2, y2 = bbox
                    raw_face = frame[y1:y2, x1:x2]
                    
                    v_s = self.visual_detector.analyze(aligned)
                    f_s = self.frequency_detector.analyze(raw_face)
                    
                    sig = {"visual": v_s, "frequency": f_s, "ela": float(ela_score)}
                    f_score, f_label, f_breakdown = self.fusion_engine.fuse(f"face_{face_id}", sig, reset_history=True)
                    results.append((f_score, f_label, f_breakdown))
                
                # Pick the minimum score (highest risk of deepfake)
                final_score, label, breakdown = min(results, key=lambda x: x[0])
            
            return {
                "verdict": label,
                "confidence": final_score if "AUTHENTIC" in label else (1.0 - final_score),
                "ela_metric": float(mean_diff),
                "breakdown": breakdown
            }
            
        except Exception as e:
            return {"error": str(e)}
            
        except Exception as e:
            return {"error": str(e)}
