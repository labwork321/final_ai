import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
from scipy import signal
import torch
import torch.nn.functional as F
from collections import deque
from torchvision import transforms
from PIL import Image

# v4.0 Modules
from ..models.mesonet import Meso4
from ..models.swin import SwinDetector
from ..models.fusion import FusionNet
from ..utils.face_processing import align_face
from .rppg import RPPGAnalyzer
from .physics import PhysicsAnalyzer
from .packaging import PackagingAnalyzer

class VideoAnalyzer:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"VideoAnalyzer Device: {self.device}")

        # 1. Face Detection (YOLOv8)
        print("Loading YOLOv8...")
        self.yolo = YOLO("yolov8n.pt")
        
        # 2. Landmarks (MediaPipe)
        print("Loading MediaPipe Face Mesh...")
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=5, 
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # 3. Classifiers
        # MesoNet
        self.mesonet = Meso4().to(self.device)
        try:
            weights = torch.load("mesonet_v2.pth", map_location=self.device)
            self.mesonet.load_state_dict(weights)
            self.mesonet.eval()
            self.has_meso = True
            print("MesoNet loaded.")
        except:
            print("Warning: MesoNet weights not found.")
            self.has_meso = False

        # Swin Transformer
        try:
            self.swin = SwinDetector(pretrained=True).to(self.device)
            # Check for trained weights (swin_v3.pth), otherwise use ImageNet (weak baseline but works)
            try:
                swin_weights = torch.load("swin_v3.pth", map_location=self.device)
                self.swin.load_state_dict(swin_weights)
                print("Swin Transformer (Authentication) loaded.")
            except:
                print("Warning: Swin uses ImageNet weights (Not fine-tuned for Deepfakes).")
            self.swin.eval()
            self.has_swin = True
        except Exception as e:
            print(f"Swin Load Error: {e}")
            self.has_swin = False

        # Fusion Model
        self.fusion = FusionNet().to(self.device)
        try:
            fusion_weights = torch.load("fusion_v3.pth", map_location=self.device)
            self.fusion.load_state_dict(fusion_weights)
            self.fusion.eval()
        except:
            pass

        # Analyzers
        self.rppg_analyzer = RPPGAnalyzer(fps=30)
        self.phys_analyzer = PhysicsAnalyzer()
        self.pack_analyzer = PackagingAnalyzer()

        # Transforms
        self.tf_meso = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])
        self.tf_swin = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # State
        self.tracks = {}
        self.next_id = 1
        self.track_history = {} 

    def process_frame(self, frame):
        # Global Packaging Analysis (Once per frame, not per face)
        pack_score, pack_meta = self.pack_analyzer.analyze_packaging(frame)
        watermark_score, wm_label = self.pack_analyzer.check_watermark(frame)
        
        # 1. Detection
        results = self.yolo(frame, classes=[0], verbose=False)
        detections = []
        for r in results:
            for box in r.boxes.xyxy:
                detections.append(map(int, box[:4]))
        
        current_faces = {}
        
        for x1, y1, x2, y2 in detections:
            center = ((x1+x2)//2, (y1+y2)//2)
            
            # Simple Tracker
            best_id = -1
            min_dist = 100
            for tid, history in self.track_history.items():
                if not history: continue
                dist = np.linalg.norm(np.array(center) - np.array(history[-1]))
                if dist < min_dist:
                    min_dist = dist
                    best_id = tid
            
            if best_id == -1:
                best_id = self.next_id
                self.next_id += 1
                self.track_history[best_id] = []
                self.tracks[best_id] = {
                    "rgb_buffer": [], 
                    "meso_score": 0.5,
                    "swin_score": 0.5,
                    "rppg_conf": 0.0,
                    "heuristic_score": 0.5,
                    "phys_score": 0.5, # Physics Consistency
                    "geo_score": 0.5,  # Geometric Consistency
                    "verdict_buffer": deque(maxlen=30),
                    "prob_real": 0.5,
                    "bpm": 0
                }
            
            self.track_history[best_id].append(center)
            current_faces[best_id] = [x1, y1, x2, y2]
            
            # Processing
            face_raw = frame[y1:y2, x1:x2]
            if face_raw.size == 0: continue
            
            # 2. Landmarks & Alignment
            # MediaPipe
            results_mp = self.face_mesh.process(cv2.cvtColor(face_raw, cv2.COLOR_BGR2RGB))
            
            aligned_face = None
            landmarks = None
            
            if results_mp.multi_face_landmarks:
                landmarks = results_mp.multi_face_landmarks[0].landmark
                h, w, _ = face_raw.shape
                lm_points = [(int(l.x * w), int(l.y * h)) for l in landmarks] # Relative to crop? 
                # Actually align utility handles normalized 0-1 if passed landmarks object directly?
                # My align_face expects list of (x,y).
                
                # Align
                aligned_face = align_face(face_raw, lm_points, desired_size=256)
                
                # Heuristics (Blink)
                self._update_heuristics(best_id, landmarks)
                
                # PHYSICS & GEOMETRY (New!)
                # Physics (Light)
                p_score, _ = self.phys_analyzer.analyze_lighting(face_raw, landmarks)
                self.tracks[best_id]["phys_score"] = p_score
                
                # Geometry (Vanishing Point)
                g_score = self.phys_analyzer.analyze_geometry(landmarks)
                self.tracks[best_id]["geo_score"] = g_score
                
            else:
                aligned_face = cv2.resize(face_raw, (256, 256))
            
            # 3. Model Inference (Every 5 frames)
            if len(self.track_history[best_id]) % 5 == 0:
                self._run_classifiers(best_id, aligned_face)
            
            # 4. rPPG Signal Collection
            if len(self.tracks[best_id]["rgb_buffer"]) < 900: 
                self.tracks[best_id]["rgb_buffer"].append(np.mean(face_raw, axis=(0,1)))
            
            # 5. Continuous rPPG Update
            if len(self.tracks[best_id]["rgb_buffer"]) > 30 and len(self.track_history[best_id]) % 30 == 0:
                self._update_rppg(best_id)
                
            # 6. Forensic Fusion Verdict
            # Pass global packing scores too
            self._update_verdict(best_id, pack_score, watermark_score)
            
        return current_faces

    def _run_classifiers(self, tid, face_img):
        pil_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        if self.has_meso:
            try:
                t_meso = self.tf_meso(pil_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    self.tracks[tid]["meso_score"] = self.mesonet(t_meso).item()
            except: pass
        if self.has_swin:
            try:
                t_swin = self.tf_swin(pil_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    # If untrained, ignore result
                    # self.tracks[tid]["swin_score"] = self.swin(t_swin).item() 
                    pass
            except: pass

    def _update_heuristics(self, tid, landmarks):
        # Blink Check
        left_eye_top = landmarks[159]
        left_eye_bottom = landmarks[145]
        ear = abs(left_eye_top.y - left_eye_bottom.y)
        
        if ear < 0.02:
            self.tracks[tid]["heuristic_score"] = min(1.0, self.tracks[tid]["heuristic_score"] + 0.05)
        else:
            if self.tracks[tid]["heuristic_score"] > 0.5:
                self.tracks[tid]["heuristic_score"] -= 0.005
            else:
                self.tracks[tid]["heuristic_score"] += 0.001

    def _update_rppg(self, tid):
        buffer = np.array(self.tracks[tid]["rgb_buffer"])
        if len(buffer) < 30: return
        pos_signal = self.rppg_analyzer.extract_pos(buffer)
        bpm, snr = self.rppg_analyzer.calculate_bpm(pos_signal)
        self.tracks[tid]["bpm"] = bpm
        self.tracks[tid]["rppg_conf"] = min(1.0, snr / 3.0)

    def _update_verdict(self, tid, pack_score, wm_score):
        track = self.tracks[tid]
        
        # Gather ALL Forensic Signals
        # 1. Visual Artifacts (MesoNet)
        meso = track["meso_score"]
        
        # 2. Physiology (rPPG)
        rppg = track["rppg_conf"]
        
        # 3. Physics (Lighting Consistency)
        phys = track["phys_score"]
        
        # 4. Geometry (Perspective)
        geo = track["geo_score"]
        
        # 5. Digital Packaging (Noise/JPEG) - Global
        pack = pack_score
        
        # 6. Watermark - Global
        # If watermark detected (wm_score near 0 for fake), it overrides everything
        if wm_score < 0.5:
             track["prob_real"] = 0.0
             track["verdict_label"] = "WATERMARK DETECTED"
             track["verdict_buffer"].append(0.0)
             return

        # FORENSIC FUSION WEIGHTS (v4.0)
        # We value Physics/Geometry highly as requested by Hany Farid's principles
        
        # Real = High Score
        
        w_meso = 0.15
        w_rppg = 0.20
        w_phys = 0.25  # High Value
        w_geo  = 0.20
        w_pack = 0.20
        
        # Weighted Sum
        score = (meso * w_meso) + (rppg * w_rppg) + (phys * w_phys) + (geo * w_geo) + (pack * w_pack)
        
        # Verdict Logic
        label = "UNCERTAIN"
        if score > 0.65:
            label = "AUTHENTIC"
        elif score < 0.35:
            # Sub-classification
            if pack < 0.2:
                 label = "SYNTHETIC (No Noise)"
            elif rppg < 0.1:
                 label = "SYNTHETIC (No Pulse)"
            elif phys < 0.3:
                 label = "DEEPFAKE (bad physics)"
            else:
                 label = "DEEPFAKE"
        else:
             label = "UNCERTAIN"

        track["verdict_buffer"].append(score)
        track["prob_real"] = np.mean(track["verdict_buffer"])
        track["verdict_label"] = label


