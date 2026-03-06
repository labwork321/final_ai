import torch
import torch.nn as nn
from torchvision import transforms
from ultralytics import YOLO
from PIL import Image
import cv2
import mediapipe as mp
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning) # Silence meshgrid/protobuf warnings
warnings.filterwarnings("ignore", category=FutureWarning) # Silence torch.load warnings

# Try importing timm
try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    print("Warning: 'timm' not installed. VisualDetector will use MesoNet fallback.")

from ..models.mesonet import Meso4
from ..utils.face_processing import align_face

class VisualDetector:
    """
    VisualEnsemble (Layer 1): Multi-Model Spatial Artifact Detection
    Combines EfficientNet (local texture), Xception (deepfake benchmark), and ViT (global attention).
    """
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.models = {}
        self.transforms = {}
        
        # 1. Face Detection & Landmarks
        self.yolo = YOLO("yolov8n.pt")
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=5, 
            refine_landmarks=True,
            min_detection_confidence=0.5
        )

        # 2. Ensemble Setup
        # Pipeline passes config["modules"]["visual"], so 'config' IS the visual config.
        # But we check for nested key just in case.
        if "visual" in config:
            ensemble_config = config["visual"]
        else:
            ensemble_config = config
            
        model_list = ensemble_config.get("models", ["efficientnet_b0", "xception", "vit_base_patch16_224"])
        weights_map = ensemble_config.get("weights", {})
        
        # Resolve absolute paths for weights to avoid CWD issues
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        for model_name in model_list:
            w_path = weights_map.get(model_name)
            if w_path and not os.path.isabs(w_path):
                w_path = os.path.join(base_dir, w_path)
                
            if "efficientnet_b0" in model_name:
                self._load_torchvision_model(model_name, w_path)
            elif HAS_TIMM:
                self._load_timm_model(model_name, w_path)
        
        # Fallback to MesoNet if ensemble is empty
        if not self.models:
            print("VisualDetector: No ensemble models loaded. Activating MesoNet fallback.")
            self._load_mesonet()

    def _load_torchvision_model(self, model_name, weights_path):
        from torchvision.models import efficientnet_b0
        try:
            print(f"VisualEnsemble: Initializing {model_name} via Torchvision...")
            # Initialize with no weights first (we load ours)
            model = efficientnet_b0(weights=None)
            
            # Reconstruct Head (Must match train.py)
            num_ftrs = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.4, inplace=True),
                nn.Linear(num_ftrs, 1)
            )
            
            model = model.to(self.device)
            
            if weights_path and os.path.exists(weights_path):
                # Load State Dict
                state_dict = torch.load(weights_path, map_location=self.device)
                model.load_state_dict(state_dict)
                print(f"VisualEnsemble: Successfully Loaded {model_name} from {weights_path}")
            else:
                 print(f"VisualEnsemble: Weights not found for {model_name} at {weights_path}")
                 return # Don't add to self.models if no weights

            model.eval()
            self.models[model_name] = model
            
            # Transforms (Match train.py)
            size = 224
            self.transforms[model_name] = transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            
        except Exception as e:
             print(f"VisualEnsemble: Failed to load {model_name}: {e}")

    def _load_timm_model(self, model_name, weights_path):
        try:
            print(f"VisualEnsemble: Initializing {model_name} via TIMM...")
            # Create model with binary head
            model = timm.create_model(model_name, pretrained=False, num_classes=1).to(self.device)
            
            # Load weights if provided
            if weights_path and os.path.exists(weights_path):
                # Using weights_only=True for security and to silence FutureWarnings
                state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
                model.load_state_dict(state_dict)
                print(f"VisualEnsemble: Loaded {model_name} from {weights_path}")
                model.eval()
                
                # Setup specific transforms based on model requirements
                size = 224
                if "efficientnet_b7" in model_name: size = 600
                elif "efficientnet_b3" in model_name: size = 300
                elif "efficientnet_v2" in model_name: size = 224
                elif "swin" in model_name: size = 224
                elif "vit" in model_name: size = 224
                elif "coatnet" in model_name: size = 224
                elif "mobilenet" in model_name: size = 224
                elif "resnet" in model_name: size = 224
                elif "xception" in model_name: size = 299
                
                self.models[model_name] = model
                self.transforms[model_name] = transforms.Compose([
                    transforms.Resize((size, size)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])
            else:
                print(f"VisualEnsemble: Weights not found for {model_name} at {weights_path}. Skipping.")
                
        except Exception as e:
            print(f"VisualEnsemble: Failed to initialize {model_name}: {e}")

    def _load_mesonet(self):
        try:
            # Resolve path relative to this file
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            weights_path = os.path.join(base_dir, "mesonet_v2.pth")
            
            self.meso = Meso4().to(self.device)
            if os.path.exists(weights_path):
                self.meso.load_state_dict(torch.load(weights_path, map_location=self.device))
                self.meso.eval()
                self.models["mesonet"] = self.meso
                print(f"VisualEnsemble: Loaded MesoNet Fallback from {weights_path}")
            else:
                print(f"VisualEnsemble: MesoNet weights not found at {weights_path}")
                return
            self.transforms["mesonet"] = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize([0.5]*3, [0.5]*3)
            ])
            print("VisualEnsemble: Loaded MesoNet Fallback")
        except:
            print("VisualEnsemble: Failed to load MesoNet fallback.")

    def detect_faces(self, frame):
        """ Returns dict of {id: {bbox, landmarks, aligned}} """
        # Simplified wrapper to use existing pipeline logic
        # (Copied from previous implementation for consistency)
        results = self.yolo(frame, classes=[0], verbose=False)
        faces = {}
        idx = 0
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_results = self.face_mesh.process(rgb)
        
        if mp_results.multi_face_landmarks:
             for lm in mp_results.multi_face_landmarks:
                h, w, _ = frame.shape
                x_vals = [l.x * w for l in lm.landmark]
                y_vals = [l.y * h for l in lm.landmark]
                x1, x2 = int(min(x_vals)), int(max(x_vals))
                y1, y2 = int(min(y_vals)), int(max(y_vals))
                
                # Match Training Preprocessing: 20% Relative Padding
                # pad_x = (x2 - x1) * 0.2
                # pad_y = (y2 - y1) * 0.2
                w_box = x2 - x1
                h_box = y2 - y1
                
                pad_x = int(w_box * 0.2)
                pad_y = int(h_box * 0.2)
                
                x1, y1 = max(0, x1-pad_x), max(0, y1-pad_y)
                x2, y2 = min(w, x2+pad_x), min(h, y2+pad_y)
                
                # Match Training: No Alignment, Just Crop & Resize
                # aligned = align_face(..., lm_points, ...) <-- REMOVED because training didn't use it
                
                if x2 > x1 and y2 > y1:
                    face_crop = frame[y1:y2, x1:x2]
                    # Resizing happens in analyze() via transforms, but we store the crop here
                    # effectively replacing 'aligned' with 'face_crop'
                    aligned = face_crop 
                else:
                    aligned = np.zeros((256, 256, 3), dtype=np.uint8)

                faces[idx] = {
                    "bbox": (x1, y1, x2, y2),
                    "landmarks": lm.landmark,
                    "aligned": aligned
                }
                idx += 1
        return faces

    def analyze(self, face_crop):
        if not self.models: return 0.5
        
        scores = []
        try:
            # face_crop is now the raw crop (BGR), not aligned.
            # DEBUG: Save one frame to check preprocessing
            if not os.path.exists("debug_crop.jpg"):
                cv2.imwrite("debug_crop.jpg", face_crop)

            # Convert to PIL
            pil_img = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
            
            for name, model in self.models.items():
                tf = self.transforms[name]
                t_img = tf(pil_img).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    output = model(t_img)
                    if name == "mesonet":
                        # MesoNet usually returns prob(Real)
                        prob = output.item()
                    else:
                        # Direct Probability (1.0 = Authentic)
                        prob = torch.sigmoid(output).item()
                    
                    scores.append(prob)
            
            if not scores: return 0.5
            
            final_visual_score = np.mean(scores)
            
            # Forensic Debugging: Show how each expert voted
            expert_votes = {list(self.models.keys())[i]: f"{scores[i]:.4f}" for i in range(len(scores))}
            print(f"Forensic Audit [Visual]: {expert_votes} -> Final: {final_visual_score:.4f}")
            
            return final_visual_score
            
        except Exception as e:
            print(f"VisualAnalysis Error: {e}")
            return 0.5
