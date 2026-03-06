import torch
import numpy as np
import cv2
from PIL import Image

try:
    from facenet_pytorch import InceptionResnetV1
    HAS_FACENET = True
except ImportError:
    HAS_FACENET = False
    print("Warning: 'facenet-pytorch' not installed. Temporal identity check disabled.")

class TemporalDetector:
    """
    Layer 4: Temporal Identity Forensics
    Tracks face identity stability over time using Deep Embeddings (InceptionResnetV1).
    AI videos often suffer from "Identity Drift" where the face changes slightly frame-to-frame.
    """
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.model = None
        self.history = {} # face_id -> list of embeddings
        self.max_history = 30 # 1 second buffer
        
        if HAS_FACENET:
            try:
                self.model = InceptionResnetV1(pretrained='vggface2').eval().to(device)
                print("TemporalDetector: Loaded InceptionResnetV1 (VGGFace2)")
            except Exception as e:
                print(f"TemporalDetector: Failed to load model: {e}")

    def analyze(self, raw_face, face_id):
        """
        Analyzes identity consistency.
        Returns Score: 1.0 (Stable/Real), 0.0 (Drifting/Fake)
        """
        if self.model is None or raw_face.size == 0:
            return 0.5
            
        try:
            # Preprocess for InceptionResnetV1 (160x160, normalized)
            face = cv2.resize(raw_face, (160, 160))
            face = np.transpose(face, (2, 0, 1)) # HWC -> CHW
            face = face.astype(np.float32) / 255.0
            face_tensor = torch.tensor(face).unsqueeze(0).to(self.device)
            
            # Extract Embedding
            with torch.no_grad():
                embedding = self.model(face_tensor).cpu().numpy()[0]
                
            # Normalize embedding
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
                
            # Compare with history
            if face_id not in self.history:
                self.history[face_id] = []
                # First frame is reference
                score = 0.5 
            else:
                # Calculate mean embedding of history
                history_mean = np.mean(self.history[face_id], axis=0)
                history_norm = np.linalg.norm(history_mean)
                if history_norm > 0:
                    history_mean = history_mean / history_norm
                    
                # Cosine Similarity
                similarity = np.dot(embedding, history_mean)
                
                # Heuristic:
                # Real video: Similarity is very high (> 0.8 or 0.9)
                # AI video: Drift can cause drops < 0.7
                # Face swap: Consistent but might jitter
                
                # If similarity drops suddenly, it's drift.
                if similarity < 0.6:
                    score = 0.2 # Severe drift (Identity change)
                elif similarity < 0.8:
                    score = 0.4 # Unstable
                else:
                    score = 0.8 # Stable
                    
            # Update history
            self.history[face_id].append(embedding)
            if len(self.history[face_id]) > self.max_history:
                self.history[face_id].pop(0)
                
            return score
            
        except Exception as e:
            # print(f"Temporal Check Error: {e}")
            return 0.5
