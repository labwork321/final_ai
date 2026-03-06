import cv2
import numpy as np
import mediapipe as mp
from collections import deque

class AnatomyDetector:
    def __init__(self, config):
        self.config = config
        
        # 1. Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5
        )
        
        # 2. Face Mesh (for teeth/eyes detailed geometry)
        # Note: VisualDetector also has this. In a production system, we'd share the instance.
        # For now, separate instance for modularity.
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        
        # Temporal History
        self.history = {
            "finger_lengths": deque(maxlen=60), # 2 seconds
            "eye_aspect_ratio": deque(maxlen=300), 
            "inter_tooth_dist": deque(maxlen=60)
        }
        
    def analyze(self, frame, face_bbox=None):
        """
        Analyzes Anatomical Consistency.
        Returns a score (1.0 = Anatomically Correct, 0.0 = Morphing/Impossible)
        """
        score_hands = self._analyze_hands(frame)
        score_face_geo = self._analyze_face_geometry(frame)
        
        # If no hands detected, don't penalize.
        if score_hands is None:
            return score_face_geo
            
        # If hands detected, fusion (Weighted toward face)
        return (score_hands * 0.35) + (score_face_geo * 0.65)

    def _analyze_hands(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        
        if not results.multi_hand_landmarks:
            return None # No hands
            
        # Metric: Finger Joint Length Variance
        lm = results.multi_hand_landmarks[0].landmark
        
        def dist(i, j):
            p1 = np.array([lm[i].x, lm[i].y, lm[i].z])
            p2 = np.array([lm[j].x, lm[j].y, lm[j].z])
            return np.linalg.norm(p1 - p2)
            
        # Bone lengths
        d1 = dist(5, 6)
        d2 = dist(6, 7)
        d3 = dist(7, 8)
        
        # Ratios (Scale invariant)
        r1 = d1 / (d2 + 1e-6)
        r2 = d2 / (d3 + 1e-6)
        
        self.history["finger_lengths"].append((r1, r2))
        
        if len(self.history["finger_lengths"]) < 10: return 0.5
        
        # Variance over time
        hist = np.array(self.history["finger_lengths"])
        var = np.var(hist, axis=0) # Variance of ratios
        total_var = np.sum(var)
        
        # AI Hands often have high variance (morphing)
        if total_var > 0.01:
            return 0.2 # Morphing detected
        return 0.9 # Stable hands

    def _analyze_face_geometry(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        
        if not results.multi_face_landmarks:
            return 0.5
            
        lm = results.multi_face_landmarks[0].landmark
        
        def get_pt(idx): return np.array([lm[idx].x, lm[idx].y])
        
        # Vertical dist
        A = np.linalg.norm(get_pt(160) - get_pt(144))
        B = np.linalg.norm(get_pt(158) - get_pt(153))
        # Horizontal
        C = np.linalg.norm(get_pt(33) - get_pt(133))
        ear = (A + B) / (2.0 * C + 1e-6)
        
        self.history["eye_aspect_ratio"].append(ear)
        
        # Check for "Statue Eyes" (Variance too low)
        if len(self.history["eye_aspect_ratio"]) > 100:
            eye_var = np.var(self.history["eye_aspect_ratio"])
            if eye_var < 1e-5: 
                return 0.1 # Too perfect / Statue-like
                
        # Teeth Stability
        mouth_open = np.linalg.norm(get_pt(13) - get_pt(14))
        
        if mouth_open > 0.02: # Mouth is open
            width = np.linalg.norm(get_pt(61) - get_pt(291)) 
            self.history["inter_tooth_dist"].append(width)
            
            if len(self.history["inter_tooth_dist"]) > 10:
                width_var = np.var(self.history["inter_tooth_dist"])
                if width_var > 0.005: 
                    return 0.3
                    
        return 0.8
