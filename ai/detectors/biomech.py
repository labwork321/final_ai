import numpy as np
import mediapipe as mp
import cv2

class BiomechDetector:
    """
    Layer 6: Biomechanical & Physics Forensics
    Analyzes motion consistency (Bone length) and Dynamics (Jerk/Acceleration).
    """
    def __init__(self, config):
        self.config = config
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5
        )
        # History for temporal analysis
        self.bone_history = {} # id -> list of lengths
        self.prev_gray = None
        self.prev_flow = None
        
    def analyze(self, frame, face_bbox):
        """
        Analyzes body biomechanics and motion physics.
        """
        h, w, _ = frame.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Optical Flow Physics (Global Motion)
        # Calculate "Jerk" (Change in Acceleration)
        # AI video often has "floaty" motion (low jerk) or "glitchy" motion (infinite jerk).
        score_physics = 0.5
        
        if self.prev_gray is not None:
            # ROI: Analyze flow around the face to see head movement physics
            x1, y1, x2, y2 = face_bbox
            # Expand slightly
            x1, y1 = max(0, x1-20), max(0, y1-20)
            x2, y2 = min(w, x2+20), min(h, y2+20)
            
            roi_gray = gray[y1:y2, x1:x2]
            prev_roi = self.prev_gray[y1:y2, x1:x2]
            
            if roi_gray.shape == prev_roi.shape and roi_gray.size > 0:
                flow = cv2.calcOpticalFlowFarneback(prev_roi, roi_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                
                # Magnitude of flow (Velocity)
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                avg_velocity = np.mean(mag)
                
                # Acceleration & Jerk would require 3 frames history.
                # For now, we use a heuristic: High-Freq jitter in flow field
                # AI often has "wobble" in the background/edges.
                flow_std = np.std(mag)
                
                # Heuristic:
                # Real video: Motion is coherent (Low std dev relative to mean).
                # AI video: Motion is incoherent (High std dev).
                if avg_velocity > 0:
                    coherence = flow_std / (avg_velocity + 1e-6)
                    
                    if coherence > 2.0: 
                        score_physics = 0.3 # Incoherent motion (Warping)
                    elif coherence < 0.1:
                        score_physics = 0.4 # Too perfect/linear
                    else:
                        score_physics = 0.8 # Natural
        
        self.prev_gray = gray
        
        # 2. Bone Length Constancy (Existing Logic)
        results = self.pose.process(frame)
        if not results.pose_landmarks:
             # Just return physics score if no body
             return score_physics
             
        lm = results.pose_landmarks.landmark
        
        # Check ownership (Nose approx)
        nose_x, nose_y = int(lm[0].x * w), int(lm[0].y * h)
        x1, y1, x2, y2 = face_bbox
        
        # Relaxed check: Allow nose to be slightly outside bbox (e.g. above for forehead, or just proximity)
        # Center of bbox
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        # Max dimension
        size = max(x2-x1, y2-y1) * 1.5 # 1.5x Tolerance
        
        if not (abs(nose_x - cx) < size and abs(nose_y - cy) < size):
            return score_physics # Body doesn't match/too far
            
        l_arm = np.linalg.norm(np.array([lm[11].x, lm[11].y]) - np.array([lm[13].x, lm[13].y]))
        r_arm = np.linalg.norm(np.array([lm[12].x, lm[12].y]) - np.array([lm[14].x, lm[14].y]))
        
        if "main" not in self.bone_history: self.bone_history["main"] = []
        self.bone_history["main"].append((l_arm, r_arm))
        if len(self.bone_history["main"]) > 30: self.bone_history["main"].pop(0)
            
        history = np.array(self.bone_history["main"])
        if len(history) < 10: return score_physics
        
        total_var = np.std(history[:, 0]) + np.std(history[:, 1])
        penalty = total_var * 5.0
        score_bones = max(0.2, 1.0 - penalty)
        
        # Fuse
        return (score_physics * 0.4) + (score_bones * 0.6)
