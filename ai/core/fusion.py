import numpy as np
from collections import deque

class FusionEngine:
    def __init__(self, config):
        self.weights = config.get("weights", {
            "visual": 0.40,
            "physio": 0.15,
            "biomech": 0.10,
            "frequency": 0.20,
            "ela": 0.10,
            "audio": 0.05
        })
        self.history = {} # id -> list of scores
        
    def fuse(self, face_id, signals, reset_history=False):
        """
        Bayesian-inspired fusion with Evidence Accumulation (v6.0).
        Different from avg, if ANY signal is a "Red Flag" (< 0.2), it drags the score down heavily.
        """
        if reset_history or face_id not in self.history:
            self.history[face_id] = deque(maxlen=30) 
            
        # 1. Evidence Accumulation
        current_score = 0.5
        
        red_flags = []
        possible_fakes = []
        
        weighted_sum = 0
        total_weight = 0
        
        active_weights = self.weights.copy()
        
        # Gating Logic
        if signals.get("physio", 0.5) in [0.4, 0.5]:
            active_weights["physio"] = 0.0
        if signals.get("biomech", 0.5) == 0.5:
             active_weights["biomech"] = 0.0
        if signals.get("audio", 0.5) == 0.5:
            active_weights["audio"] = 0.0

        for modality, score in signals.items():
            if score is None: continue
            
            w = active_weights.get(modality, 0.0)
            if w == 0: continue
            
            weighted_sum += score * w
            total_weight += w
            
            if score < 0.25 and w > 0.05: # Changed from 0.20 to 0.25 for red flags
                red_flags.append(modality)
            elif score < 0.45 and w > 0.05:
                possible_fakes.append(modality)
                
        # Base weighted average
        if total_weight > 0:
            current_score = (weighted_sum / total_weight) + 0.10 # v11.0: Strong +10% Real Bias
            
        # --- Opinionated Decisiveness (v11.0) ---
        # Using a gentler curve for stability
        if current_score > 0.55:
            current_score = 0.5 + 0.5 * pow((current_score - 0.5) / 0.5, 0.7)
        elif current_score < 0.45:
            current_score = 0.5 - 0.5 * pow((0.5 - current_score) / 0.5, 0.7)
            
        # Final Clamping
        current_score = max(0.01, min(0.99, current_score))
            
        # Vetoes (v11.0: Real-Bias Calibration)
        visual_score = signals.get("visual", 0.5)
        if visual_score > 0.8:
            # Shield Active: We ignore lone red flags from other modules
            if len(red_flags) <= 1:
                red_flags = []
                current_score = max(current_score, 0.6)

        if len(red_flags) >= 3:
            current_score = min(current_score, 0.1) 
        elif len(red_flags) == 2:
            current_score = min(current_score, 0.25)
        elif len(red_flags) == 1:
            if current_score < 0.5: # Harder to veto if score is healthy
                current_score = min(current_score, 0.4)
        
        # Identity Drift Veto
        temporal_score = signals.get("temporal")
        if temporal_score and temporal_score < 0.20:
             current_score = min(current_score, 0.1)
             red_flags.append("temporal")
             
        # 2. Temporal Smoothing (Skip for static images)
        if reset_history:
            smoothed_score = current_score # No smoothing for static
        else:
            self.history[face_id].append(current_score)
            smoothed_score = np.mean(self.history[face_id])
        
        # 3. Decision Logic (v17.0: Extreme Forensic Sensitivity)
        
        # A. Red Flag / Hard Veto Logic
        # If any single forensic layer is extremely suspicious, it triggers an investigation.
        red_threshold = 0.25
        severe_red_flag = False
        
        for name, score in signals.items():
            if score is not None and score < red_threshold:
                severe_red_flag = True
                red_flags.append(name)
        
        if severe_red_flag:
            # Drop the overall score immediately if one layer is highly certain it's fake
            smoothed_score = min(smoothed_score, 0.35)

        # B. Decision Thresholds (Professional Standard)
        # Higher bar for 'Authentic' to ensure forensic accuracy
        if smoothed_score > 0.70: 
            label = "AUTHENTIC"
        elif smoothed_score < 0.45:
            # Map specific flags to detailed labels
            if "temporal" in red_flags:
                label = "FAKE (Identity Glitch)"
            elif "audio" in red_flags:
                label = "FAKE (Voice Cloning)"
            elif "anatomy" in red_flags:
                label = "FAKE (Anatomy Fail)"
            elif "physio" in red_flags:
                label = "FAKE (Synthetic Liveness)"
            elif "frequency" in red_flags or "ela" in red_flags:
                label = "FAKE (AI Spectral Artifacts)"
            else:
                label = "SYNTHETIC (Deepfake)"
        else:
            label = "UNCERTAIN (Suspicious Artifacts)"
        
        return smoothed_score, label, signals
