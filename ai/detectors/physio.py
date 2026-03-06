import numpy as np
from scipy import signal

class PhysioDetector:
    def __init__(self, config):
        self.config = config
        self.buffer_size = config.get("window_size", 300)
        self.buffers = {} # face_id -> list of means
        
    def update(self, face_id, raw_face):
        if raw_face.size == 0: return 0.5, 0.0
        
        if face_id not in self.buffers:
            self.buffers[face_id] = []
            
        # Extract mean RGB
        mean_rgb = np.mean(raw_face, axis=(0,1))
        self.buffers[face_id].append(mean_rgb)
        
        if len(self.buffers[face_id]) > self.buffer_size:
            self.buffers[face_id].pop(0)
            
        # Analyze if enough data
        if len(self.buffers[face_id]) >= 60: # Minimum 2 seconds
            return self.analyze_rppg(self.buffers[face_id])
        else:
            return 0.5, 0.0 # Gathering data
            
    def analyze_rppg(self, buffer):
        # POS Algorithm
        data = np.array(buffer)
        
        # Temporal normalization
        mean = np.mean(data, axis=0)
        norm_data = data / (mean + 1e-6)
        
        # Projection
        # S1 = G - B, S2 = G + B - 2R
        S1 = norm_data[:, 1] - norm_data[:, 2]
        S2 = norm_data[:, 1] + norm_data[:, 2] - 2 * norm_data[:, 0]
        
        # Alpha tuning
        S1_std = np.std(S1)
        S2_std = np.std(S2)
        alpha = S1_std / (S2_std + 1e-6)
        
        P = S1 + alpha * S2
        
        # Frequency Analysis
        fs = 30 # Approx
        f, psd = signal.periodogram(P, fs=fs)
        
        roi_mask = (f >= 0.7) & (f <= 4.0)
        if np.sum(roi_mask) == 0: return 0.0, 0.0
        
        roi_f = f[roi_mask]
        roi_psd = psd[roi_mask]
        
        # Calculate BPM
        peak_idx = np.argmax(roi_psd)
        bpm = roi_f[peak_idx] * 60
        
        # Signal Quality Index (SQI)
        # 1. Peak Ratio (Max power / Total power in band)
        max_power = np.max(roi_psd)
        total_power = np.sum(roi_psd)
        peak_ratio = max_power / (total_power + 1e-6)
        
        # 2. Entropy (Spectral flatness)
        # Low entropy = clear peak = Real
        # High entropy = noise = Fake
        prob_dist = roi_psd / (total_power + 1e-6)
        entropy = -np.sum(prob_dist * np.log(prob_dist + 1e-9))
        
        # Score Logic
        # Real pulses have high peak ratio (> 0.5) and low entropy.
        # Fakes have low peak ratio or very noisy spectrum.
        
        score = min(1.0, peak_ratio * 1.5)
        score = min(1.0, peak_ratio * 1.5)
        if entropy > 2.0: 
            # High entropy means noise (webcam compression), not necessarily fake.
            # Return neutral/uncertain instead of penalizing heavily.
            return 0.4, bpm
        
        return score, bpm
