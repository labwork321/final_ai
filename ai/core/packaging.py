import numpy as np
import cv2
from scipy.fftpack import dct

class PackagingAnalyzer:
    def __init__(self):
        pass
        
    def analyze_packaging(self, frame):
        """
        Analyzes digital packaging artifacts.
        1. Noise Analysis (High Frequency Residual)
        2. JPEG Artifact Detection (Blockiness)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Noise Residual (Simple high-pass)
        # Blur the image and subtract from original -> High Freq Noise
        blurred = cv2.GaussianBlur(gray, (5,5), 0)
        noise = cv2.absdiff(gray, blurred)
        
        # Real sensors have consistent Gaussian-like noise.
        # AI generated often is too smooth or has pattern noise.
        
        noise_std = np.std(noise)
        
        # Score: 
        # Extremely low noise (std < 2) -> Synthetic/Smooth -> Fake
        # Normal noise (std > 5) -> Sensor -> Real
        noise_score = min(1.0, noise_std / 5.0)
        
        # 2. JPEG Blockiness (8x8 Grid Check)
        # Deepfakes re-encoded multiple times might have double quantization.
        # Simple heuristic: Check edge energy at 8-pixel intervals.
        
        # (Simplified for real-time)
        
        return noise_score, {"noise_std": noise_std}

    def check_watermark(self, frame):
        """
        Checks for frequency-domain watermarks (e.g. SynthID traces).
        """
        # 2D FFT
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20*np.log(np.abs(fshift)+1)
        
        # Look for high-energy peaks in mid-high frequencies that are NOT the center.
        # Watermarks often look like distinct stars/points in the FFT.
        
        # Placeholder logic:
        # Detect if max peak (excluding center) is abnormally high relative to mean.
        
        h, w = magnitude_spectrum.shape
        cy, cx = h//2, w//2
        
        # Mask center (DC component)
        magnitude_spectrum[cy-5:cy+5, cx-5:cx+5] = 0
        
        peak = np.max(magnitude_spectrum)
        mean = np.mean(magnitude_spectrum)
        
        # Ratio
        ratio = peak / (mean + 1e-6)
        
        # If ratio is very high (> 10), might be a periodic watermark or grid pattern
        if ratio > 15.0:
            return 0.0, "POSSIBLE WATERMARK" # Fake
        else:
            return 1.0, "CLEAN" # Real/Clean
