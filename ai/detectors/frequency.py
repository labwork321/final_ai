import cv2
import numpy as np

class FrequencyDetector:
    """
    Layer 2: Frequency Domain Forensics
    Detects spectral fingerprints of GANs (checkerboard artifacts) and Diffusion models (oversmoothing).
    Key methods: Azimuthal Integration (1D Power Spectrum) & Spectral Entropy.
    """
    def __init__(self, config):
        self.config = config
        
    def analyze(self, image):
        """
        Phase 2: Frequency Domain Forensics.
        Multi-Scale FFT analysis to catch artifacts at different resolutions.
        """
        # Multi-scale check
        h, w = image.shape[:2]
        scales = [1.0, 0.5, 0.25]
        scale_scores = []
        
        for s in scales:
            if s == 1.0:
                img_s = image
            else:
                img_s = cv2.resize(image, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)
            
            # Analyze this scale
            scale_scores.append(self._analyze_single_scale(img_s))
            
        # Weighted average instead of min() to avoid false positives on noisy low-res scales
        # Weights: Original (50%), 0.5x (30%), 0.25x (20%)
        final_score = (scale_scores[0] * 0.5) + (scale_scores[1] * 0.3) + (scale_scores[2] * 0.2)
        return final_score

    def _analyze_single_scale(self, image):
        """
        Analyzes frequency domain for synthetic fingerprints at a single scale.
        Returns a score: 1.0 (Real), 0.0 (Fake)
        """
        if image.size == 0: return 0.5
        
        # Preprocessing: Convert to Grayscale & Resize to power of 2 (e.g., 256 for FFT stability)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (256, 256))
        
        # 1. FFT Analysis
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-6)
        
        # 2. Spectral Features
        # A. Azimuthal Average (1D Power Spectrum)
        # GANs often have peaks in high frequencies not found in natural images.
        psd1d = self._azimuthalAverage(np.abs(fshift))
        
        # B. Spectral Entropy (Complexity)
        # Real images have complex noise. AI images are often "too clean" (low entropy) or "repetitive" (spikes).
        # B. Spectral Entropy (Complexity)
        # Real images have complex noise. AI images are often "too clean" (low entropy) or "repetitive" (spikes).
        # Use Power Spectrum (mag^2) for entropy, not log-mag which can be negative
        power_spectrum = np.abs(fshift) ** 2
        entropy = self._calculate_entropy(power_spectrum)
        
        # C. Checkerboard Artifacts (Periodic Noise)
        # Look for bright spots in the spectrum that aren't the center (DC)
        is_checkerboard = self._detect_checkerboard(magnitude_spectrum)
        
        # 3. Physics: Blur Consistency (DoF)
        # Real cameras have depth of field. AI often has "uniform blur".
        score_physics = self._analyze_physics(gray)
        
        # 4. Scoring Logic (Calib v7.0)
        score_freq = 0.5
        
        # Check 1: Deepfake/GAN Fingerprint (High freq peaks)
        # We normalize PSD and look for spikes at the tail
        tail_energy = np.mean(psd1d[-50:]) # Highest frequencies
        total_energy = np.mean(psd1d)
        ratio = tail_energy / (total_energy + 1e-6)
        
        if is_checkerboard:
            # Definitive GAN artifact
            score_freq = 0.05 
        elif ratio > 0.04: 
            # High frequency "Spikes"
            score_freq = 0.25
        elif ratio < 0.0003:
            # Too smooth (AI-like)
            score_freq = 0.4
        elif ratio < 0.001:
            score_freq = 0.6
        else:
            # Natural decay
            score_freq = 0.85
            
        # Entropy check (Complexity)
        if entropy < 3.0: 
             score_freq = min(score_freq, 0.35) 
        elif entropy < 4.0:
             score_freq = min(score_freq, 0.7)

        # Weighted Fusion of Freq + Physics
        return (score_freq * 0.7) + (score_physics * 0.3)

    def _azimuthalAverage(self, image, center=None):
        """
        Calculate the azimuthally averaged radial profile.
        image - The 2D image
        center - The [x,y] pixel coordinates used as the center. The default is 
             None, which then uses the center of the image (including 
             fractional pixels).
        """
        # Calculate the indices from the image
        y, x = np.indices(image.shape)
        if not center:
            center = np.array([(x.max()-x.min())/2.0, (y.max()-y.min())/2.0])
        r = np.hypot(x - center[0], y - center[1])
        
        # Get sorted radii
        ind = np.argsort(r.flat)
        r_sorted = r.flat[ind]
        i_sorted = image.flat[ind]
        
        # Get the integer part of the radii (binning)
        r_int = r_sorted.astype(int)
        
        # Find all pixels that fall within each radial bin.
        deltar = r_int[1:] - r_int[:-1]  # Assume all radii represented
        rind = np.where(deltar)[0]       # location of changed radius
        nr = rind[1:] - rind[:-1]        # number of pixels in radius bin
        
        # Cumulative sum to figure out sums for each radius bin
        csim = np.cumsum(i_sorted, dtype=float)
        tbin = csim[rind[1:]] - csim[rind[:-1]]
        
        radial_profile = tbin / nr
        return radial_profile

    def _calculate_entropy(self, magnitude_spectrum):
        """ Calculates Spectral Entropy """
        # 2. Entropy Analysis (Oversmoothing detection)
        # Add epsilon to prevent log(0)
        psd_norm = magnitude_spectrum / (np.sum(magnitude_spectrum) + 1e-9)
        entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-9))
        return entropy

    def _detect_checkerboard(self, spectrum):
        """ 
        Detects periodic artifacts (bright spots in FFT).
        GANs often leave grid-like artifacts which show up as stars/crosses in FFT.
        """
        h, w = spectrum.shape
        cy, cx = h//2, w//2
        
        # Mask out the center (DC component and low freq info)
        y, x = np.ogrid[:h, :w]
        mask = (x - cx)**2 + (y - cy)**2 >= (20)**2 # Ignore central 20px radius
        
        masked_spectrum = spectrum * mask
        
        # Find peaks
        peak_val = np.max(masked_spectrum)
        mean_val = np.mean(masked_spectrum[mask])
        
        # If peak is drastically higher than mean background noise -> Artifact
        # Balanced calibration (v11.0: Definitve)
        # 20-sigma ensures no false positives from natural texture/noise
        if peak_val > (mean_val * 20.0): 
            return True
        return False

    def _analyze_physics(self, gray):
        # 1. Depth of Field / Sharpness Check
        var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if var < 50:
            return 0.4 # Soft/Blurry (Webcam or AI)
        return 0.8

