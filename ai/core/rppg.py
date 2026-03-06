import numpy as np
from scipy import signal

class RPPGAnalyzer:
    def __init__(self, fps=30):
        self.fps = fps
        self.min_freq = 0.75 # 45 BPM
        self.max_freq = 3.0  # 180 BPM
        self.buffer_size = 300 # 10 seconds of analysis

    def extract_pos(self, rgb_signals):
        """
        Implements the Plane-Orthogonal-to-Skin (POS) algorithm.
        Source: Wang et al., "Algorithmic Principles of Remote PPG", IEEE TBME 2017.
        
        Args:
            rgb_signals: Numpy array shape (N, 3) containing R, G, B traces.
        """
        # Temporal normalization
        # Mean center and divide by mean (Standardize)
        mean_rgb = np.mean(rgb_signals, axis=0)
        # Avoid division by zero
        mean_rgb[mean_rgb == 0] = 1.0 
        normalized_rgb = rgb_signals / mean_rgb

        # Projection
        # S1 = G - B
        # S2 = G + B - 2R
        # Alpha tuned for skin reflection
        
        R = normalized_rgb[:, 0]
        G = normalized_rgb[:, 1]
        B = normalized_rgb[:, 2]
        
        X = G - B
        Y = G + B - 2*R
        
        # Alpha blending
        # Original paper uses sliding window, simplified here for batch
        # POS signal = X + alpha * Y
        # alpha = std(X) / std(Y)
        
        std_x = np.std(X)
        std_y = np.std(Y)
        
        if std_y == 0:
            alpha = 0
        else:
            alpha = std_x / std_y
            
        pos_signal = X + alpha * Y
        
        # Detrending
        detrended = signal.detrend(pos_signal)
        
        # Bandpass Filter
        b, a = signal.butter(
            3, 
            [self.min_freq / (0.5 * self.fps), self.max_freq / (0.5 * self.fps)], 
            btype='bandpass'
        )
        filtered = signal.filtfilt(b, a, detrended)
        
        return filtered

    def calculate_bpm(self, signal_data):
        """Calculates BPM from a filtered rPPG signal using FFT."""
        if len(signal_data) < self.fps * 2:
            return 0, 0.0 # Not enough data
            
        # Hamming Window
        windowed_signal = signal_data * np.hamming(len(signal_data))
        
        # FFT
        fft_res = np.fft.rfft(windowed_signal)
        freqs = np.fft.rfftfreq(len(windowed_signal), 1.0/self.fps)
        
        # Magnitude
        magnitude = np.abs(fft_res)
        
        # Filter range interest (45-180 BPM)
        interest_idx = np.where((freqs >= self.min_freq) & (freqs <= self.max_freq))
        
        if len(interest_idx[0]) == 0:
            return 0, 0.0
            
        interest_freqs = freqs[interest_idx]
        interest_mags = magnitude[interest_idx]
        
        # Peak Detection
        peak_idx = np.argmax(interest_mags)
        best_freq = interest_freqs[peak_idx]
        bpm = best_freq * 60.0
        
        # SNR (Signal-to-Noise Ratio) quality metric
        # Ratio of peak energy to total energy
        snr = interest_mags[peak_idx] / (np.sum(interest_mags) + 1e-6)
        
        return bpm, snr
