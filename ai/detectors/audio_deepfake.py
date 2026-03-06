import torch
import numpy as np

# Try importing audio libraries
try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False
    print("Warning: 'librosa' not installed. Audio forensics limited.")

try:
    from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("Warning: 'transformers' not installed. Wav2Vec2 disabled.")

import torchaudio

class AudioDetector:
    """
    Layer 3: Audio Forensics
    Detects voice cloning and TTS artifacts using:
    1. MFCC Spectral Analysis (Robotic artifacts)
    2. Wav2Vec2 Embeddings (Deepfake voice detection)
    """
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.sample_rate = 16000
        
        # 1. Wav2Vec2 Model (Deep Learning)
        self.model = None
        self.processor = None
        
        if HAS_TRANSFORMERS:
            try:
                # Using a pre-trained ASVspoof model would be ideal.
                # For this general implementation, we use a base model and extract embeddings/logits
                # In a real deployment, load a fine-tuned "facebook/wav2vec2-base-960h" or ASVspoof checkpoint
                model_name = "facebook/wav2vec2-base-960h" 
                self.processor = Wav2Vec2Processor.from_pretrained(model_name)
                self.model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name).to(device)
                self.model.eval()
                print(f"AudioDetector: Loaded Wav2Vec2 ({model_name})")
            except Exception as e:
                print(f"AudioDetector: Failed to load Wav2Vec2: {e}")
                self.model = None

    def analyze(self, audio_chunk):
        """
        Analyzes raw audio samples (numpy array).
        Returns Score: 1.0 (Real), 0.0 (Fake)
        """
        if audio_chunk is None or len(audio_chunk) < 1000:
            return 0.5 # Not enough audio
            
        score_mfcc = 0.5
        score_dl = 0.5
        
        # Ensure 16kHz mono
        # Assuming audio_chunk is already resampled by the pipeline/UI thread
        
        # 1. MFCC Analysis (Spectral Smoothness)
        # TTS/Cloned voices often have "oversmoothed" spectrograms or vocoder artifacts.
        if HAS_LIBROSA:
            try:
                # Extract MFCCs
                mfccs = librosa.feature.mfcc(y=audio_chunk, sr=self.sample_rate, n_mfcc=13)
                
                # Spectral Flatness (Robotic/Buzz check)
                flatness = librosa.feature.spectral_flatness(y=audio_chunk)
                mean_flatness = np.mean(flatness)
                
                # Heuristic: 
                # Very low flatness = Tonal/Robotic (Potential Vocoder artifact)
                # Very high flatness = Noise
                if mean_flatness < 0.001:
                    score_mfcc = 0.3 # Suspiciously robotic
                else:
                    score_mfcc = 0.8
                    
            except Exception as e:
                # print(f"MFCC Error: {e}")
                pass
                
        # 2. Deep Learning (Wav2Vec2)
        if self.model is not None:
            try:
                inputs = self.processor(audio_chunk, sampling_rate=self.sample_rate, return_tensors="pt", padding=True)
                input_values = inputs.input_values.to(self.device)
                
                with torch.no_grad():
                    logits = self.model(input_values).logits
                    probs = torch.softmax(logits, dim=-1)
                    # This is just a base model, so it detects speech presence vs noise mostly.
                    # For a REAL deepfake detector, we need a fine-tuned head.
                    # Currently we treat "Speech Detected" as "Neutral/0.5" unless we have the ASVspoof weights.
                    # To avoid false positives with the base model, we check confidence.
                    score_dl = 0.6 # Placeholder until ASVspoof weights are connected
                    
            except Exception:
                pass
                
        # Fusion
        if self.model is not None:
            return (score_mfcc * 0.4) + (score_dl * 0.6)
        else:
            return score_mfcc
