import sys
import os
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.audio_analyzer import AudioAnalyzer

def test_audio():
    print("Testing AudioAnalyzer...")
    analyzer = AudioAnalyzer()
    
    # Create a dummy audio file (sine wave)
    import soundfile as sf
    import tempfile
    
    sr = 16000
    t = np.linspace(0, 1, sr)
    y = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        temp_path = f.name
    
    sf.write(temp_path, y, sr)
    
    try:
        print(f"Analyzing dummy file at {temp_path}...")
        results = analyzer.analyze_audio(temp_path)
        print(f"Results: {results}")
    except Exception as e:
        print(f"Test Failed: {e}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    test_audio()
