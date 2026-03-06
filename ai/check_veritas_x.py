
import sys
import os

# Add local directory to path to find veritas_x
sys.path.append(os.getcwd())

try:
    print("Checking Imports...")
    import PyQt6
    import torch
    import cv2
    import numpy
    import librosa
    import mediapipe
    import ultralytics
    print("External libs OK.")

    print("Checking Internal Modules...")
    from veritas_x.core.video_analyzer import VideoAnalyzer
    from veritas_x.core.audio_analyzer import AudioAnalyzer
    from veritas_x.core.image_analyzer import ImageAnalyzer
    from veritas_x.models.definitions import VeritasCNN
    from veritas_x.ui.main_window import MainWindow
    print("Internal modules OK.")
    
    print("Veritas X Environment Verified.")

except ImportError as e:
    print(f"IMPORT ERROR: {e}")
except Exception as e:
    print(f"ERROR: {e}")
