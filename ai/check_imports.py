
try:
    import cv2
    import numpy
    import scipy
    import sklearn
    import yt_dlp
    import mediapipe
    import ultralytics
    import librosa
    import soundfile
    import PIL
    import tkinter
    print("All imports successful!")
except ImportError as e:
    print(f"Import failed: {e}")
except Exception as e:
    print(f"An error occurred: {e}")
