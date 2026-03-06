
import sys
import os

import sys
import os

# Add parent directory to sys.path so 'ai' is treated as a top-level package
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from PyQt6.QtWidgets import QApplication
from ai.ui.main_window import MainWindow

def main():
    print("Starting Veritas X v7.0 (Omni-Modal Edition)...")
    print("Loading Forensic Layers...")
    print("1. Visual Ensemble (EfficientNet/ViT)")
    print("2. Frequency & Physics (Spectral/Jerk)")
    print("3. Audio Analysis (Wav2Vec2/MFCC)")
    print("4. Temporal Identity (ArcFace)")
    
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    
    print("System Ready.")
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
