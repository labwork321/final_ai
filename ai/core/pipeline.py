import yaml
import torch
import numpy as np
import cv2
from collections import deque

# Import Detectors (Lazy loading to avoid circular deps or heavy inits)
from ..detectors.visual import VisualDetector
from ..detectors.physio import PhysioDetector
from ..detectors.biomech import BiomechDetector
from ..detectors.frequency import FrequencyDetector
from ..detectors.audio import AudioDetector
from ..detectors.anatomy import AnatomyDetector
from ..detectors.temporal import TemporalDetector
from ..detectors.resemble_detect import ResembleDetector
from .fusion import FusionEngine

class MultiModalPipeline:
    def __init__(self, config_path=None):
        print("Initializing Veritas X v5.0 Multi-Modal Pipeline...")
        
        # Resolve Correct Config Path
        if config_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(base_dir, "config.yaml")
            
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except Exception as e:
            print(f"Config Error: {e}. Using defaults.")
            self.config = {"modules": {"visual": {"enabled": True}}, "fusion": {}}

        self.device = torch.device("cuda" if torch.cuda.is_available() and self.config.get("system", {}).get("gpu_enabled", True) else "cpu")
        print(f"Pipeline Device: {self.device}")

        # Initialize Detectors
        self.detectors = {}
        
        # 1. Visual
        if self.config["modules"].get("visual", {}).get("enabled", True):
            self.detectors["visual"] = VisualDetector(self.config["modules"]["visual"], self.device)
            
        # 2. Physio
        if self.config["modules"].get("physio", {}).get("enabled", True):
            self.detectors["physio"] = PhysioDetector(self.config["modules"]["physio"])
            
        # 3. Biomech
        if self.config["modules"].get("biomech", {}).get("enabled", True):
            self.detectors["biomech"] = BiomechDetector(self.config["modules"]["biomech"])
            
        # 4. Frequency
        if self.config["modules"].get("frequency", {}).get("enabled", True):
            self.detectors["frequency"] = FrequencyDetector(self.config["modules"]["frequency"])
            
        # 5. Audio
        if self.config["modules"].get("audio", {}).get("enabled", True):
            self.detectors["audio"] = AudioDetector(self.config["modules"]["audio"], self.device)

        # 6. Anatomy (v6.0)
        if self.config["modules"].get("anatomy", {}).get("enabled", True):
            self.detectors["anatomy"] = AnatomyDetector(self.config["modules"]["anatomy"])

        # 7. Temporal (v7.0)
        if self.config["modules"].get("temporal", {}).get("enabled", True):
            self.detectors["temporal"] = TemporalDetector(self.config["modules"]["temporal"], self.device)

        # 8. Resemble AI (v8.0)
        if self.config["modules"].get("resemble_ai", {}).get("enabled", False):
            self.detectors["resemble_ai"] = ResembleDetector(self.config["modules"]["resemble_ai"])

        # Fusion Engine
        self.fusion = FusionEngine(self.config.get("fusion", {}))
        
        # State
        self.tracks = {}
        self.next_id = 1
        
    def process_frame(self, frame, audio_chunk=None):
        """
        Main processing loop.
        Args:
            frame: BGR video frame
            audio_chunk: Raw audio samples (optional)
        """
        # 1. Face & Person Detection
        # We delegate this to the detectors or a shared utility? 
        # For efficiency, we detect ONCE here and pass crops to detectors.
        
        # Using VisualDetector's internal YOLO for now to keep it modular,
        # or better: VisualDetector returns faces, Biomech returns bodies.
        
        # Let's say VisualDetector handles Face Detection + Classification
        faces = self.detectors["visual"].detect_faces(frame) 
        
        results = {}
        
        for face_id, face_data in faces.items():
            bbox = face_data["bbox"]
            landmarks = face_data["landmarks"]
            aligned_face = face_data["aligned"]
            
            # --- Layer 1: Visual ---
            visual_score = self.detectors["visual"].analyze(aligned_face)
            
            # --- Layer 2: Physio ---
            # Needs raw face crop (not aligned)
            x1, y1, x2, y2 = bbox
            raw_face = frame[y1:y2, x1:x2]
            physio_score, bpm = self.detectors["physio"].update(face_id, raw_face)
            
            # --- Layer 3: Biomech ---
            # Biomech handles full frame usually (Pose), but can link to face_id via overlap
            # For now, we assume 1 main person or simply pass full frame
            biomech_score = self.detectors["biomech"].analyze(frame, bbox)
            
            # --- Layer 4: Frequency ---
            # Analyzes raw face for artifacts
            freq_score = self.detectors["frequency"].analyze(raw_face)
            
            # --- Layer 5: Audio ---
            # Audio is global, not per-face usually (unless speaker diarization)
            audio_score = 0.5
            if audio_chunk is not None:
                audio_score = self.detectors["audio"].analyze(audio_chunk)

            # --- Layer 6: Anatomy (v6.0) ---
            # Checks hands temporal stability and face micro-geometry
            anatomy_score = 0.5
            if "anatomy" in self.detectors:
                anatomy_score = self.detectors["anatomy"].analyze(frame)
            
            # --- Layer 7: Temporal Identity (v7.0) ---
            temporal_score = 0.5
            if "temporal" in self.detectors:
                temporal_score = self.detectors["temporal"].analyze(raw_face, face_id)
            
            # --- Layer 8: Resemble AI (Cloud) ---
            resemble_score = 0.5
            if "resemble_ai" in self.detectors:
                # Assuming external URL is available in face_data if we are processing a stream with cloud fallback
                media_url = face_data.get("media_url")
                if media_url:
                    resemble_score = self.detectors["resemble_ai"].analyze(media_url)

            # --- Layer 9: Fusion ---
            signals = {
                "visual": visual_score,
                "physio": physio_score,
                "biomech": biomech_score,
                "frequency": freq_score,
                "audio": audio_score,
                "anatomy": anatomy_score,
                "temporal": temporal_score,
                "resemble_ai": resemble_score
            }
            
            final_score, label, breakdown = self.fusion.fuse(face_id, signals)
            
            results[face_id] = {
                "bbox": bbox,
                "score": final_score,
                "label": label,
                "breakdown": breakdown,
                "bpm": bpm
            }

            # Update Tracks for Reporting/Export
            if face_id not in self.tracks:
                self.tracks[face_id] = {"frames": [], "scores": [], "breakdown": [], "bpm": []}
            
            self.tracks[face_id]["frames"].append(len(self.tracks[face_id]["frames"]))
            self.tracks[face_id]["scores"].append(final_score)
            self.tracks[face_id]["breakdown"].append(breakdown)
            self.tracks[face_id]["bpm"].append(bpm)
            
        return results
