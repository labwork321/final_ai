
import sys
import cv2
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QFrame, QFileDialog, QProgressBar, QTabWidget)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
import pyqtgraph as pg

from .styles import DARK_THEME
from ai.core.video_analyzer import VideoAnalyzer
from ai.core.audio_analyzer import AudioAnalyzer
from ai.core.image_analyzer import ImageAnalyzer
from ai.utils.enhancer import ImageEnhancer

# v5.0 Pipeline
from ai.core.pipeline import MultiModalPipeline

class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    dashboard_update_signal = pyqtSignal(dict) # To update UI with stats

    def __init__(self, source):
        super().__init__()
        self.source = source
        self._run_flag = True
        self.pipeline = None 

    def run(self):
        # Initialize Pipeline in Background Thread
        if self.pipeline is None:
            print("Initializing Pipeline in background...")
            from ai.core.pipeline import MultiModalPipeline
            self.pipeline = MultiModalPipeline()
            
        cap = cv2.VideoCapture(self.source)
        
        while self._run_flag:
            ret, frame = cap.read()
            if not ret: break
            
            # Process Frame (v5.0)
            # The pipeline returns {face_id: {score, label, breakdown, bbox}}
            results = self.pipeline.process_frame(frame)
            
            # For Dashboard, we just pick the first/main face for now
            # In a multi-face UI, we'd loop.
            dashboard_data = {}
            
            for fid, data in results.items():
                x1, y1, x2, y2 = data["bbox"]
                
                # Draw Box
                color = (0, 255, 0) if data["score"] > 0.5 else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame,f"{data['label']} {data['score']:.2f}", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                
                # Prepare dashboard data (taking the first detected face as 'main')
                if not dashboard_data:
                    dashboard_data = {
                        "prob_real": data["score"],
                        "label": data["label"],
                        "breakdown": data["breakdown"]
                    }
                    # Debugging False Positives
                    print(f"Frame {int(cap.get(cv2.CAP_PROP_POS_FRAMES))}: {data['label']} ({data['score']:.2f}) | {data['breakdown']}")

            # Emit
            self.change_pixmap_signal.emit(frame)
            if dashboard_data:
                self.dashboard_update_signal.emit(dashboard_data)
                
        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Veritas X - Omni-Modal Authenticity Intelligence")
        self.resize(1200, 800)
        self.setStyleSheet(DARK_THEME) # Apply Dark Theme
        
        self.video_thread = None
        self.image_results = None
        self.audio_results = None
        self.current_image_path = None # Track for enhancement
        self.current_tracks = {}

        # Main Layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # === LEFT PANEL (Controls & Feed) ===
        left_panel = QFrame()
        left_panel.setObjectName("Panel")
        left_layout = QVBoxLayout(left_panel)
        
        # Header
        header = QLabel("Veritas X Intelligence")
        header.setObjectName("Header")
        left_layout.addWidget(header)
        
        # Mode Selection Tabs
        self.tabs = QTabWidget()
        self.tab_video = QWidget()
        self.tab_audio = QWidget()
        self.tab_image = QWidget()
        
        self.tabs.addTab(self.tab_video, "Video")
        self.tabs.addTab(self.tab_audio, "Audio")
        self.tabs.addTab(self.tab_image, "Image")
        left_layout.addWidget(self.tabs)
        
        # Video Tab Layout
        video_layout = QVBoxLayout(self.tab_video)
        
        # Video Feed
        self.feed_label = QLabel("No Video Source")
        self.feed_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.feed_label.setStyleSheet("background-color: black; border-radius: 5px;")
        self.feed_label.setMinimumSize(640, 480)
        video_layout.addWidget(self.feed_label)
        
        # Controls
        controls_layout = QHBoxLayout()
        btn_load_video = QPushButton("Load Video")
        btn_load_video.clicked.connect(self.load_video)
        btn_live = QPushButton("Live Camera")
        btn_live.clicked.connect(self.start_live)
        
        controls_layout.addWidget(btn_load_video)
        
        btn_url = QPushButton("Load URL")
        btn_url.clicked.connect(self.load_url)
        controls_layout.addWidget(btn_url)
        
        controls_layout.addWidget(btn_live)
        
        self.status_label = QLabel("Ready") # Status Label
        controls_layout.addWidget(self.status_label)
        
        btn_report = QPushButton("Export Report")
        btn_report.clicked.connect(self.export_report)
        controls_layout.addWidget(btn_report)
        
        video_layout.addLayout(controls_layout)

        # Audio/Image Tab Placeholders (Simple buttons for now)
        audio_layout = QVBoxLayout(self.tab_audio)
        btn_audio = QPushButton("Analyze Audio File")
        btn_audio.clicked.connect(self.analyze_audio)
        self.audio_result_label = QLabel("Waiting...")
        audio_layout.addWidget(btn_audio)
        audio_layout.addWidget(self.audio_result_label)
        audio_layout.addStretch()
        
        image_layout = QVBoxLayout(self.tab_image)
        
        self.image_display_label = QLabel("No Image Loaded")
        self.image_display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_display_label.setStyleSheet("background-color: black; border-radius: 5px;")
        self.image_display_label.setMinimumSize(640, 480)
        image_layout.addWidget(self.image_display_label)
        
        img_controls_layout = QHBoxLayout()
        btn_image = QPushButton("Analyze Image File")
        btn_image.clicked.connect(self.analyze_image)
        img_controls_layout.addWidget(btn_image)
        
        self.image_status_label = QLabel("Ready")
        img_controls_layout.addWidget(self.image_status_label)
        
        btn_img_report = QPushButton("Export Report")
        btn_img_report.clicked.connect(self.export_report)
        img_controls_layout.addWidget(btn_img_report)
        
        btn_enhance = QPushButton("AI HD Enhance")
        btn_enhance.clicked.connect(self.enhance_current_image)
        img_controls_layout.addWidget(btn_enhance)
        
        image_layout.addLayout(img_controls_layout)
        
        self.image_result_label = QLabel("")
        self.image_result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_result_label.setStyleSheet("font-size: 16px; margin-top: 10px;")
        image_layout.addWidget(self.image_result_label)
        
        image_layout.addStretch()

        main_layout.addWidget(left_panel, stretch=2)

        # === RIGHT PANEL (Dashboard) ===
        right_panel = QFrame()
        right_panel.setObjectName("Panel")
        right_layout = QVBoxLayout(right_panel)
        
        right_layout.addWidget(QLabel("Real-Time Analytics", objectName="Header"))
        
        # Probability Gauge (Progress Bar)
        right_layout.addWidget(QLabel("Authenticity Probability", objectName="SubHeader"))
        self.prob_bar = QProgressBar()
        self.prob_bar.setRange(0, 100)
        self.prob_bar.setValue(50)
        right_layout.addWidget(self.prob_bar)
        
        # Verdict Label
        self.verdict_label = QLabel("UNCERTAIN")
        self.verdict_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.verdict_label.setObjectName("VerdictAuthentic") # Default
        right_layout.addWidget(self.verdict_label)
        
        # Graph (BPM)
        right_layout.addWidget(QLabel("Physiological Signal (rPPG)", objectName="SubHeader"))
        self.graph_widget = pg.PlotWidget()
        self.graph_widget.setBackground('#1e1e1e')
        self.graph_widget.showGrid(x=True, y=True)
        right_layout.addWidget(self.graph_widget)
        self.bpm_curve = self.graph_widget.plot(pen='g')
        self.bpm_data = [0] * 100
        
        # Meta Info
        meta = QLabel("Model: Veritas CNN v2.3\nDevice: NVIDIA CUDA (Simulated)\nDataset: FaceForensics++")
        meta.setObjectName("SubHeader")
        right_layout.addWidget(meta)
        
        right_layout.addStretch()
        main_layout.addWidget(right_panel, stretch=1)


    def load_video(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Video Files (*.mp4 *.avi)")
        if fname:
            self.start_video(fname)

    def load_url(self):
        from PyQt6.QtWidgets import QInputDialog
        url, ok = QInputDialog.getText(self, "Load URL", "Enter YouTube/Video URL:")
        if ok and url:
            self.status_label.setText("Downloading URL...")
            self.download_thread = DownloadThread(url)
            self.download_thread.finished.connect(self.on_download_complete)
            self.download_thread.start()

    def on_download_complete(self, path):
        if path:
            self.status_label.setText("Download Complete.")
            self.start_video(path)
        else:
            self.status_label.setText("Download Failed.")

    def start_live(self):
        self.start_video(0)

    def export_report(self):
        # Collect data from video, audio, or image
        tracks = self.current_tracks
        if self.video_thread and self.video_thread.pipeline:
            tracks = self.video_thread.pipeline.tracks
        
        from ..utils.report_generator import ReportGenerator
        gen = ReportGenerator()
        
        # Pass image and audio results if available
        json_path, html_path = gen.generate_report(
            tracks=tracks, 
            audio_res=self.audio_results, 
            image_res=self.image_results
        )
        
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.information(self, "Report Generated", f"Verification Report Exported:\n{html_path}")

    def start_video(self, source):
        if self.video_thread:
            self.video_thread.stop()
        
        self.current_tracks = {} # Reset tracks for new session
        self.video_thread = VideoThread(source)
        self.video_thread.change_pixmap_signal.connect(self.update_image)
        self.video_thread.dashboard_update_signal.connect(self.update_dashboard)
        self.video_thread.start()
        self.scan_line = 0 # Animation State

    def update_image(self, cv_img):
        # Draw Animation (Scanner Line)
        h, w, ch = cv_img.shape
        self.scan_line = (self.scan_line + 5) % h
        
        # Overlay standard CV2 drawing for speed
        cv2.line(cv_img, (0, self.scan_line), (w, self.scan_line), (0, 255, 255), 2)
        
        # Add "Scanning..." text with opacity
        overlay = cv_img.copy()
        cv2.rectangle(overlay, (10, h-40), (200, h-10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, cv_img, 0.5, 0, cv_img)
        cv2.putText(cv_img, "SYSTEM ACTIVE | SCANNING", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        qt_img = self.convert_cv_qt(cv_img)
        self.feed_label.setPixmap(qt_img)

    def convert_cv_qt(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        p = convert_to_Qt_format.scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio)
        return QPixmap.fromImage(p)

    def update_dashboard(self, data):
        # Update Prob
        prob = data.get("prob_real", 0.5)
        self.prob_bar.setValue(int(prob * 100))
        
        label = data.get("label", "UNCERTAIN")
        
        # Color Coding
        if prob > 0.65:
            self.prob_bar.setStyleSheet("QProgressBar::chunk { background-color: #2ecc71; }")
            self.verdict_label.setObjectName("VerdictAuthentic")
        elif prob < 0.35:
            self.prob_bar.setStyleSheet("QProgressBar::chunk { background-color: #c0392b; }")
            self.verdict_label.setObjectName("VerdictFake")
        else:
            self.prob_bar.setStyleSheet("QProgressBar::chunk { background-color: #f39c12; }")
            self.verdict_label.setObjectName("VerdictUncertain")

        self.verdict_label.setText(label)
        
        # Force Style Update
        self.verdict_label.style().unpolish(self.verdict_label)
        self.verdict_label.style().polish(self.verdict_label)

        # Update Tooltip with 7-Layer Breakdown
        bd = data.get("breakdown", {})
        tooltip = "<b>Veritas X v5.0 Forensic Fusion:</b><br>"
        for k, v in bd.items():
            if v is not None:
                tooltip += f"{k.capitalize()}: {v:.2f}<br>"
            else:
                tooltip += f"{k.capitalize()}: N/A<br>"
        
        self.verdict_label.setToolTip(tooltip)
        
        # Update BPM Graph
        bpm = data.get("bpm", 0)
        self.bpm_data.append(bpm)
        if len(self.bpm_data) > 100:
            self.bpm_data.pop(0)
        
        self.bpm_curve.setData(self.bpm_data)

    def analyze_audio(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Open Audio", "", "Audio Files (*.wav *.mp3)")
        if fname:
            analyzer = AudioAnalyzer()
            res = analyzer.analyze_audio(fname)
            self.audio_results = res
            self.audio_result_label.setText(f"Verdict: {res.get('verdict')}\nConf: {res.get('confidence'):.2f}")
            
            # Update Dashboard for Audio
            prob_real = res.get('confidence') if res.get('verdict') == "NATURAL" else 1.0 - res.get('confidence')
            dashboard_data = {
                "prob_real": prob_real,
                "label": f"AUDIO {res.get('verdict')}",
                "breakdown": {"Spectral": prob_real}
            }
            
            # Add to tracks for reporting
            tid = f"Audio_{int(time.time())}"
            self.current_tracks[tid] = {
                "scores": [prob_real],
                "breakdown": [{"Spectral": prob_real}],
                "bpm": [0],
                "verdict": res.get('verdict')
            }
            
            self.update_dashboard(dashboard_data)
            QApplication.processEvents()

    def analyze_image(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Image Files (*.jpg *.jpeg *.png *.bmp *.webp);;All Files (*)")
        if fname:
            self.current_image_path = fname # Save for enhancer
            self.image_status_label.setText("Analyzing Image...")
            self.image_result_label.setText("")
            QApplication.processEvents() # Force UI update to show status
            
            # Display image on UI
            pixmap = QPixmap(fname)
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(self.image_display_label.width(), self.image_display_label.height(), Qt.AspectRatioMode.KeepAspectRatio)
                self.image_display_label.setPixmap(scaled_pixmap)
            
            # Use cached analyzer if available to prevent reloading models
            if not hasattr(self, 'image_analyzer_instance') or self.image_analyzer_instance is None:
                self.image_status_label.setText("Loading AI Models (first time)...")
                QApplication.processEvents()
                self.image_analyzer_instance = ImageAnalyzer()
            
            self.image_status_label.setText("Running AI Analysis...")
            QApplication.processEvents()
            
            res = self.image_analyzer_instance.analyze_image(fname)
            self.image_results = res
            
            if "error" in res:
                self.image_result_label.setText(f"Error: {res['error']}")
                self.image_result_label.setStyleSheet("font-size: 16px; color: #e74c3c; font-weight: bold;")
                self.image_status_label.setText("Analysis Failed.")
            else:
                verdict = res.get('verdict', 'UNKNOWN')
                conf = res.get('confidence', 0.0)
                ela = res.get('ela_metric', 0.0)
                
                color = "#2ecc71" if verdict == "AUTHENTIC" else "#e74c3c"
                self.image_result_label.setText(f"Verdict: {verdict} | Confidence: {conf*100:.1f}% | ELA Metric: {ela:.2f}")
                self.image_result_label.setStyleSheet(f"font-size: 16px; color: {color}; font-weight: bold;")
                self.image_status_label.setText("Analysis Complete.")
                
                # Push results to the main dashboard panel for unified consistency
                prob_real = conf if verdict == "AUTHENTIC" else 1.0 - conf
                dashboard_data = {
                    "prob_real": prob_real,
                    "label": verdict,
                    "breakdown": res.get("breakdown", {})
                }
                
                # Add to tracks for reporting (SAME AS VIDEO)
                tid = f"Image_{int(time.time())}"
                self.current_tracks[tid] = {
                    "scores": [prob_real],
                    "breakdown": [res.get("breakdown", {})],
                    "bpm": [0],
                    "verdict": verdict
                }
                
                self.update_dashboard(dashboard_data)
                QApplication.processEvents() # Force final UI repaint

    def enhance_current_image(self):
        if not hasattr(self, 'current_image_path') or not self.current_image_path:
             from PyQt6.QtWidgets import QMessageBox
             QMessageBox.warning(self, "No Image", "Please load an image first before enhancing.")
             return
             
        self.image_status_label.setText("Applying AI Super-Resolution...")
        QApplication.processEvents()
        
        try:
            # 1. Load Original
            img = cv2.imread(self.current_image_path)
            
            # 2. AI Enhance
            enhancer = ImageEnhancer()
            enhanced_img = enhancer.super_res_upscale(img, factor=2)
            
            # 3. Save Temporarily for display
            temp_path = "enhanced_view.jpg"
            cv2.imwrite(temp_path, enhanced_img)
            
            # 4. Display on UI
            pixmap = QPixmap(temp_path)
            scaled_pixmap = pixmap.scaled(self.image_display_label.width(), self.image_display_label.height(), 
                                         Qt.AspectRatioMode.KeepAspectRatio)
            self.image_display_label.setPixmap(scaled_pixmap)
            
            self.image_status_label.setText("AI Enhanced | Resolution Increased (2x)")
            
        except Exception as e:
            self.image_status_label.setText(f"Enhancement Error: {e}")

    def closeEvent(self, event):
        if self.video_thread:
            self.video_thread.stop()
        event.accept()

import time

class DownloadThread(QThread):
    finished = pyqtSignal(str)

    def __init__(self, url):
        super().__init__()
        self.url = url

    def run(self):
        import yt_dlp
        ydl_opts = {'format': 'best[ext=mp4]', 'outtmpl': 'temp_stream.mp4', 'quiet': True}
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([self.url])
            self.finished.emit("temp_stream.mp4")
        except Exception as e:
            print(f"Download Error: {e}")
            self.finished.emit("")

