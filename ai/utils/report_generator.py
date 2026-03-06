import json
import os
import time
import base64
import io
from datetime import datetime
import matplotlib.pyplot as plt

class ReportGenerator:
    def __init__(self, output_dir="reports"):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def generate_report(self, tracks, audio_res=None, image_res=None):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. Structure Data
        report_data = {
            "system": "Veritas X",
            "version": "7.0.0 (Omni-Modal)",
            "timestamp": str(datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            "metadata": {
                "gpu_accelerated": True,
                "model": "VisualEnsemble + Physio + Biomech + Frequency",
            },
            "subjects": {},
            "audio_analysis": audio_res,
            "image_analysis": image_res
        }
        
        # Process Video Tracks
        for tid, data in tracks.items():
            # Data Buffers
            scores = list(data.get("scores", [0.5]))
            bpms = list(data.get("bpm", [0]))
            
            # --- Plot 1: Authenticity History ---
            plt.figure(figsize=(8, 3))
            plt.plot(scores, color='#3498db', linewidth=2, label="Authenticity")
            plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
            plt.fill_between(range(len(scores)), scores, alpha=0.1, color='#3498db')
            plt.title(f"Authenticity Confidence over Time (ID {tid})")
            plt.ylim(0, 1)
            plt.ylabel("Probability (Real)")
            plt.xlabel("Frames")
            plt.legend()
            plt.grid(True, alpha=0.2)
            plt.tight_layout()
            
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100)
            buf.seek(0)
            auth_plot = base64.b64encode(buf.read()).decode('utf-8')
            plt.close()
            
            # --- Plot 2: BPM History ---
            valid_bpms = [b for b in bpms if b > 40] # Filter 0s
            if not valid_bpms: valid_bpms = [0]
            
            plt.figure(figsize=(8, 3))
            plt.plot(bpms, color='#e74c3c', linewidth=2, label="Heart Rate (BPM)")
            plt.title(f"Physiological Analysis (rPPG) (ID {tid})")
            plt.ylabel("BPM")
            plt.xlabel("Frames")
            plt.grid(True, alpha=0.2)
            plt.tight_layout()
            
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100)
            buf.seek(0)
            bpm_plot = base64.b64encode(buf.read()).decode('utf-8')
            plt.close()

            # --- Plot 3: Forensic Breakdown (Bar Chart) ---
            last_breakdown = data.get("breakdown", [{}])[-1] if data.get("breakdown") else {}
            if last_breakdown:
                keys = list(last_breakdown.keys())
                vals = [last_breakdown[k] if last_breakdown[k] is not None else 0 for k in keys]
                
                plt.figure(figsize=(6, 4))
                colors = ['#2ecc71' if v > 0.5 else '#e74c3c' for v in vals]
                plt.barh(keys, vals, color=colors)
                plt.xlim(0, 1)
                plt.title("Multi-Modal Forensic Breakdown")
                plt.xlabel("Authenticity Score")
                plt.grid(axis='x', alpha=0.3)
                plt.tight_layout()
                
                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=100)
                buf.seek(0)
                breakdown_plot = base64.b64encode(buf.read()).decode('utf-8')
                plt.close()
            else:
                breakdown_plot = ""

            # Verify Final Status
            final_prob = scores[-1]
            avg_bpm = sum(valid_bpms) / len(valid_bpms) if valid_bpms else 0
            
            verdict = "UNCERTAIN"
            if final_prob > 0.65: verdict = "AUTHENTIC"
            elif final_prob < 0.35: verdict = "SYNTHETIC"
            
            report_data["subjects"][tid] = {
                "verdict": verdict,
                "probability_real": final_prob,
                "avg_bpm": avg_bpm,
                "breakdown": last_breakdown,
                "plots": {
                    "auth": auth_plot,
                    "bpm": bpm_plot,
                    "breakdown": breakdown_plot
                }
            }
            
        # 2. Save JSON
        json_path = os.path.join(self.output_dir, f"veritas_report_{timestamp}.json")
        with open(json_path, "w") as f:
            json.dump(report_data, f, indent=4)
            
        # 3. Save HTML
        html_path = os.path.join(self.output_dir, f"veritas_report_{timestamp}.html")
        self._save_html(report_data, html_path)
        
        return json_path, html_path

    def _save_html(self, data, path):
        css = """
        body { font-family: 'Segoe UI', Roboto, Helvetica, sans-serif; background: #f0f2f5; color: #1c1e21; margin: 0; padding: 20px; }
        .container { max-width: 1100px; margin: 0 auto; background: white; box-shadow: 0 4px 12px rgba(0,0,0,0.1); border-radius: 12px; overflow: hidden; }
        .header { text-align: center; padding: 40px; color: white; }
        .header.auth { background: linear-gradient(135deg, #2ecc71, #27ae60); }
        .header.fake { background: linear-gradient(135deg, #e74c3c, #c0392b); }
        .header.uncertain { background: linear-gradient(135deg, #f39c12, #d35400); }
        
        h1 { margin: 0; font-size: 3.5rem; letter-spacing: 2px; text-transform: uppercase; }
        .global-score { font-size: 1.5rem; margin-top: 10px; opacity: 0.9; }
        
        .content { padding: 40px; }
        .meta-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-bottom: 40px; }
        .meta-box { background: #f8f9fa; padding: 15px; border-radius: 8px; border-left: 4px solid #3498db; }
        .meta-label { font-size: 0.85rem; color: #7f8c8d; text-transform: uppercase; letter-spacing: 1px; }
        .meta-value { font-size: 1.1rem; font-weight: 600; color: #2c3e50; margin-top: 5px; }
        
        .subject-card { border: 1px solid #e1e4e8; border-radius: 10px; padding: 25px; margin-bottom: 30px; background: white; }
        .subject-header { display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #f0f2f5; padding-bottom: 15px; margin-bottom: 20px; }
        .subject-title { font-size: 1.4rem; font-weight: bold; color: #34495e; }
        .verdict-badge { padding: 5px 15px; border-radius: 20px; font-weight: bold; color: white; font-size: 0.9rem; }
        
        .plot-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }
        .full-width { grid-column: 1 / -1; }
        img { width: 100%; border-radius: 8px; border: 1px solid #eee; }
        
        .breakdown-table { width: 100%; border-collapse: collapse; margin-top: 20px; }
        .breakdown-table th { text-align: left; padding: 10px; background: #f8f9fa; border-bottom: 2px solid #e1e4e8; }
        .breakdown-table td { padding: 10px; border-bottom: 1px solid #eee; }
        .score-bar { height: 8px; border-radius: 4px; background: #e0e0e0; overflow: hidden; width: 100px; display: inline-block; vertical-align: middle; margin-right: 10px; }
        .score-fill { height: 100%; }
        """
        
        # Calculate Global Verdict
        verdict = "AUTHENTIC"
        avg_score = 0.0
        scores = []
        for s in data['subjects'].values():
            if s['verdict'] == "SYNTHETIC": verdict = "SYNTHETIC"
            elif s['verdict'] == "UNCERTAIN" and verdict != "SYNTHETIC": verdict = "UNCERTAIN"
            scores.append(s['probability_real'])
            
        if scores: avg_score = sum(scores) / len(scores)
        
        header_cls = "auth"
        if verdict == "SYNTHETIC": header_cls = "fake"
        elif verdict == "UNCERTAIN": header_cls = "uncertain"

        html = f"""
        <html>
        <head><style>{css}</style></head>
        <body>
            <div class="container">
                <div class="header {header_cls}">
                    <h1>{verdict}</h1>
                    <div class="global-score">Global Authenticity Confidence: {avg_score*100:.1f}%</div>
                </div>
                
                <div class="content">
                    <div class="meta-grid">
                        <div class="meta-box">
                            <div class="meta-label">Generated On</div>
                            <div class="meta-value">{data['timestamp']}</div>
                        </div>
                        <div class="meta-box">
                            <div class="meta-label">System Version</div>
                            <div class="meta-value">{data['version']}</div>
                        </div>
                        <div class="meta-box">
                            <div class="meta-label">Subjects Analyzed</div>
                            <div class="meta-value">{len(data['subjects'])}</div>
                        </div>
                        <div class="meta-box">
                            <div class="meta-label">Processing Mode</div>
                            <div class="meta-value">GPU Accelerated</div>
                        </div>
                    </div>
        """
        
        for tid, sub in data['subjects'].items():
            badge_col = "#2ecc71"
            if sub['verdict'] == "SYNTHETIC" or sub['verdict'] == "FAKE": badge_col = "#e74c3c"
            elif sub['verdict'] == "UNCERTAIN": badge_col = "#f39c12"
            
            html += f"""
            <div class="subject-card">
                <div class="subject-header">
                    <div class="subject-title">Subject ID: {tid}</div>
                    <div class="verdict-badge" style="background: {badge_col}">{sub['verdict']}</div>
                </div>
                
                <div class="plot-grid">
                    <div class="full-width">
                        <h4>Authenticity Timeline / Session Stability</h4>
                        <img src="data:image/png;base64,{sub['plots']['auth']}" />
                    </div>
                </div>
                
                <div class="plot-grid">
                    <div>
                        <h4>Physiological / Spectral Analysis</h4>
                        <img src="data:image/png;base64,{sub['plots']['bpm']}" />
                        <p><strong>Primary Signal Confidence:</strong> {int(sub['probability_real']*100)}%</p>
                    </div>
                    <div>
                        <h4>Forensic Component Breakdown</h4>
                        <img src="data:image/png;base64,{sub['plots']['breakdown']}" />
                    </div>
                </div>
                
                <h3>Detailed Forensic Metrics</h3>
                <table class="breakdown-table">
                    <tr><th>Evidence Component</th><th>Score</th><th>Certainty Level</th></tr>
            """
            
            for k, v in sub['breakdown'].items():
                val = v if v is not None else 0
                width = int(val * 100)
                color = "#2ecc71" if val > 0.5 else "#e74c3c"
                html += f"""
                    <tr>
                        <td>{k.capitalize()}</td>
                        <td>
                            <div class="score-bar"><div class="score-fill" style="width: {width}%; background: {color};"></div></div>
                            {val:.2f}
                        </td>
                        <td>{ "High" if val > 0.8 or val < 0.2 else "Moderate" }</td>
                    </tr>
                """
            
            html += "</table></div>"
            
        html += """
                </div>
            </div>
        </body>
        </html>
        """
        
        with open(path, "w") as f:
            f.write(html)
