from flask import Flask, request, jsonify, render_template, send_from_directory
import os
import sys
from werkzeug.utils import secure_filename

# Fix Python path so the 'ai' directory is treated as a top-level package
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

# Import our image deepfake analyzer using fully qualified package path
# This prevents the "attempted relative import beyond top-level package" error
from ai.core.image_analyzer import ImageAnalyzer

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'temp_uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # max 16MB file

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Lazy instantiation of the Image Analyzer model
analyzer_instance = None

def get_analyzer():
    global analyzer_instance
    if analyzer_instance is None:
        print("Initializing Deepfake Analysis AI Models...")
        analyzer_instance = ImageAnalyzer()
    return analyzer_instance

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image part in the request'}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            analyzer = get_analyzer()
            result = analyzer.analyze_image(filepath)
            
            # Optionally clean up the uploaded file to save space
            # os.remove(filepath)
            
            return jsonify(result)
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Veritas Web Interface...")
    app.run(debug=True, host='0.0.0.0', port=5000)
