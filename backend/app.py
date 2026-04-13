from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from insightface.app import FaceAnalysis
import requests

app = Flask(__name__)
CORS(app)

app.add_url_rule('/', 'health_check', lambda: 'ok')

fa = FaceAnalysis(providers=['CPUExecutionProvider'])
fa.prepare(ctx_id=0, det_size=(640, 640))

@app.route('/detect', methods=['POST'])
def detect_faces():
    if 'file' in request.files:
        file = request.files['file']
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    elif 'url' in request.json:
        url = request.json['url']
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            img = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
        except requests.exceptions.RequestException as e:
            return jsonify({"error": f"Failed to download image: {e}"}), 400
    else:
        return jsonify([])

    try:
        faces = fa.get(img)
    except Exception as e:
        print(f"Error processing image: {e}")
        faces = []
    
    results = []
    for face in faces:
        results.append({
            'bbox': [int(x) for x in face.bbox],
            'kps': [[int(x[0]), int(x[1])] for x in face.kps],
            'det_score': float(face.det_score),
        })
    
    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True, port=5000)