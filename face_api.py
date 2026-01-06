"""
Face Recognition API
Flask API for face detection, embedding generation, and verification
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from deepface_service import get_deepface_service
import os

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Get DeepFace service
deepface_service = get_deepface_service()

print("=" * 50)
print("🚀 Face Recognition API Starting...")
print("=" * 50)


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "service": "Face Recognition API",
        "model": "Facenet512"
    }), 200


@app.route('/detect-face', methods=['POST'])
def detect_face():
    """
    Detect if a face exists in the image
    
    Request body:
    {
        "image": "base64_encoded_image_string"
    }
    
    Response:
    {
        "success": bool,
        "face_detected": bool,
        "num_faces": int,
        "message": str
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({
                "success": False,
                "face_detected": False,
                "num_faces": 0,
                "message": "No image data provided"
            }), 400
        
        image_data = data['image']
        
        # Detect face
        result = deepface_service.detect_face(image_data, is_base64=True)
        
        return jsonify({
            "success": result["face_detected"],
            **result
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "face_detected": False,
            "num_faces": 0,
            "message": f"Error: {str(e)}"
        }), 500


@app.route('/generate-embedding', methods=['POST'])
def generate_embedding():
    """
    Generate face embedding vector from image
    
    Request body:
    {
        "image": "base64_encoded_image_string"
    }
    
    Response:
    {
        "success": bool,
        "embedding": array (512-dimensional vector),
        "message": str
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({
                "success": False,
                "embedding": None,
                "message": "No image data provided"
            }), 400
        
        image_data = data['image']
        
        # Generate embedding
        result = deepface_service.generate_embedding(image_data, is_base64=True)
        
        status_code = 200 if result["success"] else 400
        return jsonify(result), status_code
        
    except Exception as e:
        return jsonify({
            "success": False,
            "embedding": None,
            "message": f"Error: {str(e)}"
        }), 500


@app.route('/verify-faces', methods=['POST'])
def verify_faces():
    """
    Compare two face embeddings
    
    Request body:
    {
        "embedding1": array,
        "embedding2": array,
        "threshold": float (optional, default: 0.4)
    }
    
    Response:
    {
        "verified": bool,
        "distance": float,
        "threshold": float,
        "similarity": float (0-100%),
        "message": str
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'embedding1' not in data or 'embedding2' not in data:
            return jsonify({
                "verified": False,
                "distance": 1.0,
                "threshold": 0.4,
                "similarity": 0.0,
                "message": "Missing embedding data"
            }), 400
        
        embedding1 = data['embedding1']
        embedding2 = data['embedding2']
        threshold = data.get('threshold', 0.4)
        
        # Verify faces
        result = deepface_service.verify_faces(embedding1, embedding2, threshold)
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({
            "verified": False,
            "distance": 1.0,
            "threshold": 0.4,
            "similarity": 0.0,
            "message": f"Error: {str(e)}"
        }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        "success": False,
        "message": "Endpoint not found"
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        "success": False,
        "message": "Internal server error"
    }), 500


if __name__ == '__main__':
    PORT = int(os.environ.get('PORT', 5001))
    
    print("\n" + "=" * 50)
    print(f"✅ Face Recognition API running on http://localhost:{PORT}")
    print("=" * 50)
    print("\n📋 Available endpoints:")
    print(f"  GET  /health - Health check")
    print(f"  POST /detect-face - Detect face in image")
    print(f"  POST /generate-embedding - Generate face embedding")
    print(f"  POST /verify-faces - Compare two embeddings")
    print("\n" + "=" * 50 + "\n")
    
    app.run(host='0.0.0.0', port=PORT, debug=True)
