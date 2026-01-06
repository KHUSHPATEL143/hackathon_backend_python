"""
DeepFace Service Wrapper
Provides face detection, embedding generation, and verification using DeepFace library.
"""

import os
import cv2
import numpy as np
from deepface import DeepFace
import base64
from io import BytesIO
from PIL import Image

class DeepFaceService:
    """Wrapper for DeepFace operations"""
    
    def __init__(self, model_name="Facenet512"):
        """
        Initialize DeepFace service
        
        Args:
            model_name: Model to use for face recognition
                       Options: VGG-Face, Facenet, Facenet512, OpenFace, DeepFace, 
                               DeepID, ArcFace, Dlib, SFace
        """
        self.model_name = model_name
        self.detector_backend = "opencv"  # Fast detector
        
        # Pre-build model to avoid delays
        print(f"🔄 Building {model_name} model...")
        try:
            DeepFace.build_model(model_name)
            print(f"✅ {model_name} model loaded successfully")
        except Exception as e:
            print(f"⚠️  Model build warning: {e}")
    
    def base64_to_image(self, base64_string):
        """
        Convert base64 string to numpy array (image)
        
        Args:
            base64_string: Base64 encoded image string
            
        Returns:
            numpy array: Image in BGR format
        """
        try:
            # Remove data URL prefix if present
            if ',' in base64_string:
                base64_string = base64_string.split(',')[1]
            
            # Decode base64
            img_data = base64.b64decode(base64_string)
            img = Image.open(BytesIO(img_data))
            
            # Convert to BGR (OpenCV format)
            img_array = np.array(img)
            if len(img_array.shape) == 2:  # Grayscale
                img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
            elif img_array.shape[2] == 4:  # RGBA
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
            elif img_array.shape[2] == 3:  # RGB
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            return img_array
        except Exception as e:
            raise ValueError(f"Failed to decode base64 image: {str(e)}")
    
    def detect_face(self, image_data, is_base64=True):
        """
        Detect if a face exists in the image
        
        Args:
            image_data: Base64 string or file path
            is_base64: Whether image_data is base64 encoded
            
        Returns:
            dict: {
                "face_detected": bool,
                "num_faces": int,
                "message": str
            }
        """
        try:
            # Convert base64 to image if needed
            if is_base64:
                img = self.base64_to_image(image_data)
                # Save temporarily for DeepFace
                temp_path = "temp_detect.jpg"
                cv2.imwrite(temp_path, img)
                image_path = temp_path
            else:
                image_path = image_data
            
            # Detect faces
            face_objs = DeepFace.extract_faces(
                img_path=image_path,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            # Clean up temp file
            if is_base64 and os.path.exists(temp_path):
                os.remove(temp_path)
            
            # Filter out low confidence detections
            valid_faces = [f for f in face_objs if f.get('confidence', 0) > 0.9]
            num_faces = len(valid_faces)
            
            if num_faces == 0:
                return {
                    "face_detected": False,
                    "num_faces": 0,
                    "message": "No face detected. Please ensure your face is clearly visible."
                }
            elif num_faces > 1:
                return {
                    "face_detected": True,
                    "num_faces": num_faces,
                    "message": f"Multiple faces detected ({num_faces}). Please ensure only one face is visible."
                }
            else:
                return {
                    "face_detected": True,
                    "num_faces": 1,
                    "message": "Face detected successfully!"
                }
                
        except Exception as e:
            return {
                "face_detected": False,
                "num_faces": 0,
                "message": f"Error detecting face: {str(e)}"
            }
    
    def generate_embedding(self, image_data, is_base64=True):
        """
        Generate face embedding vector
        
        Args:
            image_data: Base64 string or file path
            is_base64: Whether image_data is base64 encoded
            
        Returns:
            dict: {
                "success": bool,
                "embedding": list (512-dimensional vector),
                "message": str
            }
        """
        try:
            # Convert base64 to image if needed
            if is_base64:
                img = self.base64_to_image(image_data)
                temp_path = "temp_embed.jpg"
                cv2.imwrite(temp_path, img)
                image_path = temp_path
            else:
                image_path = image_data
            
            # Generate embedding
            embedding_objs = DeepFace.represent(
                img_path=image_path,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=True
            )
            
            # Clean up temp file
            if is_base64 and os.path.exists(temp_path):
                os.remove(temp_path)
            
            if not embedding_objs or len(embedding_objs) == 0:
                return {
                    "success": False,
                    "embedding": None,
                    "message": "Failed to generate embedding"
                }
            
            # Get first face embedding
            embedding = embedding_objs[0]["embedding"]
            
            return {
                "success": True,
                "embedding": embedding,
                "message": "Embedding generated successfully"
            }
            
        except ValueError as e:
            if "Face could not be detected" in str(e):
                return {
                    "success": False,
                    "embedding": None,
                    "message": "No face detected in image"
                }
            return {
                "success": False,
                "embedding": None,
                "message": f"Error: {str(e)}"
            }
        except Exception as e:
            return {
                "success": False,
                "embedding": None,
                "message": f"Error generating embedding: {str(e)}"
            }
    
    def verify_faces(self, embedding1, embedding2, threshold=0.4):
        """
        Compare two face embeddings using cosine similarity
        
        Args:
            embedding1: First embedding (list/array)
            embedding2: Second embedding (list/array)
            threshold: Similarity threshold (default: 0.4 for Facenet512)
            
        Returns:
            dict: {
                "verified": bool,
                "distance": float,
                "threshold": float,
                "similarity": float (0-100%),
                "message": str
            }
        """
        try:
            # Convert to numpy arrays
            emb1 = np.array(embedding1)
            emb2 = np.array(embedding2)
            
            # Calculate cosine similarity
            distance = self._cosine_distance(emb1, emb2)
            similarity = (1 - distance) * 100  # Convert to percentage
            
            # Verify
            verified = distance <= threshold
            
            return {
                "verified": verified,
                "distance": float(distance),
                "threshold": threshold,
                "similarity": float(similarity),
                "message": "Match found!" if verified else "No match"
            }
            
        except Exception as e:
            return {
                "verified": False,
                "distance": 1.0,
                "threshold": threshold,
                "similarity": 0.0,
                "message": f"Error verifying faces: {str(e)}"
            }
    
    def _cosine_distance(self, emb1, emb2):
        """Calculate cosine distance between two embeddings"""
        dot_product = np.dot(emb1, emb2)
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            return 1.0
        
        cosine_similarity = dot_product / (norm1 * norm2)
        cosine_distance = 1 - cosine_similarity
        
        return cosine_distance


# Singleton instance
_deepface_service = None

def get_deepface_service():
    """Get or create DeepFace service instance"""
    global _deepface_service
    if _deepface_service is None:
        _deepface_service = DeepFaceService(model_name="Facenet512")
    return _deepface_service
