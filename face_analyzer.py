"""
Face Analyzer Module
===================
This module provides face detection and demographic attribute analysis using DeepFace.
All processing is done locally - no data is sent to external servers.

Key Features:
- Face detection using MTCNN/RetinaFace
- Race and gender analysis with confidence scores
- Local processing only (privacy-focused)
- Error handling for edge cases
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from deepface import DeepFace
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceAnalyzer:
    """
    A class for detecting faces and analyzing demographic attributes using DeepFace.
    
    All analysis is performed locally on the user's machine. No biometric data
    is transmitted to external servers.
    """
    
    def __init__(self, detector_backend: str = 'retinaface', enforce_detection: bool = True):
        """
        Initialize the FaceAnalyzer.
        
        Args:
            detector_backend: Face detection backend ('retinaface', 'mtcnn', 'opencv', 'ssd')
            enforce_detection: Whether to raise error if no face is detected
        """
        self.detector_backend = detector_backend
        self.enforce_detection = enforce_detection
        logger.info(f"FaceAnalyzer initialized with backend: {detector_backend}")
    
    def detect_faces(self, image_path: str) -> List[Dict]:
        """
        Detect faces in an image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            List of dictionaries containing face detection results with bounding boxes
            
        Raises:
            ValueError: If image cannot be loaded or no faces detected (when enforce_detection=True)
        """
        try:
            # Load image to verify it exists and is valid
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Unable to load image from: {image_path}")
            
            # Use DeepFace to detect faces
            faces = DeepFace.extract_faces(
                img_path=image_path,
                detector_backend=self.detector_backend,
                enforce_detection=self.enforce_detection,
                align=True
            )
            
            logger.info(f"Detected {len(faces)} face(s) in image")
            return faces
            
        except ValueError as e:
            if "Face could not be detected" in str(e):
                logger.warning("No faces detected in the image")
                return []
            raise
        except Exception as e:
            logger.error(f"Error during face detection: {str(e)}")
            raise
    
    def analyze_demographics(self, image_path: str) -> List[Dict]:
        """
        Analyze demographic attributes (race and gender) for detected faces.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            List of dictionaries containing demographic analysis results
            
        Raises:
            ValueError: If image cannot be loaded or no faces detected
        """
        try:
            # Load image to verify it exists and is valid
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Unable to load image from: {image_path}")
            
            # Analyze demographics using DeepFace
            # actions=['race', 'gender'] specifies which attributes to analyze
            results = DeepFace.analyze(
                img_path=image_path,
                actions=['race', 'gender'],
                detector_backend=self.detector_backend,
                enforce_detection=self.enforce_detection,
                align=True
            )
            
            # Ensure results is always a list (DeepFace sometimes returns single dict)
            if isinstance(results, dict):
                results = [results]
            
            logger.info(f"Analyzed demographics for {len(results)} face(s)")
            return results
            
        except ValueError as e:
            if "Face could not be detected" in str(e):
                logger.warning("No faces detected in the image")
                return []
            raise
        except Exception as e:
            logger.error(f"Error during demographic analysis: {str(e)}")
            raise
    
    def process_image(self, image_path: str) -> Dict:
        """
        Complete pipeline: detect faces and analyze demographics.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing:
                - 'success': Boolean indicating if processing was successful
                - 'faces': List of face analysis results
                - 'error': Error message if processing failed
                - 'image_path': Path to the processed image
        """
        result = {
            'success': False,
            'faces': [],
            'error': None,
            'image_path': image_path
        }
        
        try:
            # First detect faces
            faces = self.detect_faces(image_path)
            
            if not faces:
                result['error'] = "No faces detected in the image. Please try a different image with clearly visible faces."
                return result
            
            # Then analyze demographics
            demographics = self.analyze_demographics(image_path)
            
            if not demographics:
                result['error'] = "No faces detected for demographic analysis. Please try a different image."
                return result
            
            # Combine face detection with demographic analysis
            # Each face has bounding box info, demographics has the analysis
            for i, (face, demo) in enumerate(zip(faces, demographics)):
                face_data = {
                    'face_index': i + 1,
                    'facial_area': face.get('facial_area', {}),
                    'confidence': face.get('confidence', 0),
                    'race': demo.get('dominant_race', 'Unknown'),
                    'race_scores': demo.get('race', {}),
                    'gender': demo.get('dominant_gender', 'Unknown'),
                    'gender_scores': demo.get('gender', {})
                }
                result['faces'].append(face_data)
            
            result['success'] = True
            logger.info(f"Successfully processed {len(result['faces'])} face(s)")
            
        except Exception as e:
            result['error'] = f"Error processing image: {str(e)}"
            logger.error(result['error'])
        
        return result
    
    def draw_results(self, image_path: str, faces_data: List[Dict]) -> Optional[np.ndarray]:
        """
        Draw bounding boxes and labels on the image.
        
        Args:
            image_path: Path to the original image
            faces_data: List of face analysis results from process_image()
            
        Returns:
            Annotated image as numpy array, or None if image cannot be loaded
        """
        try:
            # Load image
            img = cv2.imread(image_path)
            if img is None:
                return None
            
            # Convert to RGB for display
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Draw bounding boxes and labels for each face
            for face in faces_data:
                facial_area = face.get('facial_area', {})
                x = facial_area.get('x', 0)
                y = facial_area.get('y', 0)
                w = facial_area.get('w', 0)
                h = facial_area.get('h', 0)
                
                # Draw bounding box
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Create label text
                race = face.get('race', 'Unknown')
                gender = face.get('gender', 'Unknown')
                label = f"Face {face['face_index']}: {gender}, {race}"
                
                # Draw label background and text
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(img, (x, y - label_h - 10), (x + label_w, y), (0, 255, 0), -1)
                cv2.putText(img, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            return img
            
        except Exception as e:
            logger.error(f"Error drawing results: {str(e)}")
            return None


# Convenience function for simple use cases
def analyze_image(image_path: str, detector_backend: str = 'retinaface') -> Dict:
    """
    Convenience function to analyze a single image.
    
    Args:
        image_path: Path to the image file
        detector_backend: Face detection backend to use
        
    Returns:
        Dictionary containing analysis results
    """
    analyzer = FaceAnalyzer(detector_backend=detector_backend)
    return analyzer.process_image(image_path)


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python face_analyzer.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    result = analyze_image(image_path)
    
    if result['success']:
        print(f"\nSuccessfully analyzed {len(result['faces'])} face(s):\n")
        for face in result['faces']:
            print(f"Face {face['face_index']}:")
            print(f"  Gender: {face['gender']} (confidence: {face['gender_scores'].get(face['gender'], 0):.2f})")
            print(f"  Race: {face['race']} (confidence: {face['race_scores'].get(face['race'], 0):.2f})")
            print()
    else:
        print(f"Error: {result['error']}")
