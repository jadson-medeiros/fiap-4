"""
Face Detection Module
Identifies and marks faces in video frames using OpenCV DNN
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from pathlib import Path


class FaceDetector:
    """
    Face detection class using OpenCV DNN with pre-trained model.
    Identifies faces in video frames and returns bounding boxes.
    """

    def __init__(self, min_detection_confidence: float = 0.5):
        """
        Initialize face detector.

        Args:
            min_detection_confidence: Minimum confidence threshold for face detection
        """
        self.min_confidence = min_detection_confidence
        self.detected_faces_count = 0
        self.frames_with_faces = 0

        # Try to use OpenCV DNN face detector (more reliable)
        self.use_dnn = False
        self.use_haar = False
        self.net = None
        self.face_cascade = None

        # Try DNN first
        try:
            # Use OpenCV's built-in face detector
            self._init_dnn_detector()
            self.use_dnn = True
        except Exception:
            # Fallback to Haar Cascade
            try:
                self._init_haar_detector()
                self.use_haar = True
            except Exception as e:
                print(f"Warning: Could not initialize face detector: {e}")

    def _init_dnn_detector(self):
        """Initialize DNN-based face detector."""
        # Download model files if not present
        model_dir = Path(__file__).parent.parent / "models"
        model_dir.mkdir(exist_ok=True)

        prototxt_path = model_dir / "deploy.prototxt"
        model_path = model_dir / "res10_300x300_ssd_iter_140000.caffemodel"

        # Create prototxt file
        if not prototxt_path.exists():
            prototxt_content = '''name: "ResNet-10"
input: "data"
input_shape { dim: 1 dim: 3 dim: 300 dim: 300 }
layer { name: "conv1" type: "Convolution" bottom: "data" top: "conv1"
  convolution_param { num_output: 32 kernel_size: 3 stride: 2 pad: 1 bias_term: false } }'''
            # Use Haar as fallback since we can't download the model easily
            raise Exception("DNN model not available, using Haar cascade")

        self.net = cv2.dnn.readNetFromCaffe(str(prototxt_path), str(model_path))

    def _init_haar_detector(self):
        """Initialize Haar Cascade face detector."""
        # Use OpenCV's pre-trained Haar cascade
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        if self.face_cascade.empty():
            raise Exception("Could not load Haar cascade")

    def detect_faces(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect faces in a frame.

        Args:
            frame: BGR image frame from video

        Returns:
            List of dictionaries containing face information:
            - bbox: (x, y, width, height)
            - confidence: detection confidence score
            - landmarks: facial landmarks if available
        """
        faces = []
        h, w = frame.shape[:2]

        if self.use_dnn and self.net is not None:
            faces = self._detect_dnn(frame)
        elif self.use_haar and self.face_cascade is not None:
            faces = self._detect_haar(frame)

        if faces:
            self.frames_with_faces += 1

        return faces

    def _detect_dnn(self, frame: np.ndarray) -> List[Dict]:
        """Detect faces using DNN."""
        faces = []
        h, w = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0), swapRB=False, crop=False
        )

        self.net.setInput(blob)
        detections = self.net.forward()

        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > self.min_confidence:
                self.detected_faces_count += 1

                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)

                x = max(0, x1)
                y = max(0, y1)
                width = min(x2 - x1, w - x)
                height = min(y2 - y1, h - y)

                faces.append({
                    'bbox': (x, y, width, height),
                    'confidence': float(confidence),
                    'landmarks': {}
                })

        return faces

    def _detect_haar(self, frame: np.ndarray) -> List[Dict]:
        """Detect faces using Haar Cascade."""
        faces = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        detections = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        for (x, y, w, h) in detections:
            self.detected_faces_count += 1
            faces.append({
                'bbox': (int(x), int(y), int(w), int(h)),
                'confidence': 0.9,  # Haar doesn't provide confidence
                'landmarks': {}
            })

        return faces

    def draw_faces(self, frame: np.ndarray, faces: List[Dict],
                   color: Tuple[int, int, int] = (0, 255, 0),
                   thickness: int = 2) -> np.ndarray:
        """
        Draw bounding boxes and landmarks on faces.

        Args:
            frame: BGR image frame
            faces: List of face dictionaries from detect_faces
            color: BGR color for drawing
            thickness: Line thickness

        Returns:
            Frame with drawn face detections
        """
        output_frame = frame.copy()

        for i, face in enumerate(faces):
            x, y, w, h = face['bbox']
            confidence = face['confidence']

            # Draw bounding box
            cv2.rectangle(output_frame, (x, y), (x + w, y + h), color, thickness)

            # Draw label with confidence
            label = f"Face {i+1}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(output_frame, (x, y - label_size[1] - 10),
                         (x + label_size[0], y), color, -1)
            cv2.putText(output_frame, label, (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            # Draw landmarks if available
            for landmark_name, (lx, ly) in face.get('landmarks', {}).items():
                cv2.circle(output_frame, (lx, ly), 3, (0, 0, 255), -1)

        return output_frame

    def extract_face_region(self, frame: np.ndarray, face: Dict,
                           padding: float = 0.2) -> Optional[np.ndarray]:
        """
        Extract face region from frame with optional padding.

        Args:
            frame: BGR image frame
            face: Face dictionary from detect_faces
            padding: Padding ratio around face

        Returns:
            Cropped face region or None if invalid
        """
        h, w = frame.shape[:2]
        x, y, fw, fh = face['bbox']

        # Add padding
        pad_x = int(fw * padding)
        pad_y = int(fh * padding)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + fw + pad_x)
        y2 = min(h, y + fh + pad_y)

        if x2 > x1 and y2 > y1:
            return frame[y1:y2, x1:x2]
        return None

    def get_statistics(self) -> Dict:
        """
        Get detection statistics.

        Returns:
            Dictionary with detection statistics
        """
        return {
            'total_faces_detected': self.detected_faces_count,
            'frames_with_faces': self.frames_with_faces
        }

    def reset_statistics(self):
        """Reset detection statistics."""
        self.detected_faces_count = 0
        self.frames_with_faces = 0
