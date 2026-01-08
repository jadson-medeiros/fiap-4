"""
Emotion Analysis Module
Analyzes facial expressions to detect emotions using DeepFace
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')


class EmotionAnalyzer:
    """
    Emotion analysis class using DeepFace.
    Analyzes facial expressions to detect emotions.
    """

    # Emotion labels
    EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

    # Portuguese translation
    EMOTION_TRANSLATION = {
        'angry': 'Raiva',
        'disgust': 'Nojo',
        'fear': 'Medo',
        'happy': 'Feliz',
        'sad': 'Triste',
        'surprise': 'Surpresa',
        'neutral': 'Neutro'
    }

    # Emotion colors (BGR format)
    EMOTION_COLORS = {
        'angry': (0, 0, 255),      # Red
        'disgust': (0, 128, 0),    # Dark Green
        'fear': (128, 0, 128),     # Purple
        'happy': (0, 255, 255),    # Yellow
        'sad': (255, 0, 0),        # Blue
        'surprise': (0, 165, 255), # Orange
        'neutral': (128, 128, 128) # Gray
    }

    def __init__(self, backend: str = 'opencv'):
        """
        Initialize emotion analyzer.

        Args:
            backend: Face detection backend for DeepFace
        """
        self.backend = backend
        self.emotion_history = defaultdict(list)
        self.frame_emotions = []
        self._deepface = None

    def _load_deepface(self):
        """Lazy load DeepFace to avoid slow startup."""
        if self._deepface is None:
            from deepface import DeepFace
            self._deepface = DeepFace
        return self._deepface

    def analyze_emotion(self, face_image: np.ndarray) -> Optional[Dict]:
        """
        Analyze emotion from a face image.

        Args:
            face_image: BGR image of a face

        Returns:
            Dictionary with emotion analysis results or None if failed
        """
        if face_image is None or face_image.size == 0:
            return None

        try:
            DeepFace = self._load_deepface()

            # Analyze the face
            result = DeepFace.analyze(
                face_image,
                actions=['emotion'],
                enforce_detection=False,
                detector_backend=self.backend,
                silent=True
            )

            if isinstance(result, list):
                result = result[0]

            emotion_scores = result.get('emotion', {})
            dominant_emotion = result.get('dominant_emotion', 'neutral')

            return {
                'dominant_emotion': dominant_emotion,
                'emotion_scores': emotion_scores,
                'confidence': emotion_scores.get(dominant_emotion, 0.0)
            }

        except Exception as e:
            # Return neutral if analysis fails
            return {
                'dominant_emotion': 'neutral',
                'emotion_scores': {e: 0.0 for e in self.EMOTIONS},
                'confidence': 0.0
            }

    def analyze_frame_emotions(self, frame: np.ndarray,
                               faces: List[Dict]) -> List[Dict]:
        """
        Analyze emotions for all faces in a frame.

        Args:
            frame: BGR video frame
            faces: List of face dictionaries with bbox information

        Returns:
            List of emotion analysis results for each face
        """
        results = []

        for i, face in enumerate(faces):
            x, y, w, h = face['bbox']

            # Add padding for better emotion detection
            pad = int(min(w, h) * 0.1)
            y1 = max(0, y - pad)
            y2 = min(frame.shape[0], y + h + pad)
            x1 = max(0, x - pad)
            x2 = min(frame.shape[1], x + w + pad)

            face_image = frame[y1:y2, x1:x2]

            if face_image.size > 0:
                emotion_result = self.analyze_emotion(face_image)
                if emotion_result:
                    emotion_result['face_id'] = i
                    emotion_result['bbox'] = face['bbox']
                    results.append(emotion_result)

                    # Track emotion history
                    self.emotion_history[emotion_result['dominant_emotion']].append(
                        emotion_result['confidence']
                    )

        if results:
            self.frame_emotions.append(results)

        return results

    def draw_emotions(self, frame: np.ndarray,
                      emotion_results: List[Dict]) -> np.ndarray:
        """
        Draw emotion labels on frame.

        Args:
            frame: BGR video frame
            emotion_results: List of emotion analysis results

        Returns:
            Frame with emotion labels drawn
        """
        output_frame = frame.copy()

        for result in emotion_results:
            x, y, w, h = result['bbox']
            emotion = result['dominant_emotion']
            confidence = result['confidence']
            color = self.EMOTION_COLORS.get(emotion, (255, 255, 255))

            # Draw emotion label
            emotion_pt = self.EMOTION_TRANSLATION.get(emotion, emotion)
            label = f"{emotion_pt}: {confidence:.1f}%"

            # Position label below the face
            label_y = y + h + 20
            if label_y > frame.shape[0] - 10:
                label_y = y - 10

            # Draw background rectangle for label
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output_frame,
                         (x, label_y - label_size[1] - 5),
                         (x + label_size[0], label_y + 5),
                         color, -1)

            # Draw text
            cv2.putText(output_frame, label, (x, label_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # Draw colored border around face based on emotion
            cv2.rectangle(output_frame, (x, y), (x + w, y + h), color, 3)

        return output_frame

    def get_emotion_summary(self) -> Dict:
        """
        Get summary of all detected emotions.

        Returns:
            Dictionary with emotion statistics
        """
        total_detections = sum(len(v) for v in self.emotion_history.values())

        summary = {
            'total_emotion_detections': total_detections,
            'emotion_counts': {},
            'emotion_percentages': {},
            'average_confidence': {},
            'dominant_emotion_overall': None
        }

        if total_detections == 0:
            return summary

        # Calculate counts and percentages
        for emotion in self.EMOTIONS:
            count = len(self.emotion_history[emotion])
            summary['emotion_counts'][emotion] = count
            summary['emotion_percentages'][emotion] = (count / total_detections) * 100

            if count > 0:
                avg_conf = sum(self.emotion_history[emotion]) / count
                summary['average_confidence'][emotion] = avg_conf

        # Find dominant emotion
        if summary['emotion_counts']:
            summary['dominant_emotion_overall'] = max(
                summary['emotion_counts'],
                key=summary['emotion_counts'].get
            )

        return summary

    def get_emotion_timeline(self) -> List[Dict]:
        """
        Get emotion timeline for visualization.

        Returns:
            List of frame-by-frame emotion data
        """
        return self.frame_emotions

    def reset(self):
        """Reset emotion history and statistics."""
        self.emotion_history = defaultdict(list)
        self.frame_emotions = []
