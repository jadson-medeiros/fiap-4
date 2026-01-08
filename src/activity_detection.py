"""
Activity Detection Module
Detects and categorizes activities in video frames using YOLOv8
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')


class ActivityDetector:
    """
    Activity detection class using YOLOv8 for object/person detection
    and pose estimation for activity classification.
    """

    # Activity categories based on detected objects and poses
    ACTIVITY_CATEGORIES = {
        'walking': 'Caminhando',
        'standing': 'Em pé',
        'sitting': 'Sentado',
        'running': 'Correndo',
        'talking': 'Conversando',
        'using_phone': 'Usando celular',
        'working': 'Trabalhando',
        'gesturing': 'Gesticulando',
        'interacting': 'Interagindo',
        'unknown': 'Desconhecido'
    }

    # Objects that indicate specific activities
    ACTIVITY_OBJECTS = {
        'cell phone': 'using_phone',
        'laptop': 'working',
        'keyboard': 'working',
        'book': 'reading',
        'cup': 'drinking',
        'bottle': 'drinking',
        'fork': 'eating',
        'knife': 'eating',
        'spoon': 'eating'
    }

    def __init__(self, model_size: str = 'n', confidence: float = 0.5):
        """
        Initialize activity detector.

        Args:
            model_size: YOLO model size ('n', 's', 'm', 'l', 'x')
            confidence: Minimum confidence threshold
        """
        self.confidence = confidence
        self.model_size = model_size
        self._yolo_model = None
        self._pose_model = None

        self.activity_history = defaultdict(int)
        self.detected_objects = defaultdict(int)
        self.person_tracks = {}
        self.frame_activities = []

    def _load_yolo(self):
        """Lazy load YOLO model."""
        if self._yolo_model is None:
            from ultralytics import YOLO
            self._yolo_model = YOLO(f'yolov8{self.model_size}.pt')
        return self._yolo_model

    def _load_pose_model(self):
        """Lazy load pose estimation model."""
        if self._pose_model is None:
            from ultralytics import YOLO
            self._pose_model = YOLO(f'yolov8{self.model_size}-pose.pt')
        return self._pose_model

    def detect_objects(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects in frame using YOLO.

        Args:
            frame: BGR video frame

        Returns:
            List of detected objects with bounding boxes and labels
        """
        model = self._load_yolo()

        results = model(frame, conf=self.confidence, verbose=False)

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    label = model.names[cls]

                    self.detected_objects[label] += 1

                    detections.append({
                        'bbox': (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                        'confidence': conf,
                        'label': label,
                        'class_id': cls
                    })

        return detections

    def detect_poses(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect human poses in frame.

        Args:
            frame: BGR video frame

        Returns:
            List of detected poses with keypoints
        """
        try:
            model = self._load_pose_model()
            results = model(frame, conf=self.confidence, verbose=False)

            poses = []
            for result in results:
                if result.keypoints is not None:
                    keypoints = result.keypoints.data.cpu().numpy()
                    boxes = result.boxes

                    for i, kpts in enumerate(keypoints):
                        pose_data = {
                            'keypoints': kpts,
                            'bbox': None
                        }

                        if boxes is not None and i < len(boxes):
                            box = boxes[i]
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            pose_data['bbox'] = (int(x1), int(y1),
                                                int(x2 - x1), int(y2 - y1))

                        poses.append(pose_data)

            return poses
        except Exception:
            return []

    def classify_activity(self, pose_data: Dict,
                          nearby_objects: List[str]) -> str:
        """
        Classify activity based on pose and nearby objects.

        Args:
            pose_data: Pose keypoints data
            nearby_objects: List of objects near the person

        Returns:
            Activity classification
        """
        # Check for object-based activities first
        for obj in nearby_objects:
            if obj in self.ACTIVITY_OBJECTS:
                return self.ACTIVITY_OBJECTS[obj]

        # Analyze pose for activity classification
        keypoints = pose_data.get('keypoints', None)
        if keypoints is None or len(keypoints) == 0:
            return 'unknown'

        try:
            # Keypoint indices (COCO format):
            # 0: nose, 5-6: shoulders, 7-8: elbows, 9-10: wrists
            # 11-12: hips, 13-14: knees, 15-16: ankles

            # Get relevant keypoints
            nose = keypoints[0] if len(keypoints) > 0 else None
            left_shoulder = keypoints[5] if len(keypoints) > 5 else None
            right_shoulder = keypoints[6] if len(keypoints) > 6 else None
            left_wrist = keypoints[9] if len(keypoints) > 9 else None
            right_wrist = keypoints[10] if len(keypoints) > 10 else None
            left_hip = keypoints[11] if len(keypoints) > 11 else None
            right_hip = keypoints[12] if len(keypoints) > 12 else None
            left_knee = keypoints[13] if len(keypoints) > 13 else None
            right_knee = keypoints[14] if len(keypoints) > 14 else None

            # Calculate body metrics for activity classification
            # Check if hands are raised (gesturing)
            if left_wrist is not None and right_wrist is not None:
                if left_shoulder is not None and right_shoulder is not None:
                    shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
                    wrist_y = min(left_wrist[1], right_wrist[1])
                    if wrist_y < shoulder_y - 50:  # Hands above shoulders
                        return 'gesturing'

            # Check sitting vs standing (hip-knee relationship)
            if left_hip is not None and left_knee is not None:
                hip_y = left_hip[1]
                knee_y = left_knee[1]
                if abs(hip_y - knee_y) < 50:  # Hips close to knees = sitting
                    return 'sitting'

            return 'standing'

        except (IndexError, TypeError):
            return 'unknown'

    def detect_activities(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect and classify activities in frame.

        Args:
            frame: BGR video frame

        Returns:
            List of detected activities with metadata
        """
        activities = []

        # Detect objects
        objects = self.detect_objects(frame)

        # Detect poses
        poses = self.detect_poses(frame)

        # Get person detections
        persons = [obj for obj in objects if obj['label'] == 'person']

        # For each person, classify activity
        for i, person in enumerate(persons):
            px, py, pw, ph = person['bbox']
            person_center = (px + pw // 2, py + ph // 2)

            # Find nearby objects
            nearby_objects = []
            for obj in objects:
                if obj['label'] != 'person':
                    ox, oy, ow, oh = obj['bbox']
                    obj_center = (ox + ow // 2, oy + oh // 2)

                    # Check if object is near person
                    distance = np.sqrt(
                        (person_center[0] - obj_center[0]) ** 2 +
                        (person_center[1] - obj_center[1]) ** 2
                    )
                    if distance < max(pw, ph):
                        nearby_objects.append(obj['label'])

            # Find matching pose
            pose_data = {}
            for pose in poses:
                if pose['bbox']:
                    # Check overlap with person bbox
                    pose_x, pose_y, pose_w, pose_h = pose['bbox']
                    overlap = self._calculate_iou(
                        (px, py, pw, ph),
                        (pose_x, pose_y, pose_w, pose_h)
                    )
                    if overlap > 0.5:
                        pose_data = pose
                        break

            # Classify activity
            activity = self.classify_activity(pose_data, nearby_objects)
            self.activity_history[activity] += 1

            activity_info = {
                'person_id': i,
                'bbox': person['bbox'],
                'activity': activity,
                'activity_pt': self.ACTIVITY_CATEGORIES.get(activity, activity),
                'nearby_objects': nearby_objects,
                'confidence': person['confidence']
            }
            activities.append(activity_info)

        self.frame_activities.append(activities)
        return activities

    def _calculate_iou(self, box1: Tuple, box2: Tuple) -> float:
        """Calculate Intersection over Union of two boxes."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        # Convert to coordinates
        box1_x2 = x1 + w1
        box1_y2 = y1 + h1
        box2_x2 = x2 + w2
        box2_y2 = y2 + h2

        # Calculate intersection
        inter_x1 = max(x1, x2)
        inter_y1 = max(y1, y2)
        inter_x2 = min(box1_x2, box2_x2)
        inter_y2 = min(box1_y2, box2_y2)

        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0

        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    def draw_activities(self, frame: np.ndarray,
                        activities: List[Dict]) -> np.ndarray:
        """
        Draw activity labels on frame.

        Args:
            frame: BGR video frame
            activities: List of activity detections

        Returns:
            Frame with activity annotations
        """
        output_frame = frame.copy()

        for activity in activities:
            x, y, w, h = activity['bbox']
            label = activity['activity_pt']
            conf = activity['confidence']

            # Draw bounding box
            color = (255, 165, 0)  # Orange for activities
            cv2.rectangle(output_frame, (x, y), (x + w, y + h), color, 2)

            # Draw activity label at top
            text = f"{label} ({conf:.2f})"
            text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output_frame,
                         (x, y - text_size[1] - 10),
                         (x + text_size[0], y),
                         color, -1)
            cv2.putText(output_frame, text, (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # Draw nearby objects
            if activity['nearby_objects']:
                obj_text = f"Objetos: {', '.join(activity['nearby_objects'][:3])}"
                cv2.putText(output_frame, obj_text, (x, y + h + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return output_frame

    def get_activity_summary(self) -> Dict:
        """
        Get summary of detected activities.

        Returns:
            Dictionary with activity statistics
        """
        total_activities = sum(self.activity_history.values())

        summary = {
            'total_activity_detections': total_activities,
            'activity_counts': dict(self.activity_history),
            'activity_percentages': {},
            'detected_objects': dict(self.detected_objects),
            'dominant_activity': None
        }

        if total_activities > 0:
            for activity, count in self.activity_history.items():
                summary['activity_percentages'][activity] = (count / total_activities) * 100

            summary['dominant_activity'] = max(
                self.activity_history,
                key=self.activity_history.get
            )

        return summary

    def reset(self):
        """Reset activity detection history."""
        self.activity_history = defaultdict(int)
        self.detected_objects = defaultdict(int)
        self.frame_activities = []
