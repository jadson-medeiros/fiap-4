"""
Anomaly Detection Module
Detects anomalous movements and behaviors in video frames
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import deque
from scipy import stats


class AnomalyDetector:
    """
    Anomaly detection class for identifying unusual movements and behaviors.
    Uses motion analysis and statistical methods to detect anomalies.
    """

    # Anomaly types
    ANOMALY_TYPES = {
        'sudden_movement': 'Movimento Brusco',
        'unusual_speed': 'Velocidade Incomum',
        'erratic_motion': 'Movimento Errático',
        'unusual_pose': 'Postura Incomum',
        'crowd_anomaly': 'Anomalia de Multidão',
        'direction_change': 'Mudança Brusca de Direção'
    }

    def __init__(self, history_size: int = 30, motion_threshold: float = 2.0,
                 speed_threshold: float = 2.5):
        """
        Initialize anomaly detector.

        Args:
            history_size: Number of frames to keep in motion history
            motion_threshold: Z-score threshold for motion anomalies
            speed_threshold: Z-score threshold for speed anomalies
        """
        self.history_size = history_size
        self.motion_threshold = motion_threshold
        self.speed_threshold = speed_threshold

        # Motion history
        self.motion_history = deque(maxlen=history_size)
        self.position_history = {}  # Track person positions
        self.speed_history = deque(maxlen=history_size)

        # Background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=50,
            detectShadows=True
        )

        # Optical flow parameters
        self.prev_frame = None
        self.flow_history = deque(maxlen=history_size)

        # Anomaly statistics
        self.anomalies_detected = []
        self.total_anomalies = 0
        self.anomaly_types_count = {k: 0 for k in self.ANOMALY_TYPES}

    def compute_optical_flow(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Compute optical flow between current and previous frame.

        Args:
            frame: Current BGR frame

        Returns:
            Optical flow magnitude map or None
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_frame is None:
            self.prev_frame = gray
            return None

        # Calculate dense optical flow
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_frame, gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )

        self.prev_frame = gray

        # Calculate flow magnitude
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        return mag

    def detect_motion_anomaly(self, frame: np.ndarray) -> Dict:
        """
        Detect anomalous motion in frame.

        Args:
            frame: BGR video frame

        Returns:
            Dictionary with motion anomaly information
        """
        result = {
            'is_anomaly': False,
            'anomaly_type': None,
            'anomaly_score': 0.0,
            'motion_magnitude': 0.0,
            'regions': []
        }

        # Compute optical flow
        flow_mag = self.compute_optical_flow(frame)
        if flow_mag is None:
            return result

        # Calculate mean motion magnitude
        mean_motion = np.mean(flow_mag)
        max_motion = np.max(flow_mag)
        self.motion_history.append(mean_motion)

        result['motion_magnitude'] = float(mean_motion)

        # Need enough history for statistical analysis
        if len(self.motion_history) < 10:
            return result

        # Calculate z-score for current motion
        motion_array = np.array(self.motion_history)
        mean_hist = np.mean(motion_array)
        std_hist = np.std(motion_array)

        if std_hist > 0:
            z_score = (mean_motion - mean_hist) / std_hist
            result['anomaly_score'] = abs(z_score)

            # Check for sudden movement anomaly
            if z_score > self.motion_threshold:
                result['is_anomaly'] = True
                result['anomaly_type'] = 'sudden_movement'
                self.anomaly_types_count['sudden_movement'] += 1

        # Detect high motion regions
        motion_mask = (flow_mag > np.percentile(flow_mag, 95)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # Minimum area threshold
                x, y, w, h = cv2.boundingRect(contour)
                result['regions'].append({
                    'bbox': (x, y, w, h),
                    'area': area
                })

        return result

    def track_person_movement(self, person_id: int, bbox: Tuple,
                              frame_num: int) -> Dict:
        """
        Track person movement and detect anomalies in their trajectory.

        Args:
            person_id: Unique identifier for the person
            bbox: Bounding box (x, y, w, h)
            frame_num: Current frame number

        Returns:
            Dictionary with tracking anomaly information
        """
        result = {
            'is_anomaly': False,
            'anomaly_type': None,
            'speed': 0.0,
            'direction_change': 0.0
        }

        x, y, w, h = bbox
        center = (x + w // 2, y + h // 2)

        # Initialize tracking for new person
        if person_id not in self.position_history:
            self.position_history[person_id] = {
                'positions': deque(maxlen=self.history_size),
                'speeds': deque(maxlen=self.history_size),
                'directions': deque(maxlen=self.history_size)
            }

        history = self.position_history[person_id]
        positions = history['positions']
        speeds = history['speeds']
        directions = history['directions']

        if len(positions) > 0:
            prev_pos = positions[-1]

            # Calculate speed (displacement per frame)
            dx = center[0] - prev_pos[0]
            dy = center[1] - prev_pos[1]
            speed = np.sqrt(dx * dx + dy * dy)
            speeds.append(speed)
            result['speed'] = speed

            # Calculate direction
            direction = np.arctan2(dy, dx)
            directions.append(direction)

            # Detect speed anomaly
            if len(speeds) > 5:
                speed_array = np.array(speeds)
                mean_speed = np.mean(speed_array)
                std_speed = np.std(speed_array)

                if std_speed > 0:
                    z_score = (speed - mean_speed) / std_speed
                    if z_score > self.speed_threshold:
                        result['is_anomaly'] = True
                        result['anomaly_type'] = 'unusual_speed'
                        self.anomaly_types_count['unusual_speed'] += 1

            # Detect sudden direction change
            if len(directions) > 2:
                prev_direction = directions[-2]
                direction_change = abs(direction - prev_direction)

                # Normalize to [0, pi]
                if direction_change > np.pi:
                    direction_change = 2 * np.pi - direction_change

                result['direction_change'] = np.degrees(direction_change)

                # Significant direction change with high speed = anomaly
                if direction_change > np.pi / 2 and speed > 20:
                    result['is_anomaly'] = True
                    result['anomaly_type'] = 'direction_change'
                    self.anomaly_types_count['direction_change'] += 1

        positions.append(center)
        return result

    def detect_pose_anomaly(self, keypoints: np.ndarray) -> Dict:
        """
        Detect anomalous poses based on keypoint positions.

        Args:
            keypoints: Pose keypoints array

        Returns:
            Dictionary with pose anomaly information
        """
        result = {
            'is_anomaly': False,
            'anomaly_type': None,
            'anomaly_description': ''
        }

        if keypoints is None or len(keypoints) < 17:
            return result

        try:
            # Check for unusual body configurations
            # Example: Hands much lower than expected, unusual bending

            # Get key body parts (COCO format)
            nose = keypoints[0][:2] if keypoints[0][2] > 0.5 else None
            left_shoulder = keypoints[5][:2] if keypoints[5][2] > 0.5 else None
            right_shoulder = keypoints[6][:2] if keypoints[6][2] > 0.5 else None
            left_hip = keypoints[11][:2] if keypoints[11][2] > 0.5 else None
            right_hip = keypoints[12][:2] if keypoints[12][2] > 0.5 else None

            # Check if person might be falling (head below hips)
            if nose is not None and left_hip is not None and right_hip is not None:
                hip_y = (left_hip[1] + right_hip[1]) / 2
                if nose[1] > hip_y + 50:  # Head significantly below hips
                    result['is_anomaly'] = True
                    result['anomaly_type'] = 'unusual_pose'
                    result['anomaly_description'] = 'Possible fall detected'
                    self.anomaly_types_count['unusual_pose'] += 1

        except (IndexError, TypeError):
            pass

        return result

    def detect_anomalies(self, frame: np.ndarray, activities: List[Dict],
                         frame_num: int) -> List[Dict]:
        """
        Comprehensive anomaly detection for a frame.

        Args:
            frame: BGR video frame
            activities: List of detected activities from ActivityDetector
            frame_num: Current frame number

        Returns:
            List of detected anomalies
        """
        anomalies = []

        # Motion-based anomaly detection
        motion_anomaly = self.detect_motion_anomaly(frame)
        if motion_anomaly['is_anomaly']:
            anomaly_info = {
                'frame': frame_num,
                'type': motion_anomaly['anomaly_type'],
                'type_pt': self.ANOMALY_TYPES.get(motion_anomaly['anomaly_type'], ''),
                'score': motion_anomaly['anomaly_score'],
                'source': 'motion',
                'regions': motion_anomaly['regions']
            }
            anomalies.append(anomaly_info)
            self.total_anomalies += 1

        # Person-specific anomaly detection
        for activity in activities:
            person_id = activity.get('person_id', 0)
            bbox = activity.get('bbox')

            if bbox:
                # Track movement anomalies
                movement_anomaly = self.track_person_movement(
                    person_id, bbox, frame_num
                )

                if movement_anomaly['is_anomaly']:
                    anomaly_info = {
                        'frame': frame_num,
                        'type': movement_anomaly['anomaly_type'],
                        'type_pt': self.ANOMALY_TYPES.get(
                            movement_anomaly['anomaly_type'], ''
                        ),
                        'score': movement_anomaly['speed'],
                        'source': 'tracking',
                        'person_id': person_id,
                        'bbox': bbox
                    }
                    anomalies.append(anomaly_info)
                    self.total_anomalies += 1

        self.anomalies_detected.extend(anomalies)
        return anomalies

    def draw_anomalies(self, frame: np.ndarray,
                       anomalies: List[Dict]) -> np.ndarray:
        """
        Draw anomaly indicators on frame.

        Args:
            frame: BGR video frame
            anomalies: List of detected anomalies

        Returns:
            Frame with anomaly annotations
        """
        output_frame = frame.copy()

        for anomaly in anomalies:
            color = (0, 0, 255)  # Red for anomalies

            # Draw anomaly regions
            if 'regions' in anomaly:
                for region in anomaly['regions']:
                    x, y, w, h = region['bbox']
                    cv2.rectangle(output_frame, (x, y), (x + w, y + h), color, 2)

            # Draw person-specific anomalies
            if 'bbox' in anomaly:
                x, y, w, h = anomaly['bbox']
                cv2.rectangle(output_frame, (x, y), (x + w, y + h), color, 3)

                # Draw anomaly label
                label = f"ANOMALIA: {anomaly['type_pt']}"
                cv2.putText(output_frame, label, (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Draw warning indicator
            cv2.putText(output_frame, "! ANOMALIA DETECTADA !",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        return output_frame

    def get_anomaly_summary(self) -> Dict:
        """
        Get summary of all detected anomalies.

        Returns:
            Dictionary with anomaly statistics
        """
        return {
            'total_anomalies': self.total_anomalies,
            'anomaly_types': dict(self.anomaly_types_count),
            'anomaly_details': self.anomalies_detected[-100:]  # Last 100 anomalies
        }

    def reset(self):
        """Reset anomaly detection state."""
        self.motion_history.clear()
        self.position_history.clear()
        self.speed_history.clear()
        self.flow_history.clear()
        self.prev_frame = None
        self.anomalies_detected = []
        self.total_anomalies = 0
        self.anomaly_types_count = {k: 0 for k in self.ANOMALY_TYPES}
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=50,
            detectShadows=True
        )
