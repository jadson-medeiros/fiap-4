"""
Report Generator Module
Generates automatic summaries of video analysis results
"""

import json
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path


class ReportGenerator:
    """
    Report generator for video analysis results.
    Creates structured summaries of faces, emotions, activities, and anomalies.
    """

    def __init__(self, output_dir: str = "output"):
        """
        Initialize report generator.

        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.video_info = {}
        self.face_stats = {}
        self.emotion_stats = {}
        self.activity_stats = {}
        self.anomaly_stats = {}

    def set_video_info(self, video_path: str, total_frames: int,
                       fps: float, duration: float, resolution: tuple):
        """
        Set video metadata.

        Args:
            video_path: Path to the analyzed video
            total_frames: Total number of frames in video
            fps: Frames per second
            duration: Video duration in seconds
            resolution: Video resolution (width, height)
        """
        self.video_info = {
            'video_path': video_path,
            'total_frames': total_frames,
            'fps': fps,
            'duration_seconds': duration,
            'duration_formatted': self._format_duration(duration),
            'resolution': f"{resolution[0]}x{resolution[1]}",
            'analysis_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

    def _format_duration(self, seconds: float) -> str:
        """Format duration in seconds to HH:MM:SS."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def set_face_statistics(self, stats: Dict):
        """Set face detection statistics."""
        self.face_stats = stats

    def set_emotion_statistics(self, stats: Dict):
        """Set emotion analysis statistics."""
        self.emotion_stats = stats

    def set_activity_statistics(self, stats: Dict):
        """Set activity detection statistics."""
        self.activity_stats = stats

    def set_anomaly_statistics(self, stats: Dict):
        """Set anomaly detection statistics."""
        self.anomaly_stats = stats

    def generate_text_report(self) -> str:
        """
        Generate a text-based report.

        Returns:
            Formatted text report
        """
        lines = []
        lines.append("=" * 70)
        lines.append("RELATÓRIO DE ANÁLISE DE VÍDEO")
        lines.append("Tech Challenge - FIAP - Fase 4")
        lines.append("=" * 70)
        lines.append("")

        # Video Information
        lines.append("-" * 70)
        lines.append("INFORMAÇÕES DO VÍDEO")
        lines.append("-" * 70)
        if self.video_info:
            lines.append(f"Arquivo: {self.video_info.get('video_path', 'N/A')}")
            lines.append(f"Data da Análise: {self.video_info.get('analysis_date', 'N/A')}")
            lines.append(f"Resolução: {self.video_info.get('resolution', 'N/A')}")
            lines.append(f"FPS: {self.video_info.get('fps', 'N/A')}")
            lines.append(f"Duração: {self.video_info.get('duration_formatted', 'N/A')}")
            lines.append(f"Total de Frames: {self.video_info.get('total_frames', 'N/A')}")
        lines.append("")

        # Face Detection Statistics
        lines.append("-" * 70)
        lines.append("RECONHECIMENTO FACIAL")
        lines.append("-" * 70)
        if self.face_stats:
            lines.append(f"Total de Rostos Detectados: {self.face_stats.get('total_faces_detected', 0)}")
            lines.append(f"Frames com Rostos: {self.face_stats.get('frames_with_faces', 0)}")
        else:
            lines.append("Nenhuma estatística de reconhecimento facial disponível.")
        lines.append("")

        # Emotion Analysis Statistics
        lines.append("-" * 70)
        lines.append("ANÁLISE DE EMOÇÕES")
        lines.append("-" * 70)
        if self.emotion_stats:
            lines.append(f"Total de Detecções de Emoção: {self.emotion_stats.get('total_emotion_detections', 0)}")
            dominant = self.emotion_stats.get('dominant_emotion_overall')
            if dominant:
                emotion_translation = {
                    'angry': 'Raiva', 'disgust': 'Nojo', 'fear': 'Medo',
                    'happy': 'Feliz', 'sad': 'Triste', 'surprise': 'Surpresa',
                    'neutral': 'Neutro'
                }
                lines.append(f"Emoção Predominante: {emotion_translation.get(dominant, dominant)}")

            lines.append("")
            lines.append("Distribuição de Emoções:")
            emotion_counts = self.emotion_stats.get('emotion_counts', {})
            emotion_percentages = self.emotion_stats.get('emotion_percentages', {})

            for emotion, count in sorted(emotion_counts.items(),
                                         key=lambda x: x[1], reverse=True):
                if count > 0:
                    percentage = emotion_percentages.get(emotion, 0)
                    emotion_pt = emotion_translation.get(emotion, emotion)
                    lines.append(f"  - {emotion_pt}: {count} ({percentage:.1f}%)")
        else:
            lines.append("Nenhuma estatística de emoções disponível.")
        lines.append("")

        # Activity Detection Statistics
        lines.append("-" * 70)
        lines.append("DETECÇÃO DE ATIVIDADES")
        lines.append("-" * 70)
        if self.activity_stats:
            lines.append(f"Total de Detecções de Atividade: {self.activity_stats.get('total_activity_detections', 0)}")
            dominant_activity = self.activity_stats.get('dominant_activity')
            if dominant_activity:
                activity_translation = {
                    'walking': 'Caminhando', 'standing': 'Em pé', 'sitting': 'Sentado',
                    'running': 'Correndo', 'talking': 'Conversando',
                    'using_phone': 'Usando celular', 'working': 'Trabalhando',
                    'gesturing': 'Gesticulando', 'interacting': 'Interagindo',
                    'unknown': 'Desconhecido'
                }
                lines.append(f"Atividade Predominante: {activity_translation.get(dominant_activity, dominant_activity)}")

            lines.append("")
            lines.append("Distribuição de Atividades:")
            activity_counts = self.activity_stats.get('activity_counts', {})
            activity_percentages = self.activity_stats.get('activity_percentages', {})

            for activity, count in sorted(activity_counts.items(),
                                          key=lambda x: x[1], reverse=True):
                if count > 0:
                    percentage = activity_percentages.get(activity, 0)
                    activity_pt = activity_translation.get(activity, activity)
                    lines.append(f"  - {activity_pt}: {count} ({percentage:.1f}%)")

            # Detected objects
            detected_objects = self.activity_stats.get('detected_objects', {})
            if detected_objects:
                lines.append("")
                lines.append("Objetos Detectados:")
                for obj, count in sorted(detected_objects.items(),
                                         key=lambda x: x[1], reverse=True)[:10]:
                    lines.append(f"  - {obj}: {count}")
        else:
            lines.append("Nenhuma estatística de atividades disponível.")
        lines.append("")

        # Anomaly Detection Statistics
        lines.append("-" * 70)
        lines.append("DETECÇÃO DE ANOMALIAS")
        lines.append("-" * 70)
        if self.anomaly_stats:
            total_anomalies = self.anomaly_stats.get('total_anomalies', 0)
            lines.append(f"Total de Anomalias Detectadas: {total_anomalies}")

            anomaly_types = self.anomaly_stats.get('anomaly_types', {})
            if any(v > 0 for v in anomaly_types.values()):
                lines.append("")
                lines.append("Tipos de Anomalias:")
                anomaly_translation = {
                    'sudden_movement': 'Movimento Brusco',
                    'unusual_speed': 'Velocidade Incomum',
                    'erratic_motion': 'Movimento Errático',
                    'unusual_pose': 'Postura Incomum',
                    'crowd_anomaly': 'Anomalia de Multidão',
                    'direction_change': 'Mudança Brusca de Direção'
                }
                for anomaly_type, count in sorted(anomaly_types.items(),
                                                  key=lambda x: x[1], reverse=True):
                    if count > 0:
                        anomaly_pt = anomaly_translation.get(anomaly_type, anomaly_type)
                        lines.append(f"  - {anomaly_pt}: {count}")
        else:
            lines.append("Nenhuma anomalia detectada.")
        lines.append("")

        # Summary
        lines.append("-" * 70)
        lines.append("RESUMO")
        lines.append("-" * 70)
        lines.append(f"Total de Frames Analisados: {self.video_info.get('total_frames', 0)}")
        lines.append(f"Número de Anomalias Detectadas: {self.anomaly_stats.get('total_anomalies', 0)}")
        lines.append("")
        lines.append("=" * 70)
        lines.append("FIM DO RELATÓRIO")
        lines.append("=" * 70)

        return "\n".join(lines)

    def generate_json_report(self) -> Dict:
        """
        Generate a JSON-structured report.

        Returns:
            Dictionary with all analysis results
        """
        return {
            'video_info': self.video_info,
            'face_detection': self.face_stats,
            'emotion_analysis': self.emotion_stats,
            'activity_detection': self.activity_stats,
            'anomaly_detection': self.anomaly_stats,
            'summary': {
                'total_frames_analyzed': self.video_info.get('total_frames', 0),
                'total_anomalies_detected': self.anomaly_stats.get('total_anomalies', 0),
                'dominant_emotion': self.emotion_stats.get('dominant_emotion_overall'),
                'dominant_activity': self.activity_stats.get('dominant_activity')
            }
        }

    def save_report(self, filename: str = "analysis_report") -> tuple:
        """
        Save report in both text and JSON formats.

        Args:
            filename: Base filename for the reports

        Returns:
            Tuple of (text_path, json_path)
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = f"{filename}_{timestamp}"

        # Save text report
        text_path = self.output_dir / f"{base_filename}.txt"
        text_report = self.generate_text_report()
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write(text_report)

        # Save JSON report
        json_path = self.output_dir / f"{base_filename}.json"
        json_report = self.generate_json_report()
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_report, f, indent=2, ensure_ascii=False)

        return str(text_path), str(json_path)

    def print_report(self):
        """Print the text report to console."""
        print(self.generate_text_report())
