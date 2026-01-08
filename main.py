#!/usr/bin/env python3
"""
Video Analysis Application
FIAP Tech Challenge - Phase 4

This application performs comprehensive video analysis including:
- Face detection and recognition
- Emotion analysis
- Activity detection
- Anomaly detection
- Automatic report generation
"""

import argparse
import cv2
import sys
from pathlib import Path
from tqdm import tqdm

from src.face_detection import FaceDetector
from src.emotion_analysis import EmotionAnalyzer
from src.activity_detection import ActivityDetector
from src.anomaly_detection import AnomalyDetector
from src.report_generator import ReportGenerator


class VideoAnalyzer:
    """
    Main video analysis class that integrates all detection modules.
    """

    def __init__(self, output_dir: str = "output"):
        """
        Initialize the video analyzer with all detection modules.

        Args:
            output_dir: Directory to save output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("Inicializando módulos de análise...")

        # Initialize detection modules
        self.face_detector = FaceDetector(min_detection_confidence=0.5)
        self.emotion_analyzer = EmotionAnalyzer()
        self.activity_detector = ActivityDetector(model_size='n', confidence=0.5)
        self.anomaly_detector = AnomalyDetector()
        self.report_generator = ReportGenerator(output_dir)

        print("Módulos inicializados com sucesso!")

    def analyze_video(self, video_path: str, output_video: bool = True,
                      frame_skip: int = 1, show_preview: bool = False) -> str:
        """
        Analyze a video file with all detection modules.

        Args:
            video_path: Path to the input video file
            output_video: Whether to save annotated output video
            frame_skip: Process every nth frame (1 = all frames)
            show_preview: Show real-time preview window

        Returns:
            Path to the generated report
        """
        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Não foi possível abrir o vídeo: {video_path}")

        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0

        print(f"\nInformações do vídeo:")
        print(f"  - Arquivo: {video_path}")
        print(f"  - Resolução: {width}x{height}")
        print(f"  - FPS: {fps:.2f}")
        print(f"  - Duração: {duration:.2f}s")
        print(f"  - Total de frames: {total_frames}")
        print(f"  - Processando a cada {frame_skip} frame(s)")

        # Set video info in report generator
        self.report_generator.set_video_info(
            video_path=video_path,
            total_frames=total_frames,
            fps=fps,
            duration=duration,
            resolution=(width, height)
        )

        # Setup output video writer
        output_writer = None
        if output_video:
            video_name = Path(video_path).stem
            output_path = self.output_dir / f"{video_name}_analyzed.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_writer = cv2.VideoWriter(
                str(output_path), fourcc, fps, (width, height)
            )
            print(f"  - Vídeo de saída: {output_path}")

        # Process frames
        frame_num = 0
        frames_processed = 0

        print("\nProcessando vídeo...")

        with tqdm(total=total_frames, desc="Analisando", unit="frame") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_num += 1
                pbar.update(1)

                # Skip frames if requested
                if frame_num % frame_skip != 0:
                    if output_writer:
                        output_writer.write(frame)
                    continue

                frames_processed += 1

                # Create a copy for annotations
                annotated_frame = frame.copy()

                # 1. Face Detection
                faces = self.face_detector.detect_faces(frame)
                annotated_frame = self.face_detector.draw_faces(
                    annotated_frame, faces
                )

                # 2. Emotion Analysis
                if faces:
                    emotions = self.emotion_analyzer.analyze_frame_emotions(
                        frame, faces
                    )
                    annotated_frame = self.emotion_analyzer.draw_emotions(
                        annotated_frame, emotions
                    )

                # 3. Activity Detection
                activities = self.activity_detector.detect_activities(frame)
                annotated_frame = self.activity_detector.draw_activities(
                    annotated_frame, activities
                )

                # 4. Anomaly Detection
                anomalies = self.anomaly_detector.detect_anomalies(
                    frame, activities, frame_num
                )
                annotated_frame = self.anomaly_detector.draw_anomalies(
                    annotated_frame, anomalies
                )

                # Add frame info overlay
                info_text = f"Frame: {frame_num}/{total_frames}"
                cv2.putText(annotated_frame, info_text, (width - 200, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Write to output video
                if output_writer:
                    output_writer.write(annotated_frame)

                # Show preview if requested
                if show_preview:
                    cv2.imshow("Video Analysis", annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\nAnálise interrompida pelo usuário.")
                        break

        # Cleanup
        cap.release()
        if output_writer:
            output_writer.release()
        if show_preview:
            cv2.destroyAllWindows()

        print(f"\nFrames processados: {frames_processed}")

        # Collect statistics and generate report
        print("\nGerando relatório...")

        self.report_generator.set_face_statistics(
            self.face_detector.get_statistics()
        )
        self.report_generator.set_emotion_statistics(
            self.emotion_analyzer.get_emotion_summary()
        )
        self.report_generator.set_activity_statistics(
            self.activity_detector.get_activity_summary()
        )
        self.report_generator.set_anomaly_statistics(
            self.anomaly_detector.get_anomaly_summary()
        )

        # Save and print report
        text_path, json_path = self.report_generator.save_report()

        print(f"\nRelatórios salvos:")
        print(f"  - Texto: {text_path}")
        print(f"  - JSON: {json_path}")

        if output_video:
            print(f"  - Vídeo: {output_path}")

        # Print report to console
        print("\n")
        self.report_generator.print_report()

        return text_path

    def reset(self):
        """Reset all detection modules for a new analysis."""
        self.face_detector.reset_statistics()
        self.emotion_analyzer.reset()
        self.activity_detector.reset()
        self.anomaly_detector.reset()


def main():
    """Main entry point for the video analysis application."""
    parser = argparse.ArgumentParser(
        description="Análise de Vídeo - FIAP Tech Challenge Fase 4",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python main.py video.mp4
  python main.py video.mp4 --output-dir results
  python main.py video.mp4 --frame-skip 2 --no-output-video
  python main.py video.mp4 --preview

Funcionalidades:
  1. Reconhecimento Facial - Identifica e marca rostos no vídeo
  2. Análise de Emoções - Detecta emoções nas expressões faciais
  3. Detecção de Atividades - Categoriza atividades realizadas
  4. Detecção de Anomalias - Identifica movimentos anômalos
  5. Geração de Relatório - Resumo automático da análise
        """
    )

    parser.add_argument(
        "video",
        help="Caminho para o arquivo de vídeo a ser analisado"
    )

    parser.add_argument(
        "--output-dir", "-o",
        default="output",
        help="Diretório para salvar os resultados (padrão: output)"
    )

    parser.add_argument(
        "--frame-skip", "-f",
        type=int,
        default=1,
        help="Processar a cada N frames (padrão: 1 = todos)"
    )

    parser.add_argument(
        "--no-output-video",
        action="store_true",
        help="Não gerar vídeo de saída anotado"
    )

    parser.add_argument(
        "--preview", "-p",
        action="store_true",
        help="Mostrar prévia em tempo real (pressione 'q' para parar)"
    )

    args = parser.parse_args()

    # Validate input video
    if not Path(args.video).exists():
        print(f"Erro: Arquivo de vídeo não encontrado: {args.video}")
        sys.exit(1)

    # Run analysis
    try:
        analyzer = VideoAnalyzer(output_dir=args.output_dir)
        analyzer.analyze_video(
            video_path=args.video,
            output_video=not args.no_output_video,
            frame_skip=args.frame_skip,
            show_preview=args.preview
        )
        print("\nAnálise concluída com sucesso!")

    except Exception as e:
        print(f"\nErro durante a análise: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
