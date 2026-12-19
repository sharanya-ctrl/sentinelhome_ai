"""Central configuration for the SentinelHome computer vision module."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CVConfig:
    """Settings shared by the person detector and live camera demo."""

    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.35
    camera_index: int = 0
    camera_backend: str = "opencv"
    image_size: int = 640
    inference_device: str = "cpu"
    window_name: str = "SentinelHome AI - Person Detection"
    show_fps: bool = True
