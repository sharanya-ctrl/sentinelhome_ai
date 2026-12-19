"""Run the SentinelHome live person-detection demonstration."""

from computer_vision.camera import run_live_camera
from computer_vision.config import CVConfig
from computer_vision.person_detector import PersonDetector


def main() -> None:
    """Initialize the detector and start live camera inference."""
    config = CVConfig()
    print("Starting SentinelHome AI person detection.")
    print(f"Model: {config.model_path} | camera index: {config.camera_index}")
    detector = PersonDetector(config=config)
    print("YOLO model loaded. Opening camera...")
    run_live_camera(detector=detector, config=config)


if __name__ == "__main__":
    main()
