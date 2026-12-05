"""Cross-platform camera and video-file capture wrapper."""

import platform
from typing import Optional, Union

import cv2

from app.logging_config import get_logger

logger = get_logger("vision.camera")


class Camera:
    """Captures frames from a webcam index or video file path."""

    def __init__(
        self,
        index: Union[int, str] = 0,
        width: int = 1280,
        height: int = 720,
        loop_video: bool = False,
    ) -> None:
        self.source = index
        self.loop_video = loop_video
        self.is_video_file = isinstance(index, str) and not str(index).isdigit()

        if self.is_video_file:
            self.cap = cv2.VideoCapture(str(index))
        else:
            cam_idx = int(index)
            if platform.system() == "Windows":
                self.cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(cam_idx)
            else:
                self.cap = cv2.VideoCapture(cam_idx)

        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {index}")

        if not self.is_video_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(
            "Opened video source=%s (requested %dx%d, actual %dx%d)",
            index,
            width,
            height,
            actual_w,
            actual_h,
        )

    def get_frame(self) -> Optional[object]:
        """Read next frame, returning None at EOF for video files."""
        ret, frame = self.cap.read()
        if not ret:
            if self.is_video_file:
                if self.loop_video:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.cap.read()
                    if ret:
                        return frame
                return None
            raise RuntimeError("Failed to read frame from camera.")
        return frame

    def release(self) -> None:
        """Release capture resources."""
        if self.cap is not None:
            self.cap.release()
            logger.info("Released video source=%s", self.source)
