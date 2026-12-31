"""Frame checks and model-input letterboxing, independent of safety logic."""

from dataclasses import dataclass
from typing import Tuple


class InvalidFrameError(ValueError):
    """Raised when a frame cannot be processed as a BGR uint8 image."""


@dataclass(frozen=True, slots=True)
class FrameInfo:
    width: int
    height: int
    channels: int


@dataclass(frozen=True, slots=True)
class FrameTransform:
    source_width: int
    source_height: int
    input_width: int
    input_height: int
    scale: float
    pad_left: int
    pad_top: int

    def to_source_xyxy(self, bbox_xyxy: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """Map a model-input box back to source pixels, clipped to the frame."""
        x1, y1, x2, y2 = bbox_xyxy
        x1 = min(max((x1 - self.pad_left) / self.scale, 0.0), float(self.source_width))
        y1 = min(max((y1 - self.pad_top) / self.scale, 0.0), float(self.source_height))
        x2 = min(max((x2 - self.pad_left) / self.scale, 0.0), float(self.source_width))
        y2 = min(max((y2 - self.pad_top) / self.scale, 0.0), float(self.source_height))
        return x1, y1, x2, y2


def validate_frame(frame: object) -> FrameInfo:
    """Validate an OpenCV/NumPy BGR uint8 frame without importing either package."""
    if frame is None:
        raise InvalidFrameError("frame is None")
    shape = getattr(frame, "shape", None)
    if shape is None or len(shape) != 3:
        raise InvalidFrameError("frame must have shape (height, width, 3)")
    height, width, channels = shape
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (height, width, channels)):
        # NumPy integer dimensions are accepted without importing NumPy.
        try:
            height, width, channels = int(height), int(width), int(channels)
            if any(float(v) != int(v) for v in shape):
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            raise InvalidFrameError("frame dimensions must be integers") from None
    if height <= 0 or width <= 0 or channels != 3:
        raise InvalidFrameError("frame must have positive dimensions and exactly three BGR channels")
    if str(getattr(frame, "dtype", "")) != "uint8":
        raise InvalidFrameError("frame dtype must be uint8")
    return FrameInfo(width=width, height=height, channels=channels)


def compute_letterbox_transform(
    source_width: int,
    source_height: int,
    target_size: int | Tuple[int, int],
) -> FrameTransform:
    """Compute centered letterbox geometry; target tuple is (width, height)."""
    if isinstance(target_size, int):
        target_width = target_height = target_size
    else:
        target_width, target_height = target_size
    if min(source_width, source_height, target_width, target_height) <= 0:
        raise ValueError("source and target dimensions must be positive")
    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    pad_left = (target_width - resized_width) // 2
    pad_top = (target_height - resized_height) // 2
    return FrameTransform(
        source_width=source_width,
        source_height=source_height,
        input_width=target_width,
        input_height=target_height,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
    )


def preprocess_frame(
    frame: object,
    target_size: int | Tuple[int, int] = 416,
    pad_value: int = 114,
):
    """Validate, resize and center-letterbox a BGR frame using OpenCV lazily."""
    info = validate_frame(frame)
    if isinstance(pad_value, bool) or not isinstance(pad_value, int) or not 0 <= pad_value <= 255:
        raise ValueError("pad_value must be an integer from 0 to 255")
    transform = compute_letterbox_transform(info.width, info.height, target_size)
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for image resizing; install project dependencies first") from exc

    resized_width = max(1, int(round(info.width * transform.scale)))
    resized_height = max(1, int(round(info.height * transform.scale)))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    pad_right = transform.input_width - resized_width - transform.pad_left
    pad_bottom = transform.input_height - resized_height - transform.pad_top
    model_frame = cv2.copyMakeBorder(
        resized,
        transform.pad_top,
        pad_bottom,
        transform.pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    if model_frame.shape[:2] != (transform.input_height, transform.input_width):
        raise RuntimeError("preprocessing produced an unexpected output shape")
    return model_frame, transform
