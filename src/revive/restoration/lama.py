"""Small ONNX wrapper for the pretrained LaMa image-inpainting model."""
from pathlib import Path

import cv2
import numpy as np


class LamaInpainter:
    """Run a fixed 512x512 LaMa ONNX checkpoint while preserving aspect ratio."""

    def __init__(self, model_path):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on optional runtime
            raise RuntimeError("LaMa requires the optional onnxruntime package") from exc
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"])
        self.image_name = self.session.get_inputs()[0].name
        self.mask_name = self.session.get_inputs()[1].name
        self.output_name = self.session.get_outputs()[0].name

    @staticmethod
    def _letterbox(image, size=512, interpolation=cv2.INTER_AREA):
        height, width = image.shape[:2]
        scale = min(size / width, size / height)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized = cv2.resize(image, new_size, interpolation=interpolation)
        top = (size - resized.shape[0]) // 2
        left = (size - resized.shape[1]) // 2
        if image.ndim == 2:
            canvas = cv2.copyMakeBorder(resized, top, size - resized.shape[0] - top,
                                        left, size - resized.shape[1] - left,
                                        cv2.BORDER_REFLECT_101)
        else:
            canvas = cv2.copyMakeBorder(resized, top, size - resized.shape[0] - top,
                                        left, size - resized.shape[1] - left,
                                        cv2.BORDER_REFLECT_101)
        return canvas, scale, left, top

    def inpaint(self, bgr, mask):
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("LaMa expects a uint8 BGR image")
        if mask.shape != bgr.shape[:2]:
            raise ValueError("LaMa mask must match the image dimensions")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image_512, scale, left, top = self._letterbox(rgb)
        mask_512, _, _, _ = self._letterbox(mask, interpolation=cv2.INTER_NEAREST)
        image_input = image_512.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        mask_input = (mask_512 > 0).astype(np.float32)[None, None]
        result = self.session.run(
            [self.output_name],
            {self.image_name: image_input, self.mask_name: mask_input})[0][0]
        result = np.asarray(result).transpose(1, 2, 0)
        # Published LaMa ONNX exports use [0, 1], but accept [0, 255] exports too.
        if float(result.max()) <= 1.5:
            result *= 255.0
        result = np.clip(result, 0, 255).astype(np.uint8)
        result = result[top:top + round(bgr.shape[0] * scale),
                        left:left + round(bgr.shape[1] * scale)]
        result = cv2.resize(result, (bgr.shape[1], bgr.shape[0]), cv2.INTER_CUBIC)
        result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        return np.where((mask > 0)[..., None], result, bgr)
