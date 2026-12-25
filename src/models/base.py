from dataclasses import dataclass
from typing import Protocol

from PIL.Image import Image


@dataclass(frozen=True)
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    score: float
    class_id: int = 0


class Detector(Protocol):
    def predict(self, image: Image) -> list[Detection]: ...

