from typing import Protocol, Optional
import numpy as np


class CameraSource(Protocol):
    """Abstracción desacoplada para cualquier fuente de frames."""

    def is_opened(self) -> bool:
        ...

    def read(self) -> Optional[np.ndarray]:
        """Retorna frame BGR (np.ndarray) o None si falla."""
        ...

    def release(self) -> None:
        ...

    def get_config(self) -> dict:
        ...
