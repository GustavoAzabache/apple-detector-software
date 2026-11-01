from .local_camera import LocalCamera
from .file_camera import FileCamera

# Convención de índices: 0 = webcam nativa, 1 = cámara USB externa
WEBCAM_INDEX = 0
USB_INDEX = 1


def create_camera(config: dict):
    """Factory desacoplado: webcam | usb | file.

    Config reconocida:
    - webcam: cámara nativa de la laptop (índice 0 por defecto)
    - usb:    cámara externa por USB (índice 1 por defecto)
    - file:   video del filesystem (requiere 'path', opcional 'loop')
    - 'camera_index' sobreescribe el índice por defecto (webcam/usb)
    """
    cam_type = config.get("type", "webcam")

    if cam_type in ("webcam", "usb"):
        index = config.get("camera_index")
        if index is None:
            index = WEBCAM_INDEX if cam_type == "webcam" else USB_INDEX
        return LocalCamera(
            camera_index=index,
            width=config.get("width", 1280),
            height=config.get("height", 720),
            fps=config.get("fps", 30),
        )
    elif cam_type == "file":
        path = config.get("path")
        if not path:
            raise ValueError("FileCamera requiere 'path' (ruta a un video)")
        return FileCamera(path=path, loop=config.get("loop", False))
    else:
        raise ValueError(f"Tipo de cámara desconocido: {cam_type} (usa webcam | usb | file)")
