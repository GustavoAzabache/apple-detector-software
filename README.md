# Apple Detector Software

## Dataset

Descarga el siguiente archivo desde MediaFire y descomprímelo en la raíz del proyecto:

https://www.mediafire.com/file/4gss39ps84s0n9v/dataset.zip/file

```bash
# Entorno (Linux/macOS)
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```

```powershell
# Entorno (Windows)
python -m venv env
env\Scripts\activate
pip install -r requirements.txt
```

```bash
# Entrenar el modelo propio desde cero (default: --arch custom, HSV 128x128)
# Genera models/apple_classifier.pt, _config.json, _metrics.json, _report.md, _history.csv, _curves.png y _confusion_matrix.png
python src/classification/train.py

# Baselines con transfer learning (ImageNet) para comparación
python src/classification/train.py --arch mobilenet --out models/runs/mobilenet.pt
python src/classification/train.py --arch resnet18 --out models/runs/resnet18.pt
python src/classification/train.py --arch efficientnet --out models/runs/efficientnet.pt
```

```bash
# Inspeccionar dataset
python src/inspect_dataset.py
```

```bash
# Cámara nativa de la laptop
python src/main.py --camera webcam --classifier models/apple_classifier.pt
```

```bash
# Cámara USB externa
python src/main.py --camera usb --classifier models/apple_classifier.pt
```

```bash
# Video desde disco
python src/main.py --camera file --path /ruta/completa/de/tu_video.mp4 --classifier models/apple_classifier.pt
```

```powershell
# Video desde disco (Windows)
python src/main.py --camera file --path C:\ruta\completa\de\tu_video.mp4 --classifier models/apple_classifier.pt
```
