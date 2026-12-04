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
# Requiere los manifiestos auditados; NO vuelve a separar imágenes ni evalúa Test.
# Cada --run-dir debe ser nuevo. No sobrescribe models/apple_classifier.pt.
python src/classification/train.py --arch custom_hsv --train-seed 42 --run-dir runs/custom_hsv_s42_v1
python src/classification/train.py --arch custom_rgb --train-seed 42 --run-dir runs/custom_rgb_s42_v1
python src/classification/train.py --arch mobilenet --train-seed 42 --run-dir runs/mobilenet_s42_v1

# Comprobación pequeña: SOLO ocho imágenes de entrenamiento, una época.
python src/classification/train.py --arch custom_hsv --smoke-test --batch 2 --device cpu --run-dir runs/smoke_hsv_v1

# Evaluación separada de validación, sin reentrenar (no usar un checkpoint smoke).
python src/classification/evaluate.py --checkpoint runs/custom_hsv_s42_v1/best.pt --split val --output-dir runs/custom_hsv_s42_v1/eval_val
```

Protocolo, evaluación final explícita, límites de independencia y comandos completos:
[`docs/tesis/08_protocolo_experimental.md`](docs/tesis/08_protocolo_experimental.md).
Los checkpoints nuevos incluyen `best_config.json`; para inferencia usar ambos juntos y
`--classifier runs/custom_hsv_s42_v1/best.pt`. El test final nunca se usa en las pruebas smoke.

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
