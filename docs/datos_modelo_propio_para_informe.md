# Documento de datos — Modelo propio de clasificación fresh/rotten

> **Para el modelo escritor:** este documento contiene TODOS los datos crudos, verificados y con fuente, necesarios para redactar en prosa académica la **descripción y resultados del modelo propio**, tal como se usará en todo el proceso. Cada dato trae su procedencia. Los corchetes `[¿?]` marcan dudas que deben resolverse antes de publicar. No inventes números que no estén aquí; si falta alguno, repórtalo como pendiente.
>
> **Alcance:** la comparación con la línea base de transfer learning (MobileNetV3) NO forma parte de este documento; se trata en el capítulo de discusión. No la reintroduzcas aquí.

---

## 1. Contexto del proyecto

- **Sistema:** software de inspección de manzanas en cinta transportadora (detección YOLOv8n + tracking ByteTrack + clasificación fresh/rotten), en Python 3.12, PyTorch.
- **Aporte académico:** modelo de clasificación **propio, diseñado y entrenado desde cero** (sin pesos preentrenados), integrado a un sistema híbrido cuyos demás componentes son modelos preexistentes.

---

## 2. Bloque A — Caracterización del modelo propio (descriptivo)

### 2.1 Identidad y arquitectura

| Dato | Valor | Fuente |
|---|---|---|
| Nombre interno | `CustomCNN` (módulo `src/classification/architectures.py`) | código |
| Diseño | Propio, equivalente al prototipo previo del autor (Keras→PyTorch) | código |
| Naturaleza | CNN entrenada **desde cero** (inicialización aleatoria, sin transfer learning) | `ARCH_CONFIG["custom"]["pretrained"] = False` |
| Estructura | Conv2d(3→32, 3×3) + ReLU + MaxPool2d → Conv2d(32→64) + ReLU + MaxPool → Conv2d(64→128) + ReLU + MaxPool → Flatten → Linear(128·14·14→128) + ReLU + Dropout(0.5) → Linear(128→2) | código |
| Activación de salida | logits (2 valores); softmax aplicado en inferencia | `classifier.py` |
| **Parámetros totales** | **3.304.898** (todos entrenables) | leído del checkpoint |
| Entrada | tensor 3×128×128 en **espacio de color HSV**, escala [0,1], **sin** normalización ImageNet | `build_transform(ARCH_CONFIG["custom"])` |
| Representación del color | RGB→HSV con `PIL.Image.convert("HSV")` — decisión de diseño propia del autor ("desde el color") | código |
| Salida | 2 clases: `fresh` (0) / `rotten` (1) | `dataset.py` |
| Checkpoint | `models/runs/custom_ep30.pt`, modelo completo vía `torch.save(model)` — **13.228.229 bytes (12,6 MB)** | `ls -la` |
| Sidecar | `models/runs/custom_ep30_config.json` (arch, input_size, color, hiperparámetros, versiones, timestamp) | generado por `train.py` |

### 2.2 Hiperparámetros de la corrida (los registrados en el sidecar y en `metrics.json`)

| Dato | Valor |
|---|---|
| Épocas | 30 |
| Optimizador | Adam, lr inicial 1e-3 |
| Scheduler | ReduceLROnPlateau (mode=max, patience=2, factor=0.5) — lr bajó a 5e-4 (ep.18), 2.5e-4 (ep.22), 1.25e-4 (ep.28) |
| Batch | 32 |
| Loss | CrossEntropyLoss con class weights **[1,170 / 0,873]** (fórmula `total/(2·cnt)` sobre el subset de train) |
| División | 80/20 estratificado sobre Train (`StratifiedShuffleSplit`, `random_state=42`) → **4.537 train / 1.135 val** |
| Test | **1.779** imágenes, holdout sin tocar durante el ajuste |
| Aumentación (solo train) | Resize 128×128, RandomHorizontalFlip p=0.5, RandomRotation ±15°, ColorJitter(0.2, 0.2, 0.2); luego conversión HSV |
| Normalización | ninguna (ToTensor escala a [0,1]) |
| Dispositivo | CPU (torch 2.14.0+cu130 disponible, corrida en CPU) |
| Semilla | **no fija** — pendiente T-2 del roadmap (ver §7) |

### 2.3 Dataset

| Dato | Valor |
|---|---|
| Total | **7.451 imágenes** (Train 5.672 + Test 1.779) |
| Composición | fresh 3.215 (43,1 %) / rotten 4.236 (56,9 %) → razón 1:1,32 → balanceado razonablemente |
| Train por clase | fresh 2.424 / rotten 3.248 |
| Test por clase | fresh 791 / rotten 988 |
| Formatos | PNG/JPG; RGBA colapsado a RGB con fondo blanco (`dataset.py`) |
| Baseline de mayoría en Test | 55,54 % (predecir siempre `rotten`) |

### 2.4 Entorno

Python 3.12.3 · torch 2.14.0+cu130 · torchvision 0.29.0+cu130 · numpy 2.5.3 · scikit-learn 1.9.1 · matplotlib 3.11.2 · ultralytics 8.4.150 · Hardware de la corrida: CPU (laptop) [¿confirmar modelo de CPU y RAM para el informe de hardware?]

---

## 3. Resultados de la corrida (30 épocas, desde cero)

### 3.1 Métricas principales

| Métrica | Valor |
|---|---|
| **Accuracy en Test** | **99,83 %** (1.776 / 1.779) |
| Mejor val_acc | 100,00 % (época 25) |
| Exactitud balanceada | 99,84 % [¿recomendar calcular explícitamente si se necesita?] |
| Brecha val→test (acc) | **+0,17 puntos** (1,0000 → 0,9983) |
| Pérdidas finales | train 0,0099 / val 0,0045 (sin resurgimiento → sin sobreajuste visible) |
| Época en que supera 0,99 de val_acc | 15 |
| Tiempo total de entrenamiento | **32,0 min** (1.922 s en CPU; 44–85 s/época) |

### 3.2 Matriz de confusión (Test, 1.779 imágenes; filas = real, columnas = predicho; clase positiva = rotten)

| | Predijo fresh | Predijo rotten |
|---|---:|---:|
| **Era fresh** | 790 (TN) | 1 (FP) |
| **Era rotten** | 2 (FN) | 986 (TP) |

- **TN** 790 · **FP** 1 (fresca rechazada) · **FN** 2 (podrida que pasó) · **TP** 986
- Solo **3 errores** en 1.779 imágenes; dirección favorable: 2 podridas pasaron, 1 fresca se rechazó.

### 3.3 Métricas por clase

| Clase | Precisión | Recall | F1 |
|---|---:|---:|---:|
| fresh | 0,9975 | 0,9987 | 0,9981 |
| rotten | 0,9990 | 0,9980 | 0,9985 |

### 3.4 Rendimiento (inferencia, CPU, 100 iteraciones tras calentar)

| Métrica | Valor |
|---|---|
| Latencia media | **6,85 ms/imagen** |
| Mediana | 6,79 ms |
| p95 | 7,97 ms |
| Máximo | 11,06 ms |
| Throughput | **≈146 img/s** |

### 3.5 Artefactos de esta corrida (respaldo ante jurado)

```
models/runs/custom_ep30.pt                  (checkpoint, 12,6 MB)
models/runs/custom_ep30_config.json         (config de arquitectura/sidecar)
models/runs/custom_ep30_metrics.json        (métricas machine-readable)
models/runs/custom_ep30_report.md           (informe auto-generado)
models/runs/custom_ep30_history.csv         (30 épocas: loss/acc/lr/tiempo)
models/runs/custom_ep30_curves.png          (curvas de aprendizaje)
models/runs/custom_ep30_confusion_matrix.png (gráfica de la matriz)
```

Fecha de la corrida: **2026-11-19 12:25–12:57**.

---

## 4. Dinámica de entrenamiento (del `history.csv`)

- Época 1: train_loss 0,4536 / val_acc 0,9013 (partida fuerte — la tarea es fácil para una CNN con augment).
- Convergencia rápida: val_acc ≥ 0,99 desde la época 15.
- El scheduler redujo lr en 3 pasos (1e-3 → 5e-4 → 2.5e-4 → 1.25e-4) estabilizando en el techo.
- Pérdida de validación termina en 0,0045 sin resurgimiento → **sin sobreajuste visible**; brecha val→test de solo 0,17 puntos.
- Curvas gráficas: `models/runs/custom_ep30_curves.png` (dos paneles: loss y accuracy).
- Nota: val_acc toca 1,0000 en las épocas 25, 29 y 30 — con 1.135 imágenes de validación, un 100 % es posible pero conviene discutirlo como saturación del conjunto, no como perfección del modelo.

---

## 5. Integración al sistema (verificado)

- `AppleClassifier` carga el checkpoint **y lee el sidecar `_config.json`** para reconstruir exactamente el transform HSV 128 con que se entrenó (evita la rotura silenciosa train↔inferencia, riesgo E-2 del roadmap).
- Verificado en prueba real: carga + predicción OK con el modelo propio.
- El sistema completo (YOLO + ByteTrack + clasificador) no requirió cambios: se pasa la ruta con `--classifier`.
- Comando de inferencia:
  ```bash
  python src/main.py --camera webcam --classifier models/runs/custom_ep30.pt
  ```

---

## 6. Pendientes declarados (para no exagerar claims)

| Pendiente | Impacto |
|---|---|
| Semilla fija (`--seed`) y varianza entre corridas (3 corridas) | Reproducibilidad bit-a-bit; hoy dos corridas dan números distintos |
| Group split sin fuga por identidad de manzana (F-4) | El número honesto de generalización |
| Dataset de dominio real (cinta) | Validez ecológica: los 99,83 % son de fotos "de estudio" |
| Calibración de confianza (ECE) y umbral operativo | Discusión confianza vs certeza |
| Recuento de negativos (duraznos/naranjas) | Falsos positivos del sistema |

---

## 7. Datos para tablas del informe

```csv
modelo,origen_entrada,params,epochs,test_acc,f1_macro,fn,fp,latencia_ms,tamano_pt,tiempo_train_min
custom,propio desde cero (HSV 128),3304898,30,0.9983,0.9983,2,1,6.85,12.6MB,32.0
```

---

## 8. Frases clave ya verificadas (para que el escritor las use sin inventar)

- "El modelo propio alcanzó una exactitud de 99,83 % (1.776 de 1.779) en el conjunto de prueba, con 3 errores en total."
- "La matriz de confusión registró 2 falsos negativos (manzanas podridas clasificadas como frescas) y 1 falso positivo."
- "El entrenamiento desde cero requirió 30 épocas y 32 minutos en CPU, alcanzando 0,99 de exactitud de validación en la época 15."
- "La latencia media de inferencia fue de 6,85 ms por imagen (≈146 imágenes/s) en CPU."
- "La brecha entre la mejor exactitud de validación (100,00 %) y la de prueba (99,83 %) fue de 0,17 puntos porcentuales."
- "El modelo se entrenó sin pesos preentrenados, con inicialización aleatoria y representación de la imagen en el espacio de color HSV, decisión de diseño propia orientada a resaltar las propiedades cromáticas asociadas al estado de la fruta."
- "El costo computacional del entrenamiento fue de 32 minutos en un procesador convencional, sin necesidad de aceleración por GPU."
