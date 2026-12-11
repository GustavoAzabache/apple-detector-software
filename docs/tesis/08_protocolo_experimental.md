# Protocolo experimental: CustomCNN HSV frente a RGB y referencia MobileNetV3-small

## 1. Alcance y límites

Se adapta el procedimiento, **no se ejecutan entrenamientos completos ni se selecciona ninguna configuración usando el test definitivo**. Las comprobaciones usan tensores sintéticos y un máximo de ocho imágenes del nuevo entrenamiento por ejecución smoke. Las métricas smoke no son resultados de la tesis ni estimaciones de generalización.

Se adopta el protocolo conservador de `07_particion_corregida.md`: 299 grupos de origen de imagen, 2.691 contenidos RGB activos. Los 260 grupos dudosos permanecen excluidos; los archivos originales no se modifican. Los grupos no certifican frutas físicas distintas. Persisten la limitación de procedencia/licencia y el sesgo de selección por exclusiones; no se afirma independencia biológica ni eliminación absoluta de fuga.

| Partición fija | fresh | rotten | Total imágenes | Grupos |
|---|---:|---:|---:|---:|
| train | 666 | 1215 | 1881 | 209 |
| val | 144 | 261 | 405 | 45 |
| test reservado | 144 | 261 | 405 | 45 |

Huella SHA256 del manifiesto: `bbb4b25e3a2994d65e4fb306fb9954566cf705e3e23aa73df8231c4f718ac800`.

## 2. Cambios y archivos

| Archivo | Cambio |
|---|---|
| `src/classification/train.py` | Sustituye el split por imágenes por lectura fija; entrenamiento/validación sin evaluación de test; logging, procedencia, checkpoints seguros y modo smoke. |
| `src/classification/fixed_dataset.py` | Nuevo lector del manifiesto y CSV agrupados; verifica huella, etiquetas, grupos y hashes disjuntos; carga solo filas activas y verifica bytes al leer una imagen. |
| `src/classification/architectures.py` | Configuraciones `custom_hsv` y `custom_rgb`; mismo pipeline salvo color; fábrica de modelos compartida, validación de configuración y referencia MobileNet. **Capas y forward de CustomCNN no cambian**. |
| `src/classification/experiment.py` | Semillas, pesos de clase, acumulación de loss, procedencia, checkpoints state_dict, métricas, predicciones y exportación ONNX. |
| `src/classification/evaluate.py` | Nuevo comando de evaluación independiente sin optimizador ni reentrenamiento; test requiere confirmación explícita. |
| `src/classification/classifier.py` | Carga checkpoints nuevos junto con sidecar verificado; mantiene compatibilidad explícita con modelos históricos y comprueba dimensiones. |
| `scripts/test_experimental_protocol.py` | Pruebas sintéticas, de transformaciones, CLI smoke, generación de archivos, inferencia y protecciones. |
| `docs/tesis/experimental_smoke_results.json` | Resultado de la última suite y comandos realmente ejecutados. |
| `README.md`, `run-commands.txt` | Comandos actualizados; se retiran ejemplos de entrenamiento que sobrescribían el checkpoint histórico. |

No se cambia `dataset/`, los manifiestos congelados, el generador de particiones ni los checkpoints históricos. La evaluación automática de Test y la exportación ONNX automática del antiguo train.py se retiran. `--out`, `--data` y `--val-split` del CLI anterior ya no se utilizan: se requiere un directorio experimental nuevo y un manifiesto auditado. `--seed` queda como alias exclusivamente de `--train-seed`.

## 3. Partición fija y semillas separadas

`FixedPartitions` lee `docs/tesis/split_manifest.csv` y su `split_summary.json`. Exige la huella publicada, mapeo fresh=0/rotten=1, ambas clases y ausencia de duplicados RGB activos. Comprueba intersecciones de IMG, SHA256 binario y SHA256 RGB en **todos los archivos asignados**, incluidos alias desactivados. No utiliza `StratifiedShuffleSplit`, `random_split`, ni genera nuevos índices.

Opcionalmente `--grouped-dir dataset_grouped` lee los CSV de esa carpeta y exige igualdad con las filas activas del manifiesto maestro. No se permite una carpeta arbitraria sin trazabilidad al maestro. Las rutas de imagen se resuelven respecto a `--data-root` (raíz del repositorio, no la carpeta dataset/). Tras trasladar el proyecto, se pueden indicar nuevas rutas del manifiesto y de la raíz conservando la misma huella.

- **Semilla de partición: 42**, leída del protocolo; no es un hiperparámetro de entrenamiento.
- **Semilla de entrenamiento:** `--train-seed`, afecta inicialización, shuffle y aumentos, nunca la pertenencia de imágenes.
- RNG separados para loaders train/val; workers siembran Python/NumPy a partir de PyTorch. Se fijan Python, NumPy, CPU/CUDA, cuDNN y CUBLAS. El modo determinista usa `warn_only=True`: no promete igualdad bit a bit entre hardware/versiones diferentes.
- Para una comparación pareada, RGB y HSV deben ejecutarse con las mismas semillas y parámetros. El orden y los aumentos aleatorios previos al cambio de color son idénticos para una misma semilla.

## 4. Comparación controlada de CustomCNN

| Propiedad | `custom_hsv` | `custom_rgb` |
|---|---|---|
| Arquitectura | CustomCNN original | CustomCNN original |
| Entrada | 3×128×128 | 3×128×128 |
| Escalado | canales uint8 / 255 | canales uint8 / 255 |
| Normalización ImageNet | No | No |
| Única diferencia del pipeline | Conversión Pillow RGB→HSV | Se conserva RGB |

Se mantienen Conv(3→32,3), ReLU, MaxPool(2); Conv(32→64,3), ReLU, MaxPool(2); Conv(64→128,3), ReLU, MaxPool(2); Flatten; Linear(25088→128), ReLU, Dropout(0,5), Linear(128→2). Las convoluciones no tienen padding. La salida de features es B×128×14×14; la red tiene **3.304.898 parámetros**. Ambos experimentos se inicializan desde cero. `custom` sigue siendo alias histórico de la configuración HSV128.

Pipeline compartido: componer RGBA sobre blanco → RGB → resize bilineal 128×128 → solo en entrenamiento: flip horizontal p=0,5, rotación ±15° (nearest, fondo negro) y ColorJitter brillo/contraste/saturación 0,2 → conversión HSV solo si corresponde → ToTensor float32 [0,1]. La validación y la inferencia omiten aumentos. El jitter se ejecuta **en RGB en ambos casos**.

HSV significa `PIL.Image.convert('HSV')` con H, S y V de ocho bits, divididos por 255. No se sustituye por OpenCV: su rango de H uint8 es diferente. No se utiliza el pipeline RGB224 de redes preentrenadas para la ablación CustomCNN.

## 5. Referencia MobileNet y parámetros comunes

`mobilenet` instancia **MobileNetV3-small** con pesos `MobileNet_V3_Small_Weights.DEFAULT`, reemplaza la última capa por dos logits y ajusta todos los parámetros. Se conserva como referencia, no como variante cromática de CustomCNN. En entrenamiento usa resize 256×256, crop aleatorio 224×224, flip/rotación/jitter y normalización ImageNet. Evaluación/inferencia: resize del lado menor a 256, center crop 224 y normalización media [0,485;0,456;0,406], desviación [0,229;0,224;0,225], comprobada contra el transform oficial de sus pesos. En smoke no se descargan pesos: se instancia con `pretrained=False`; no representa el rendimiento de transfer learning.

Plan inicial fijado antes de evaluar Test: 10 épocas, batch 32, Adam lr=0,001, betas=(0,9;0,999), eps=1e-8, weight_decay=0. ReduceLROnPlateau monitoriza val_acc, modo max, patience=2, factor=0,5. Sin early stopping ni ajuste de umbral. Cualquier modificación posterior se decide exclusivamente con validación y se registra como nuevo experimento.

Los pesos de CrossEntropyLoss se calculan **solo con las 1.881 filas activas del entrenamiento**: `N/(2*n_clase)`, fresh=1,412162162162162 y rotten=0,774074074074074. No se usa validación ni prueba para calcularlos. La pérdida de época se acumula como suma de pérdidas ponderadas / suma de pesos de las etiquetas: no se promedian incorrectamente medias ponderadas de lotes con composiciones diferentes.

## 6. Registro y selección preestablecida

Cada `--run-dir` debe ser nuevo. Un intento de reutilizarlo falla incluso si la ejecución anterior quedó incompleta. No se escribe en `models/apple_classifier.pt`. Dentro de una ejecución, `best.pt` se actualiza únicamente si mejora estrictamente **val_acc**; ante empate se conserva la época más temprana. Se guarda siempre la primera época, incluso si val_acc=0. No se selecciona por exactitud de test.

- `history.csv`: epoch, train_loss, train_acc, val_loss, val_acc, lr usada, lr siguiente, duración en segundos, is_best y origen de validación. Train accuracy es la observada durante ajuste con aumentos y Dropout, no una reevaluación sin aumentos.
- `training_summary.json`: mejor época, mejor val_acc, épocas completadas, huella y bandera smoke/test.
- `curves.png`: pérdida y exactitud train/val por época; no incorpora una línea de test.
- `best.pt`: state_dict, configuración embebida, SHA256 de configuración, época y métricas de selección. Se carga con `weights_only=True` y reconstrucción estricta.
- `best_config.json`: configuración completa, parámetros, semillas separadas, paths utilizados, aumentos, pesos de clase, dispositivo, fecha UTC, versiones Python/PyTorch/torchvision/NumPy/Pillow/scikit-learn/SciPy/matplotlib/OpenCV, CUDA/cuDNN, commit Git, estado dirty/untracked y SHA256 de fuentes. El commit por sí solo no describe cambios no confirmados: las huellas de código complementan la procedencia.

La carga experimental exige igualdad exacta entre sidecar y configuración embebida, huella válida, versión de preprocesamiento conocida, arquitectura/color/tamaño/normalización y orden de clases compatibles. Inferencia y evaluación reutilizan `build_transform(..., train=False)` y verifican salida 1×2. La cámara sigue entregando BGR y se convierte a RGB antes del pipeline.

Los modelos completos históricos solo se cargan desde fuentes de confianza (pickle) y emiten advertencia. Un CustomCNN histórico sin sidecar se rechaza porque sus pesos no permiten determinar RGB/HSV; no se le asigna automáticamente RGB224. Para modelos históricos no CustomCNN sin sidecar se conserva el fallback RGB224 ImageNet, con advertencia expresa de que no está verificado. Este fallback no se permite para checkpoints experimentales nuevos.

## 7. Comandos exactos (desde la raíz, PowerShell)

Los comandos de entrenamiento completo siguientes quedan preparados, **no ejecutados en esta tarea**. Mantienen los mismos hiperparámetros para la comparación RGB/HSV:

```powershell
.\env\Scripts\python.exe -B src/classification/train.py --arch custom_hsv --manifest docs/tesis/split_manifest.csv --grouped-dir dataset_grouped --train-seed 42 --epochs 10 --batch 32 --lr 0.001 --workers 0 --device auto --run-dir runs/custom_hsv128_s42_v1
.\env\Scripts\python.exe -B src/classification/train.py --arch custom_rgb --manifest docs/tesis/split_manifest.csv --grouped-dir dataset_grouped --train-seed 42 --epochs 10 --batch 32 --lr 0.001 --workers 0 --device auto --run-dir runs/custom_rgb128_s42_v1
.\env\Scripts\python.exe -B src/classification/train.py --arch mobilenet --manifest docs/tesis/split_manifest.csv --grouped-dir dataset_grouped --train-seed 42 --epochs 10 --batch 32 --lr 0.001 --workers 0 --device auto --run-dir runs/mobilenet224_s42_v1
```

MobileNet completo necesita los pesos oficiales disponibles localmente o conexión para descargarlos. No se descargaron para las pruebas. Se pueden repetir las configuraciones con semillas 43 y 44 usando nombres nuevos y sin regenerar el split. Comparar agregados pareados entre semillas solo después de ejecutar el plan; aquí no se producen esos resultados.

Evaluación independiente de validación, sin reentrenar:

```powershell
.\env\Scripts\python.exe -B src/classification/evaluate.py --checkpoint runs/custom_hsv128_s42_v1/best.pt --split val --output-dir runs/custom_hsv128_s42_v1/eval_val --device auto
.\env\Scripts\python.exe -B src/classification/evaluate.py --checkpoint runs/custom_rgb128_s42_v1/best.pt --split val --output-dir runs/custom_rgb128_s42_v1/eval_val --device auto
.\env\Scripts\python.exe -B src/classification/evaluate.py --checkpoint runs/mobilenet224_s42_v1/best.pt --split val --output-dir runs/mobilenet224_s42_v1/eval_val --device auto
```

**Solo cuando las configuraciones y decisiones queden cerradas**, evaluación final (no ejecutada):

```powershell
.\env\Scripts\python.exe -B src/classification/evaluate.py --checkpoint runs/custom_hsv128_s42_v1/best.pt --split test --confirm-final-test --output-dir runs/custom_hsv128_s42_v1/eval_test_final --device auto
.\env\Scripts\python.exe -B src/classification/evaluate.py --checkpoint runs/custom_rgb128_s42_v1/best.pt --split test --confirm-final-test --output-dir runs/custom_rgb128_s42_v1/eval_test_final --device auto
.\env\Scripts\python.exe -B src/classification/evaluate.py --checkpoint runs/mobilenet224_s42_v1/best.pt --split test --confirm-final-test --output-dir runs/mobilenet224_s42_v1/eval_test_final --device auto
```

El evaluador exige la misma huella y semilla de partición del checkpoint; rechaza cualquier checkpoint smoke sobre val/test. Los nuevos directorios de evaluación también son exclusivos. Registra `predictions.csv` con ruta relativa, IMG, etiquetas y nombres reales/predichos, prob_fresh y prob_rotten; `metrics.json`, `evaluation_config.json` y `confusion_matrix.png`. Las probabilidades son softmax no calibradas, sin ajuste de umbral con test. El argmax desempata a favor de fresh.

Métricas: accuracy, precision/recall/F1/support/specificity one-vs-rest por clase, F1 macro, balanced accuracy como media de recall por clase, specificity global con **rotten positiva**, matriz de confusión con filas reales y columnas predichas [fresh,rotten], número de errores. Denominadores cero → 0, explícitamente registrado. La unidad estadística es contenido de imagen, no fruta física; nueve variantes por grupo no son nueve individuos independientes.

Inferencia con el checkpoint y su sidecar juntos:

```powershell
.\env\Scripts\python.exe -B src/main.py --camera webcam --classifier runs/custom_hsv128_s42_v1/best.pt
```

## 8. ONNX opcional

No se exporta automáticamente. `--export-onnx` al entrenar exporta el **mejor** checkpoint y usa dummy `[1,3,input_size,input_size]`: 128 para ambas CustomCNN, 224 para MobileNet. Solo batch es dinámico en entrada y logits; opset 17, exporter clásico. Guarda un JSON con configuración, huella y forma; conversión de color/escalado/normalización quedan **fuera del grafo** y deben aplicarse según ese JSON.

El entorno no tiene el paquete opcional `onnx`; no se instaló ni se ejecutó una exportación real. La suite intercepta `torch.onnx.export` y comprueba sus dimensiones para las tres configuraciones. No se declara equivalencia numérica con ONNX Runtime. Para desplegar ONNX hace falta instalar sus dependencias y verificar después la paridad de logits con PyTorch usando muestras de entrenamiento, nunca elegir configuración con test.

## 9. Pruebas de funcionamiento

Comando de la suite:

```powershell
.\env\Scripts\python.exe -B scripts/test_experimental_protocol.py
```

La suite comprueba arquitectura original y formas, inicialización idéntica con la misma semilla, igualdad de aumentos RGB/HSV, escala [0,1], codificación Pillow HSV conocida, invariancia de las particiones al cambiar la semilla, pesos exclusivamente de train, preprocesamiento MobileNet frente al oficial, métricas frente a conteos conocidos y scikit-learn, rechazo de configuraciones incompatibles, una época smoke por configuración, recarga y evaluación en otro proceso, probabilidades/predicciones, inferencia BGR y protección contra sobrescritura. También verifica que se rechace evaluar un checkpoint smoke sobre Test antes de acceder a sus imágenes.

Cada smoke usa dos imágenes de grupos distintos por clase para ajuste y otras dos por clase, también de train, para comprobar el bucle de validación. Ambos conjuntos son disjuntos por grupo en este modo. Se etiqueta `validation_source=train_only_smoke`; no son métricas del val verdadero. Se mantienen los pesos calculados sobre el entrenamiento completo, sin leer píxeles de val/test.

**Resultado final: 10 pruebas aprobadas, 0 fallos, 0 errores, 173,701 segundos**, en CPU, Python 3.12.10, PyTorch 2.14.0+cpu y torchvision 0.29.0+cpu. Sin píxeles del val verdadero ni de test. Commit de referencia: `48ff427019b053c6da027f061dbc3ccd385550c3`, con cambios locales registrados y huellas de fuentes en cada configuración. Los artefactos completos están en `runs/protocol_smoke_a4a58a0939/`.

Resultados estrictamente funcionales (4 imágenes de train para ajuste y otras 4 de train para comprobación; una época, batch=2, semilla de entrenamiento=123, split=42, lr=0,001):

| Configuración | train_loss | train_acc | loss de comprobación | acc de comprobación | duración época (s) | mejor época |
|---|---:|---:|---:|---:|---:|---:|
| custom_hsv | 0,679466 | 0,5 | 0,645647 | 0,5 | 0,453 | 1 |
| custom_rgb | 0,745648 | 0,5 | 0,656159 | 0,5 | 0,472 | 1 |
| mobilenet sin pesos preentrenados | 0,751169 | 0,5 | 0,691326 | 0,5 | 0,554 | 1 |

La evaluación independiente de cada checkpoint sobre sus cuatro imágenes de comprobación de train produjo cuatro filas de predicción, accuracy=0,5 y dos errores, con probabilidades que suman uno. Estos números **no permiten comparar el rendimiento RGB/HSV/MobileNet** ni elegir un modelo.

Comandos de entrenamiento smoke realmente ejecutados (los tres directorios ya existen; no reutilizarlos):

```powershell
.\env\Scripts\python.exe -B src/classification/train.py --arch custom_hsv --run-dir runs/protocol_smoke_a4a58a0939/custom_hsv --train-seed 123 --batch 2 --device cpu --smoke-test
.\env\Scripts\python.exe -B src/classification/train.py --arch custom_rgb --run-dir runs/protocol_smoke_a4a58a0939/custom_rgb --train-seed 123 --batch 2 --device cpu --smoke-test
.\env\Scripts\python.exe -B src/classification/train.py --arch mobilenet --run-dir runs/protocol_smoke_a4a58a0939/mobilenet --train-seed 123 --batch 2 --device cpu --smoke-test
.\env\Scripts\python.exe -B src/classification/evaluate.py --checkpoint runs/protocol_smoke_a4a58a0939/custom_hsv/best.pt --split train --output-dir runs/protocol_smoke_a4a58a0939/custom_hsv/evaluation_train_only --device cpu --batch 2
.\env\Scripts\python.exe -B src/classification/evaluate.py --checkpoint runs/protocol_smoke_a4a58a0939/custom_rgb/best.pt --split train --output-dir runs/protocol_smoke_a4a58a0939/custom_rgb/evaluation_train_only --device cpu --batch 2
.\env\Scripts\python.exe -B src/classification/evaluate.py --checkpoint runs/protocol_smoke_a4a58a0939/mobilenet/best.pt --split train --output-dir runs/protocol_smoke_a4a58a0939/mobilenet/evaluation_train_only --device cpu --batch 2
```

Verificaciones adicionales: las **11 pruebas de regresión de particiones** (`scripts/test_group_split.py`) pasan; la comparación AST de la clase CustomCNN con `HEAD` (omitiendo únicamente docstring) confirma código ejecutable idéntico; la pérdida ponderada de época se contrastó con CrossEntropyLoss sobre cinco logits sintéticos, usando lotes de 2 y 3, con diferencia <1e-6 y accuracy=0,6; el CLI funciona también como `python -m src.classification.train --help`; `git diff --check` no detecta errores de whitespace.

Incidencias de prueba: la primera comprobación detectó un valor esperado incorrecto en el test del conteo de parámetros; se corrigió a 3.304.898 sin cambiar ninguna capa. Una primera ejecución agotó el tiempo límite del proceso de pruebas; sus artefactos parciales se conservaron en `runs/protocol_smoke_d53c51da7b/` y la ejecución completa usó otro directorio exclusivo.

Los artefactos smoke se guardan bajo `runs/protocol_smoke_<id>/` (ignorado por Git); no son checkpoints históricos ni modelos listos para producción. Los comandos exactos de cada proceso y sus salidas se guardan en `experimental_smoke_results.json`. No se ejecutaron commits ni push.
