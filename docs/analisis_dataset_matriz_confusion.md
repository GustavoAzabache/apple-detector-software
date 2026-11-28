# Análisis del dataset y matriz de confusión

Documento estático generado a partir de las mediciones registradas en `docs/roadmap_evaluacion_clasificador.md` (estado **[MEDIDO]**) correspondientes a la corrida de evaluación del clasificador `models/apple_classifier.pt` (MobileNetV3-small).

## 1. Composición del dataset

| Conjunto | fresh | rotten | Total |
|---|---:|---:|---:|
| Train | 2.424 | 3.248 | 5.672 |
| Test | 791 | 988 | 1.779 |
| **Total** | **3.215** | **4.236** | **7.451** |

- Proporción global: **43,1 % fresh** / **56,9 % rotten**.
- Por conjunto: Train 42,7 % fresh / 57,3 % rotten; Test 44,5 % fresh / 55,5 % rotten.

## 2. Porcentajes de división

El entrenamiento usa una división **80/20 estratificada** dentro de Train (`--val-split 0.2`, `random_state=42`, vía `StratifiedShuffleSplit`), más el conjunto **Test como holdout separado** que no participa en el ajuste ni en la selección del modelo.

| Subconjunto | Imágenes | % del total |
|---|---:|---:|
| Entrenamiento (80 % de Train) | 4.537 | 60,9 % |
| Validación (20 % de Train) | 1.135 | 15,2 % |
| Test (holdout) | 1.779 | 23,9 % |
| **Total** | **7.451** | **100 %** |

> La división 80/20 se aplica **sobre Train**; el Test (1.779 imágenes) se mantiene intacto como examen final.

## 3. ¿Está balanceado el dataset?

**Sí, está razonablemente balanceado.**

Un dataset balanceado es aquel en que las clases de la variable objetivo tienen un número similar de ejemplos, lo que evita que el modelo se incline hacia la categoría más frecuente. En este dataset:

| Clase | Imágenes | Proporción |
|---|---:|---:|
| fresh | 3.215 | 43,1 % |
| rotten | 4.236 | 56,9 % |

- Razón entre clases: **1 : 1,32** (en Train, 1 : 1,34) — ninguna clase es mayoría abrumadora.
- No es un caso extremo como el de un dataset de fraudes con 0,1 % de positivos, donde un modelo que siempre responde "no fraude" acierta el 99,9 % sin aprender nada.
- Como margen de seguridad, el entrenamiento aplica **class weights** `fresh 1,170` / `rotten 0,873` (fórmula `total / (2·cnt)`) para compensar la leve desventaja de la clase minoritaria.
- **Baseline de referencia**: el clasificador trivial de mayoría (predecir siempre "rotten") alcanzaría **55,54 %** de acierto en el Test. Todo resultado por encima de ese valor debe leerse contra esa línea.

## 4. Matriz de confusión (conjunto de Test, 1.779 imágenes)

Convención: **clase positiva = rotten**; filas = valor real, columnas = predicción.

| | Predijo fresh | Predijo rotten |
|---|---:|---:|
| **Era fresh** | 790 (TN) | 1 (FP) |
| **Era rotten** | 16 (FN) | 972 (TP) |

- **TN (verdadero negativo, fresca aceptada):** 790
- **FP (falso positivo, fresca rechazada):** 1
- **FN (falso negativo, podrida que pasó):** 16
- **TP (verdadero positivo, podrida detectada):** 972

### Métricas derivadas

| Métrica | Valor |
|---|---:|
| Accuracy global | **99,04 %** (1.762 / 1.779) |
| Exactitud balanceada | 99,13 % |
| F1 macro | 0,9903 |
| fresh — precisión / recall / F1 | 0,9801 / 0,9987 / 0,9894 |
| rotten — precisión / recall / F1 | 0,9990 / 0,9838 / 0,9913 |

### Lectura de los errores

Solo **17 errores** en 1.779 imágenes, con dirección asimétrica:

- **16 podridas clasificadas como frescas** (FN) — el error costoso en una línea de empaque, porque una manzana en mal estado pasaría sin rechazo.
- **1 fresca clasificada como podrida** (FP) — producto bueno rechazado, costo mínimo.

Los errores se concentraron en imágenes con ruido sal y pimienta, rotaciones de 60°–75° y traslaciones. La confianza media en los errores fue 0,727 frente a 0,995 en los aciertos, con un caso extremo de error emitido con confianza 0,9994 (la confianza del softmax no equivale a probabilidad de acierto).

---

*Nota: los valores de esta sección corresponden a la corrida ya registrada como [MEDIDO] en el roadmap. Al reentrenar con `python src/classification/train.py`, el script regenera automáticamente un informe actualizado en `models/apple_classifier_report.md` junto con `models/apple_classifier_metrics.json` y `models/apple_classifier_confusion_matrix.png`.*
