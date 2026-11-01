# Roadmap de Evaluación del Clasificador — Tesis

**Proyecto:** Modelo basado en deep learning para la clasificación de manzanas según su estado (fresca/podrida) en cintas transportadoras.
**Objeto de este documento:** todo lo que puede (y debe) evaluarse sobre el clasificador fresh/rotten para sostener la tesis: desde cómo le llegan los datos del detector, cómo fue entrenado, desde dónde lee lo aprendido, hasta las métricas esenciales y las comparaciones académicas.
**Generado:** octubre 2026. Los valores marcados **[MEDIDO]** provienen de auditorías reales del sistema (solo lectura), no de estimaciones.

## Leyenda de estado

| Marca | Significado |
|---|---|
| **[MEDIDO]** | Ya existe un número real obtenido de la auditoría |
| **[HECHO]** | Verificado como parte, pero falta formalizarlo en artefactos |
| **[PENDIENTE]** | Por ejecutar/implementar |
| **🔥 CRÍTICO** | Si no se cubre, la defensa queda expuesta a invalidación |

## Mapa del flujo actual (contexto)

```
frame BGR (cámara)
   │
   ▼
detector.py — YOLO (clases 47/54/55 + parche alias donut/cake) + ByteTrack
   │            → Detection(bbox, tracker_id, class_id, conf)
   ▼
pipeline.py — crop = frame[y1-5 : y2+5, x1-5 : x2+5]   (padding fijo de 5 px)
   │
   ▼
classifier.py — BGR→RGB → Resize(224,224) → ToTensor → Normalize(ImageNet)
   │            → MobileNetV3-small → softmax → ("fresh"|"rotten", conf)
   ▼
pipeline.py — sobrescribe det.class_name / det.confidence (⚠️ pierde clase/conf original de YOLO) y dibuja
```

- **Entrenamiento:** `src/classification/train.py` (mobilenet_v3_small por defecto, transfer learning ImageNet).
- **Checkpoint:** `models/apple_classifier.pt` (modelo completo vía `torch.save(model)`, ~6.2 MB).
- **Lectura:** `src/classification/classifier.py` → `DEFAULT_MODEL_PATH = "models/apple_classifier.pt"` (carga obligatoria, sin fallbacks).

---

## Sección 0 — Entrada de datos: del detector al clasificador

| Paso | Descripción | Por qué es importante |
|---|---|---|
| **E-1** | **Construcción del crop**: bbox de YOLO expandida con `pad=5 px`, recorte `frame[y1:y2, x1:x2]`, descarte si `crop.size == 0`. Evaluar sensibilidad al padding (0 / 5 / 10 / 20 %) sobre accuracy. | La distribución de entrada real (crops sucios de cinta) es distinta a las fotos "de estudio" del dataset; el padding define cuánto contexto ve el clasificador. Es un parámetro gratis de ajustar sin reentrenar. |
| **E-2** | **Preprocesamiento de inferencia**: BGR→RGB, `Resize((224,224))` anisotrópico (estira crops no cuadrados), normalización ImageNet. Verificar sincronía exacta con el transform de val/test del entrenamiento. Comparar variante *stretch* vs *letterbox* (pad cuadrado). | Si entrenamiento e inferencia se desincronizan (resize, orden de canales, normalización), la precisión cae en silencio. Los crops de bbox no son cuadrados → el estiramiento afecta. |
| **E-3** | **Accuracy vs tamaño del crop**: bins por área del bbox (<32², 32–64², 64–128², >128² px). | En la cinta las manzanas entran pequeñas y lejanas; define el tamaño mínimo operativo del sistema. |
| **E-4** | **Casos degenerados**: crop 1×1 px, crop casi negro, bbox cortada por el borde del frame, crop que tras resize queda vacío. | Robustez operativa: la cinta no puede crashear. |
| **E-5** | **Tasa de llegada**: cuántas detecciones por frame pasan al clasificador y cuántas manzanas del frame **nunca llegan** (fallo del detector). Evidencia informal: 3 de 15 podridas a escala cinta no fueron detectadas por YOLO. | El clasificador solo puede clasificar lo que el detector le entrega; este número separa "error del clasificador" de "error del sistema". |
| **E-6** | **Negativos que se cuelan**: el parche alias (donut/cake → manzana) admite objetos no-manzana; el clasificador, sin clase de rechazo, responde forzosamente fresh/rotten. Caso real observado: durazno rojizo clasificado como fresca. Evaluar con un set formal de negativos (duraznos, naranjas, tomates). | Es un **falso positivo del sistema ya materializado**; su medición es un requisito de validez y un hallazgo publicado. |
| **E-7** | **Voto temporal por `tracker_id`** (pendiente #4 del sistema): hoy se clasifica cada frame; evaluar clasificación por pista con voto mayoritario o media de confianza. | El mismo objeto debe tener una decisión estable; evita el parpadeo fresh/rotten entre frames consecutivos y reduce el efecto de crops malos puntuales. |

## Sección 1 — Modelo entrenado: qué es y desde dónde se lee (trazabilidad)

| Paso | Descripción | Por qué es importante |
|---|---|---|
| **M-1** | **Identidad del checkpoint**: registrar SHA256 de `models/apple_classifier.pt` + versiones de torch/torchvision usadas. Verificar carga correcta vía `AppleClassifier` (error claro si falta o si es `state_dict`). | Sin huella ni versiones, los números de la tesis no son trazables ni reproducibles. Es la "cadena de custodia" del modelo. |
| **M-2** | **Determinismo de inferencia**: mismo checkpoint + misma imagen → misma salida (modelo en `.eval()` + `torch.no_grad()`). Probar reproducibilidad en una segunda máquina si es posible. | Validez: dos evaluaciones del mismo modelo deben dar lo mismo en cualquier equipo. |
| **M-3** | **Metadata del checkpoint**: hoy el `.pt` no lleva arquitectura, input_size, clases, métricas ni fecha. Proponer sidecar `models/apple_classifier.json` generado por `train.py`. | Trazabilidad y auto-configuración del clasificador; evita romper la sincronía train↔inferencia (ver E-2). |
| **M-4** | **Naturaleza de la salida**: softmax de 2 clases, **sin clase "desconocido"**; softmax es sobreconfiado en entradas fuera de distribución (OOD). | Marco conceptual para discutir confianza vs certeza (caso medido: error con conf 0.9994) y por qué el rechazo de no-manzanas no es tarea del clasificador. |
| **M-5** | **Heurístico desconectado**: confirmar que `_predict_heuristic` tiene 0 llamadas en el sistema y planificarlo como **experimento aparte** (baseline HSV re-conectado manualmente). | Permite la narrativa "modelo profundo vs baseline clásico" con números propios, sin contaminar el sistema principal. |

## Sección 2 — Entrenamiento: protocolo, reproducibilidad e hiperparámetros

| Paso | Descripción | Por qué es importante |
|---|---|---|
| **T-1** | **Documentar protocolo real** (hoy implementado): transfer learning ImageNet; arquitecturas disponibles `resnet18` / `mobilenet_v3_small` (default) / `efficientnet_b0`; Adam lr=1e-3; `ReduceLROnPlateau` (patience 2, factor 0.5); 10 epochs; batch 32; split 80/20 **estratificado** (seed 42); pesos de clase `w = total/(2·cnt)` → **[1.170, 0.873]**; mejor modelo por `val_acc`. | Es el capítulo de metodología: protocolo exacto, justificable y replicable. |
| **T-2** | **Semilla global** 🔥 CRÍTICO: hoy NO se fijan `torch/random/numpy` seeds → dos corridas idénticas dan números distintos. Añadir flag `--seed` y fijar inicialización, shuffle y augmentación. | Sin reproducibilidad bit-a-bit la tesis es atacable: "¿cómo reproduzco su 99 %?". Es el fix más barato y de mayor impacto. |
| **T-3** | **Curvas de entrenamiento**: guardar `history.csv` (train_loss, val_loss, val_acc, lr por epoch) y graficarlas. | Evidencia de convergencia y de ausencia de overfitting; hoy solo hay prints de consola que se pierden. |
| **T-4** | **Brecha train↔val↔test**: comparar pérdidas/accuracy finales entre los tres conjuntos. | Detectar overfitting (brecha val) y calibrar si 10 epochs subentrenan o ya convergió; decide si vale más épocas. |
| **T-5** | **Selección por validación**: registrar `val_acc` final y su relación con `test_acc`; jamás tocar Test para seleccionar. | Ética experimental: el Test es examen final, no banco de pruebas. |
| **T-6** | **Ablation de aumentación**: comparar con/sin `RandomHorizontalFlip + RandomRotation(15) + ColorJitter(0.2)` (y sin ninguna). | Cuantificar cuánto aporta cada aumento; el dataset ya trae aumentos propios (rotaciones, ruido, flips) — hay que medir si duplicar aumentos ayuda. |
| **T-7** | **Pesos de clase y balanceo**: experimento "sin pesos vs con pesos vs oversampling del Train". Reportar con F1 macro y balanced accuracy. | Blindaje directo ante la pregunta del tribunal sobre el desbalance 1:1.34. Demuestra elección fundamentada. |
| **T-8** | **Barrido de hiperparámetros**: mínimo 3 configuraciones (lr 3e-4/1e-3, epochs 10/20, batch 32/64) con misma semilla y split. | Rigor experimental + tabla de resultados del capítulo. |
| **T-9** | **Comparación de arquitecturas con protocolo idéntico**: mobilenet vs resnet18 vs efficientnet → accuracy/F1 + #parámetros + latencia. | Es **la** tabla para el relato estrella: "igual o mejor rendimiento con una fracción de los parámetros". |
| **T-10** | **Export ONNX**: verificar equivalencia ONNX≈PyTorch (mismas predicciones/max diff), medir tamaño; arreglar la línea frágil `best_model if 'best_model' in locals()` de `train.py`. | Despliegue/eficiencia; hoy la exportación puede guardar el modelo equivocado si el bloque de test falló. |
| **T-11** | **Criterio de split honesto**: diseñar aquí el *group split* por identidad de manzana (stratificado por clase) — ver Sección 4. | El número de generalización defendible nace de este diseño, no de parches posteriores. |

## Sección 3 — Evaluación sobre Test (el instrumento central)

| Paso | Descripción | Por qué es importante |
|---|---|---|
| **V-1** | **Distribución del set de evaluación** **[MEDIDO]**: Test = 1,779 (791 fresh / 988 rotten); baseline trivial de mayoría = 55.54 %. | Contextualiza toda accuracy: reportar sin baseline es débil; con baseline es metodología sólida. |
| **V-2** | **Métricas globales** **[MEDIDO]**: accuracy 99.04 % (1762/1779); balanced accuracy 99.13 %; F1 macro 0.9903. | Métricas robustas al desbalance (las que deben ir al abstract/resultados). |
| **V-3** | **Métricas por clase** **[MEDIDO]**: fresh P 0.9801 / R 0.9987 / F1 0.9894; rotten P 0.9990 / R 0.9838 / F1 0.9913. | El desempeño "real" de cada clase; permite detectar sesgos direccionales. |
| **V-4** | **Matriz de confusión** **[MEDIDO]**: `[[790, 1], [16, 972]]` (filas = real, columnas = predicho); 16 podrida→fresca (error caro), 1 fresca→podrida. | Instrumento de medición elegido por el proyecto; base de toda la discusión FP/FN. |
| **V-5** | **Análisis de errores** **[MEDIDO]**: 17 errores; concentrados en `saltandpepper` (5), rotaciones 60–75° (4), `translation` (1); confianza media en errores 0.727 vs 0.995 en aciertos; caso extremo de error con conf **0.9994**. | Capítulo de análisis cualitativo: sobreconfianza, tipos de transformación que rompen al modelo, dirección peligrosa de los fallos. |
| **V-6** | **Calibración de confianza** [PENDIENTE]: reliability diagram + ECE (error de calibración esperado) por bins de confianza. | Sustenta con datos la discusión "confianza ≠ probabilidad de acierto"; justifica umbrales operativos. |
| **V-7** | **Umbral de decisión / operating point** [PENDIENTE]: barrido de umbral sobre la confianza (¿rechazar dudosas? ¿derivar a revisión?), curva precision-recall. | Operación real en cinta: permite priorizar recall de podridas frente a falsas alarmas según el costo de cada error. |
| **V-8** | **Latencia y throughput** **[MEDIDO]**: 14.4 ms/imagen media, 13.2 ms mediana (≈70 img/s, CPU). Añadir p95 y por arquitectura. | Requisito de tiempo real; la cola de latencia (p95) es la que incumple en cinta, no la media. |
| **V-9** | **Varianza entre corridas** [PENDIENTE]: 3 reentrenamientos con misma config y semilla → media ± desviación de las métricas. | Saber si las diferencias contra baselines/antecedentes son significativas o ruido; sin esto, toda comparación es débil. |
| **V-10** | **Test de equivalencia de preproceso**: evaluar el mismo lote por el loader de `train.py` y por `AppleClassifier.predict` → predicciones idénticas en N imágenes. | Detecta roturas silenciosas de sincronía train↔inferencia (ver E-2/M-3) de forma automatizada. |

## Sección 4 — Auditoría del split y fuga de datos (hallazgo en curso)

| Paso | Descripción | Por qué es importante |
|---|---|---|
| **F-1** | **Solape a nivel imagen** **[MEDIDO]**: 783 imágenes del Test comparten nombre exacto con el Train; 75 son bit-idénticas (md5); el resto, mismo nombre con bytes regenerados. | Evidencia directa de fuga: parte del Test fue visto durante el entrenamiento. |
| **F-2** | **Solape a nivel manzana base** **[MEDIDO]**: 1,779/1,779 (100 %) tienen su manzana base ("Screen Shot…") también en Train como otra variante. | El Test actual **no contiene manzanas nuevas**: mide robustez a transformaciones, no generalización a frutas no vistas. |
| **F-3** | **Accuracy por grupo de fuga** **[MEDIDO]**: A (nombre exacto en Train, n=783) 99.74 %; B (variante de manzana vista, n=872) 98.51 %; C (original no repetida, n=124) 98.39 %. | Cuantifica cuánto infla la fuga (menos de lo temido: 0.5–1.4 pts) y demuestra que el modelo es genuinamente bueno incluso en lo menos filtrado. |
| **F-4** | **Group split por identidad** 🔥 CRÍTICO [PENDIENTE]: agrupar todas las variantes de una misma manzana del mismo lado (train **o** test); estratificado por clase; reentrenar; re-evaluar → número honesto de generalización. | Es la única forma de afirmar "el modelo generaliza a manzanas nuevas". Sin esto, el 99 % es defendible solo como robustez intra-manzana. |
| **F-5** | **Identidad de archivos `a_rXXX` / `a_fXXX`** [PENDIENTE]: no revelan su manzana base; agruparlas por similitud visual (hash perceptual / embeddings) o documentar criterio conservador. | Sin resolver esto, el group split dejaría variantes de la misma fruta repartidas entre train y test → fuga residual. |
| **F-6** | **Reporte comparativo de protocolos**: "split estándar del dataset: 99.04 % vs protocolo sin fuga por identidad: X %", con nota metodológica sobre antecedentes que usan el split estándar. | Se convierte en contribución académica: señalas un problema reproducible del dataset y ofreces el protocolo corregido. |

## Sección 5 — Robustez y validez ecológica (dominio real de cinta)

| Paso | Descripción | Por qué es importante |
|---|---|---|
| **R-1** | **Robustez controlada**: curvas accuracy vs severidad para ruido (gaussiano, sal-y-pimienta), rotaciones fuertes, blur de movimiento, brillo/contraste. | Los 17 errores medidos ya apuntan a ruido y rotación; la cinta real añade blur e iluminación variable. Anticipa el desempeño operativo. |
| **R-2** | **Dataset propio de la cinta** 🔥 CRÍTICO [PENDIENTE]: capturas reales de tu cámara/video etiquetadas por ti → accuracy en dominio real. | Validez ecológica: el Test actual es "de estudio" (fotos nítidas, fondo blanco); la tesis afirma funcionamiento en cinta. Este experimento es la prueba. |
| **R-3** | **Negativos reales**: set propio de objetos no-manzana (naranja, durazno, tomate) → tasa de falsos positivos del sistema. | Cierra el hueco del caso durazno observado; resultado publicable: "0 de N negativos generaron detección/etiqueta válida" (o el número real). |
| **R-4** | **Estabilidad temporal**: mismo objeto en frames consecutivos → consistencia de predicción (parpadeo fresh/rotten, evolución de confianza con `tracker_id`). | Una cinta necesita decisiones estables por objeto; enlaza con E-7 (voto temporal). |
| **R-5** | **Condiciones adversas**: baja iluminación, motion blur, oclusión parcial (bbox recortada), solapamiento de frutas. | Anticipa fallos operativos documentables y límites declarados de la tesis. |

## Sección 6 — Integración end-to-end (sistema completo)

| Paso | Descripción | Por qué es importante |
|---|---|---|
| **S-1** | **Descomposición del error**: sistema = f(detector × clasificador); medir cuánto error aporta cada etapa y cuánto es intersección. | Un 99 % del clasificador puede convivir con un recall de sistema mucho menor; la tesis debe reportar ambos y su relación. |
| **S-2** | **Recall de sistema formal** [PENDIENTE]: frames de escena completa con contenido conocido ("3 frescas, 2 podridas") → ¿cuántas llegan correctamente clasificadas? Medición informal previa: 3/15 podridas invisibles para YOLO. | Es **la métrica que de verdad importa** al objetivo de la tesis (que ninguna podrida pase). |
| **S-3** | **Falsa alarma de sistema**: manzanas frescas rechazadas o duplicadas; incluye negativos (E-6/R-3). | Costo operativo (rechazo de producto bueno); completa la matriz de costos FP vs FN. |
| **S-4** | **FPS del sistema completo**: YOLO + ByteTrack + clasificador por frame, con desglose de latencia por etapa. | Factibilidad en tiempo real de la cinta; el cuello de botella suele ser el detector, no el clasificador. |
| **S-5** | **Conteo por track** (si la tesis incluye conteo): manzanas únicas contadas vs duplicados/IDs fragmentados por ByteTrack. | Validez de cualquier métrica agregada (conteos, estadísticas por lote) que se derive del pipeline. |
| **S-6** | **Decisión agregada por track** (tras implementar #4): accuracy con voto temporal vs clasificación por frame. | Demuestra mejora medible del sistema por integrar tracking con clasificación. |

## Sección 7 — Eficiencia y comparación con antecedentes

| Paso | Descripción | Por qué es importante |
|---|---|---|
| **N-1** | **Costo computacional**: #parámetros totales y % congelado/entrenable; tamaño del `.pt` y `.onnx` por arquitectura. | Insustituible para el relato "**mitad de X con igual/mejor resultado**" que exige tu marco de antecedentes. |
| **N-2** | **Latencia por arquitectura** (CPU y, si existiera, GPU) y FPS teórico → manzanas/minuto procesables. | Trade-off precisión/velocidad que todo tribunal de sistemas pregunta; conecta con S-4. |
| **N-3** | **Tabla comparativa con antecedentes** 🔥 CRÍTICO: misma familia de métricas, dataset declarado, condiciones de medición; citar fuente por fila; discutir comparabilidad (incl. la fuga F-6 de esos trabajos cuando aplique). | Es la "base académica" del objetivo: tu número contra los ~80–98 % reportados, con honestidad de condiciones. |
| **N-4** | **Baselines internos controlados**: heurístico HSV (reconexión manual planificada) y, opcional, un clasificador simple de referencia entrenado idéntico. | Comparación justa dentro de tu propio dataset/protocolo: "nuestro modelo supera al baseline clásico en +X pts de F1". |

## Sección 8 — Artefactos y documentación (transversal a todo lo anterior)

| Paso | Descripción | Por qué es importante |
|---|---|---|
| **D-1** | **Por corrida experimental**: `config.json` (hiperparámetros + seed + versiones), `metrics.json` (acc, balanced acc, F1 macro, P/R/F1 por clase, matriz), `history.csv`, `confusion_matrix.png`, checklist de fuga (F-1..F-3). | Convierte cada corrida en evidencia reutilizable; sin esto los números viven solo en la consola. |
| **D-2** | **Manifest del dataset**: hash/versión congelada del dataset usado en cada corrida. | Reproducibilidad real: si el dataset cambia, las métricas dejan de ser comparables. |
| **D-3** | **Tabla maestra de resultados**: agregador de `runs/*/metrics.json` → CSV/Markdown listo para el capítulo de resultados. | La síntesis final que el jurado lee; evita transcripción manual de números. |
| **D-4** | **Registro de hardware/fecha por corrida** (CPU, RAM, tiempo total). | Contexto obligatorio para interpretar latencias y comparar con antecedentes. |

---

## Ruta de ejecución sugerida

1. **Fundaciones de medición** (barato, alto impacto): `evaluate.py` formal con D-1 + V-1..V-5, V-8, V-10 + seed global (T-2) + curvas (T-3). — *Desbloquea todo lo demás.*
2. **Honestidad del split**: F-4/F-5 (group split por identidad) → reentrenar → F-6. — *El número defendible.*
3. **Comparaciones**: T-6..T-9, V-9, N-1..N-4 (arquitecturas, aumentación, pesos, baseline heurístico). — *La tabla que sostiene la narrativa.*
4. **Sistema**: pendientes #3 y #4 (ambas confianzas, clasificación por `track_id`) + E-5/E-6 + S-1..S-4. — *El desempeño real de la cinta.*
5. **Dominio real**: R-1..R-5 con imágenes propias de la cinta. — *La prueba de validez ecológica.*
6. **Cierre**: D-2..D-4 + redacción del capítulo con la tabla maestra.

> Nota: los pasos marcados **[MEDIDO]** ya tienen números preliminares obtenidos en auditorías de solo lectura; se consideran cerrados cuando queden guardados como artefactos (D-1) dentro de una corrida reproducible con semilla fija.
