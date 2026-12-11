# 11B — Integración de Git y preparación del intercambio

Registro inicial UTC: 2026-12-04T17:01:08.472481+00:00. Este es un informe técnico público, no el informe completo de tesis ni una publicación del dataset. La CNN y el software son un **desarrollo conjunto de ambos investigadores**. Un autor técnico de commit no atribuye autoría intelectual exclusiva ni sustituye la autoría de la investigación.

## 1. Estado y preservación

Repositorio original: https://github.com/GustavoAzabache/apple-detector-software. Rama local: `docs/analisis-tesis`; destino propuesto: `main`. Se ejecutó `git fetch origin`; HEAD y origin/main coincidían en `48ff427019b053c6da027f061dbc3ccd385550c3`, divergencia0/0 y sin cambios remotos posteriores al base. El índice estaba vacío al inicio. No se usó pull, reset, clean, rebase destructivo o force push.

Se verificaron los archivos protegidos de11 y las huellas anteriores. Los nueve checkpoints, sidecars, manifiestos, historiales, predicciones, métricas val/Test y eficiencia permanecen intactos, al igual que Word y documentos previos. Modelo definitivo: **E2_S43, CustomCNN RGB128, semilla43, época13**,3 304 898 parámetros. Su SHA-256 es `5b6c1758846e20c2c197abdc4519fa25650d072f785b8af456b7d281f3f667a0`; sidecar `116d2c2783bd2fc6bf33cdac64d4cbdbdc7895d6f530aeaaa147e2284c54c9e0`. No se cambió selección, preprocesamiento o arquitectura.

**Aclaración posterior del investigador:** el primer E3_S42 se interrumpió voluntariamente por el traslado de la computadora, no por un fallo de código o hardware. El registro original, que en ese momento no atribuía causa, se conserva sin editar; su estado de intento incompleto no debe describirse como un defecto técnico. E3_S42_attempt02 es la corrida válida completa. No se agrega una décima corrida científica.

## 2. Autenticación y alcance de publicación

Git Credential Manager permitió autenticar `edinsonalcantara23` sin exponer ni guardar tokens en archivos del proyecto. La API de GitHub confirmó repositorio público y permisos **pull=true, push=false**. No se utilizó otra cuenta almacenada para eludir esta autorización. No se alteraron permisos del repositorio. El CLI gh no está instalado y no se reinstaló nada.

Por ello se preparará y conservará el commit local tras todas las comprobaciones; **no se hará push al original ni se creará un PR no publicado**. La sección final de este informe registrará el commit real y las verificaciones terminadas. No existe una URL de PR hasta que una cuenta autorizada publique la rama y cree el PR.

## 3. Preservación de bytes y atributos

Se mantuvo la configuración global core.autocrlf=true, pero se añadieron reglas específicas en `.gitattributes`. Los archivos experimentales modificados/nuevos que requieren SHA exacto usan **-text**: fuentes del clasificador, scripts, documentación/metadata revisada, README y comandos. No se renormalizó masivamente ningún archivo ni se modificaron sus bytes originales.

Los componentes históricos sin cambios (cámaras, detección, main, pipeline, dataset legado, requirements y documentos raíz antiguos) ya tienen blobs canónicos LF y archivos de trabajo CRLF. Se declaró **text eol=crlf** para reproducir sus bytes actuales en cualquier sistema, sin volver a agregarlos ni cambiar esos componentes. Un -text indiscriminado habría cambiado su checkout a LF y roto las huellas de esos archivos, por eso se distingue ese caso.

La política whitespace conserva blank-at-eol, blank-at-eof y space-before-tab, añadiendo cr-at-eol para reconocer CRLF legítimo; no oculta espacios finales ni modifica archivos para hacer pasar la revisión. El diff puede mostrar diferencias de EOL ya existentes frente al blob base; la clase CustomCNN conserva AST ejecutable idéntico. Se distinguen:

1. SHA-256 del archivo de trabajo original.
2. ID Git del blob (formato/algoritmo de objeto Git), distinto del SHA-256 del contenido.
3. SHA-256 de los bytes del blob preparado.
4. SHA-256 del archivo escrito mediante checkout temporal.

Para cada archivo preparado se exige igualdad de los tres SHA-256 de contenido. Para contexto legado no preparado se conserva su blob LF existente y se exige que checkout CRLF reconstruya el SHA del archivo original. Ninguna diferencia inexplicada permite avanzar al commit. Los resultados detallados se guardan privadamente en models/runs/tesis_11B/.

## 4. Exclusiones y selección conservadora

Se endureció `.gitignore` para dataset original/agrupado, entornos, pesos nuevos, ZIP/bundle, temporales/cachés, credenciales/archivos de entorno, Word, fotografías, PDF/video y metadatos privados. El informe completo y evidencias extensas permanecen locales. La carpeta docs/tesis solo admite una pequeña lista técnica pública.

De los134 candidatos de11 se escogió una lista explícita mucho menor: políticas Git, los cambios existentes de README/comandos, seis fuentes del clasificador, scripts de partición, inspección y controles necesarios para las pruebas, protocolo técnico08 y metadata agregada/selección sin rutas personales. No se publican imágenes del banco, raw manifests por imagen, dataset_grouped, manuscrito, tablas extensas ni JSON con rutas privadas. **El manifiesto maestro sigue congelado localmente** y su huella se comunica, no se elimina ni se sanea para publicarlo.

Los pesos raíz `models/apple_classifier.pt` y `yolov8n.pt` ya estaban rastreados en el historial original. No se retiraron, modificaron ni reescribieron commits antiguos; no son archivos nuevos de este commit. La exclusión por patrón no los borra retroactivamente. No se añade una licencia automáticamente ni se presume permiso de redistribuir el banco; el código desarrollado conjuntamente se integra por la autorización de los investigadores.

El código público permite revisar operadores y controles, pero la reproducción científica completa requiere los datos, manifiestos originales y artefactos privados autorizados. No se presenta un clon sin ellos como una reproducción íntegra de todos los experimentos. Los runners se conservan como código histórico de reproducibilidad; la experimentación está cerrada y no se deben ejecutar nuevos entrenamientos.

## 5. Pruebas ejecutadas

Se repitió la whitelist segura de11: **36 pruebas aprobadas**, fallos=0, errores=0. Se excluyó el smoke que entrena; Adam.step, backward, VideoCapture y acceso a imágenes no train estuvieron bloqueados. Se usó una imagen del train corregido y tensores sintéticos. La ruta puede proceder de la carpeta histórica Test, pero el guard verifica la pertenencia train del manifiesto, no el nombre antiguo.

Se comprobó AST de CustomCNN respecto al base,3 304 898 parámetros, BGR→RGB128/255 sin HSV ni normalización ImageNet, sidecar estricto, pipeline track→crop→classify→anotación con detector simulado y CLI real de webcam/USB/video. No se ejecutó YOLO/cámara real, Test ni benchmarks, y no se modificó el pipeline. Los casos negativos esperados no son fallos del software científico.

La suite completa requiere respaldos privados. En un clon público sin dataset ni checkpoint se pueden ejecutar los22 casos sintéticos de partición/runner/guardas usando los tres archivos de prueba correspondientes; no debe usarse discovery indiscriminado que incluya el smoke de entrenamiento. La copia temporal versionada se comprobará también antes de cerrar la integración.

## 6. Paquete privado y ejecución en laptop

Paquete existente verificado: `models/runs/tesis_11/integracion_E2_S43_privada.zip`,18 250 466 bytes, SHA-256 `eeb4861f92069e36699ac737dfe9ceea2c1b29feef7a8a582e3e7acec52fbb53`. CRC y SHA de todas las entradas coinciden. No se publica en GitHub. Incluye src/main.py,pipeline,camera,detector,clasificador/arquitecturas/experiment/fixed_dataset,requirements,el checkpoint y sidecar elegidos,selección,etiquetas/ficha y SHA256SUMS.json. No incluye dataset,entorno,Word ni el clasificador histórico default.

**YOLO no requiere descargar otros pesos para esta prueba:** el ZIP ya contiene yolov8n.pt, SHA `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. bytetrack.yaml corresponde al recurso de Ultralytics instalado. La instalación de dependencias sí puede necesitar red y ruedas compatibles; no se probó otra laptop ni se garantiza disponibilidad de paquetes para cualquier plataforma. CustomCNN se reconstruye desde el checkpoint y no descarga ImageNet.

Comandos para el compañero, desde la raíz **extraída** (instrucciones, no ejecutados como instalación aquí):

```powershell
py -3.12 -m venv env
.\env\Scripts\python.exe -m pip install -r requirements.txt
.\env\Scripts\python.exe -m pip check
.\env\Scripts\python.exe -c "import torch,torchvision; print(torch.__version__,torchvision.__version__)"
Get-FileHash -Algorithm SHA256 models/runs/tesis_v2/E2_S43/best.pt
Get-FileHash -Algorithm SHA256 models/runs/tesis_v2/E2_S43/best_config.json

# Cámara integrada, índice0; --classifier es obligatorio para elegir el modelo propio:
.\env\Scripts\python.exe -B src/main.py --camera webcam --classifier models/runs/tesis_v2/E2_S43/best.pt --model yolov8n.pt
# USB, índice1 por defecto; --camera-index permite corregir enumeración:
.\env\Scripts\python.exe -B src/main.py --camera usb --classifier models/runs/tesis_v2/E2_S43/best.pt --model yolov8n.pt
# Video existente, sin cambiar el modelo:
.\env\Scripts\python.exe -B src/main.py --camera file --path "C:\ruta\video.mp4" --classifier models/runs/tesis_v2/E2_S43/best.pt --model yolov8n.pt
```

Se conservan best.pt y best_config.json adyacentes sin editar. El sidecar contiene procedencia privada original: no se cambia su contenido para adaptar rutas, pues debe coincidir con lo embebido. Para predict() no se necesita el dataset original ni las rutas de entrenamiento. La prueba sintética del paquete realizada en11 verificó esa propiedad; el mismo ZIP permanece intacto. En esta revisión no se certifica hardware o iluminación real.

## 7. Guía breve para fotografías externas y cámara

Las fotografías deben ser propias o autorizadas, nuevas respecto del banco, guardadas localmente en pruebas_externas/ (ignorado). La etiqueta manual,si existe,debe provenir de un criterio visual independiente, no copiarse de la predicción. Conviene registrar sesión,fuente,iluminación,fondo,variedad conocida e ID físico cuando esté disponible. No se deben usar resultados de estas pruebas para cambiar modelo/umbral ni repetir Test. No se declara un ensayo sanitario o producción industrial.

Ejemplo ejecutable para **una fotografía individual**, desde la raíz extraída. Este bloque es una guía preparada, no una predicción externa ejecutada aquí:

```powershell
@'
from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, numpy as np
from PIL import Image
from src.classification.classifier import AppleClassifier

foto = Path(r"C:\ruta\foto_propia.png")  # Cambiar solo la entrada autorizada.
modelo = Path("models/runs/tesis_v2/E2_S43/best.pt")
with modelo.open("rb") as f:
    huella = hashlib.file_digest(f, "sha256").hexdigest()
assert huella == "5b6c1758846e20c2c197abdc4519fa25650d072f785b8af456b7d281f3f667a0"
with Image.open(foto) as im:
    im.load()
    if im.mode == "RGBA":
        rgb = Image.new("RGB", im.size, "white")
        rgb.paste(im, mask=im.getchannel("A"))
    else:
        rgb = im.convert("RGB")
clasificador = AppleClassifier(str(modelo), device="cpu")
etiqueta, score = clasificador.predict(np.array(rgb)[:, :, ::-1].copy())
ahora = datetime.now(timezone.utc)
salida = Path("pruebas_externas")
salida.mkdir(exist_ok=True)
archivo = salida / ("foto_" + ahora.strftime("%Y%m%dT%H%M%S%fZ") + ".csv")
fila = dict(fecha_utc=ahora.isoformat(), foto=str(foto), prediccion=etiqueta,
            puntuacion_softmax_clase_predicha=score, checkpoint_sha256=huella,
            etiqueta_visual_independiente="no_disponible", id_fisico="no_documentado")
with archivo.open("x", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(fila)); w.writeheader(); w.writerow(fila)
print(etiqueta, score, archivo)
'@ | .\env\Scripts\python.exe -B -
```

Para la cámara se recomienda comenzar con el comando de ventana y finalizar con q, registrando manualmente condiciones y observaciones. El software no dispone de un flag de exportación CSV de video ni se inventa uno. Si se requiere consola de detecciones,se puede usar --no-display y conservar stdout; son detecciones repetidas por frame, no frutas independientes ni probabilidad calibrada:

```powershell
New-Item -ItemType Directory -Force pruebas_externas | Out-Null
$log = "pruebas_externas/camara_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log"
.\env\Scripts\python.exe -B -u src/main.py --camera webcam --classifier models/runs/tesis_v2/E2_S43/best.pt --model yolov8n.pt --no-display 2>&1 | Tee-Object -FilePath $log
```

En modo sin ventana se interrumpe manualmente el proceso. Se deben limitar sesiones y conservar logs/fotos localmente,sin publicación automática. ByteTrack ID no certifica identidad física entre sesiones. La latencia del clasificador no es FPS del pipeline. Esta guía no implica que se hayan realizado ya pruebas reales o una evaluación externa autenticada.

## 8. Publicación pendiente y comandos condicionales

No se publica directamente a main ni se hace merge. Hay dos rutas manuales legítimas:

1. El propietario agrega como colaborador a edinsonalcantara23 y se acepta la invitación. Solo tras verificar permiso de escritura,se podrá ejecutar `git push -u origin docs/analisis-tesis`.
2. Se crea manualmente un fork en https://github.com/GustavoAzabache/apple-detector-software/fork. Si el fork creado tiene el nombre esperado,se añade el remoto y se publica allí; no se creó un fork automáticamente:

```powershell
git remote add fork https://github.com/edinsonalcantara23/apple-detector-software.git
git push -u fork docs/analisis-tesis
```

Después se abre un PR hacia GustavoAzabache/apple-detector-software:main. La descripción se prepara a partir del archivo existente,actualizando los controles que ahora se comprobaron; no se atribuye una URL de PR inexistente. No se utiliza otra cuenta almacenada para sortear permisos.

**Para obtener la rama desde el original,únicamente cuando ya esté publicada**:

```powershell
git clone --branch docs/analisis-tesis --single-branch https://github.com/GustavoAzabache/apple-detector-software.git
```

En una copia existente y limpia,se podrá fetch y crear una rama local de seguimiento con nombre disponible. Si el compañero recibe un bundle privado del commit local,puede obtenerlo sin servidor; el procedimiento y la huella se consignarán en el cierre de esta actividad.

**Para actualizar main solo DESPUÉS de un merge del PR revisado/autorizado**, instrucciones futuras no ejecutadas aquí:

```powershell
git status --short
git fetch origin
git switch main
git merge --ff-only origin/main
```

Si el estado no está limpio o no es fast-forward,se detiene y se conserva el trabajo; no se recomienda reset,pull automático o rebase destructivo. Ese comando local futuro no es un merge automático del PR y no se ejecuta durante esta integración.

## 9. Estado de los controles previos al commit

La lista exacta de archivos aceptados y sus SHA se conserva en models/runs/tesis_11B/archivos_preparados_explicitos.txt y en los recibos del índice. Se aplicará git add únicamente sobre esa lista,git diff --cached y --check,y checkout temporal. El código y los resultados científicos no se corrigen durante esas comprobaciones: cualquier discrepancia inesperada detiene el commit. El cierre siguiente registrará las comprobaciones terminadas y el SHA del commit local real.


### Incidencia de calidad del índice (resuelta sin alterar evidencia)

La primera comprobación de staging detectó un espacio final preexistente en scripts/audit_dataset.py, línea897. Se preservaron ese archivo y su SHA original, sin corregirlo ni desactivar blank-at-eol. Como no es necesario para las pruebas seleccionadas o la inferencia, se retiró solo su entrada del staging recién creado mediante `git restore --staged -- scripts/audit_dataset.py`; el archivo de trabajo no se borró ni restauró. La regla de exclusión de scripts evita publicar además generadores que contienen el informe completo. La lista se redujo a27 archivos. Se conserva el log inicial y se exige repetir diff --cached --check y los hashes antes de commit.


## 10. Comprobaciones previas terminadas

Verificación UTC: 2026-12-04T17:06:43.307173+00:00. Se prepararon exactamente **27 archivos** mediante lista explícita; ningún dataset agrupado/original, fotografía, ZIP, checkpoint nuevo, Word, informe completo o metadato con ruta personal se agregó al índice. La lista se conserva en el respaldo privado; los 134 candidatos iniciales no se trataron como autorización masiva.

`git diff --cached --check` terminó con returncode0 después de excluir el auditor congelado. Para los27 archivos preparados coinciden SHA-256 del archivo original, contenido del blob y checkout. Además, los47 archivos versionados de la copia temporal reconstruyen los bytes de trabajo, incluidos los contextos legados CRLF sin restaging. El ID Git del objeto no se confundió con el SHA-256 de contenido. No hubo normalización masiva ni diferencias inexplicadas.

Las36 pruebas seguras se aprobaron; el paquete privado existente conservó su SHA y todas las entradas. La cuenta tiene lectura y no escritura en el original: no se intentará push ni se creará PR. Se conservará el commit local con autor técnico configurado y correo GitHub noreply de la cuenta autenticada, sin cambiar la configuración global ni inventar correos de coautor. El desarrollo conjunto queda reconocido en este informe y la descripción preparada.
