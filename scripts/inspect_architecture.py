"""Inspecciona CustomCNN sin entrenar ni leer/escribir checkpoints.

Desde cualquier directorio:
    python -B scripts/inspect_architecture.py

Escribe solamente arquitectura_capas.csv, architecture_summary.txt y
arquitectura_cnn.png en docs/tesis/ (o en --output-dir). Usa hooks nativos;
no requiere torchinfo, acceso al dataset, GPU ni conexión de red.
"""

import argparse
import csv
import hashlib
import inspect
from pathlib import Path
import platform
import re
import sys

# Evita generar bytecode al importar la arquitectura original.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "classification"))

import torch
import torch.nn as nn
import torchvision

from architectures import ARCH_CONFIG, CustomCNN, build_transform


FIELDS = [
    "orden", "capa", "tipo", "entrada", "salida", "canales_entrada",
    "canales_salida", "kernel", "stride", "padding", "dilation", "groups",
    "ceil_mode", "inplace", "in_features", "out_features", "dropout_p",
    "forma_pesos", "forma_sesgo", "parametros_pesos", "parametros_sesgo",
    "parametros", "parametros_entrenables", "elementos_salida",
    "campo_receptivo", "salto_espacial", "configuracion",
]


def shape_text(shape):
    return "×".join(str(value) for value in shape)


def pair(value):
    return value if isinstance(value, tuple) else (value, value)


def transform_text(train):
    # RGB2HSV no define __repr__; elimina direcciones de memoria no reproducibles.
    text = str(build_transform(ARCH_CONFIG["custom"], train=train))
    return re.sub(r" object at 0x[0-9A-Fa-f]+", "", text)


def inspect_model(model, sample):
    """Registra módulos hoja en orden de ejecución; no duplica contenedores."""
    rows = []
    handles = []
    receptive_field, spatial_jump = 1, 1

    def make_hook(name):
        def record(module, inputs, output):
            nonlocal receptive_field, spatial_jump
            row = dict.fromkeys(FIELDS, "")
            weight = getattr(module, "weight", None)
            bias = getattr(module, "bias", None)
            own_parameters = list(module.parameters(recurse=False))
            row.update(
                orden=len(rows) + 1,
                capa=name,
                tipo=type(module).__name__,
                entrada=shape_text(inputs[0].shape),
                salida=shape_text(output.shape),
                forma_pesos=shape_text(weight.shape) if weight is not None else "",
                forma_sesgo=shape_text(bias.shape) if bias is not None else "",
                parametros_pesos=weight.numel() if weight is not None else 0,
                parametros_sesgo=bias.numel() if bias is not None else 0,
                parametros=sum(p.numel() for p in own_parameters),
                parametros_entrenables=sum(
                    p.numel() for p in own_parameters if p.requires_grad
                ),
                elementos_salida=output.numel(),
                configuracion=module.extra_repr(),
            )
            if isinstance(module, (nn.Conv2d, nn.MaxPool2d)):
                kernel = pair(module.kernel_size)
                stride = pair(module.stride)
                padding = pair(module.padding)
                dilation = pair(module.dilation)
                row.update(
                    kernel=shape_text(kernel), stride=shape_text(stride),
                    padding=shape_text(padding), dilation=shape_text(dilation),
                )
                for axis in range(2):
                    expected = (
                        inputs[0].shape[axis + 2] + 2 * padding[axis]
                        - dilation[axis] * (kernel[axis] - 1) - 1
                    ) // stride[axis] + 1
                    if isinstance(module, nn.MaxPool2d) and module.ceil_mode:
                        raise ValueError("La comprobación requiere ceil_mode=False")
                    if output.shape[axis + 2] != expected:
                        raise AssertionError(f"Dimensión espacial incoherente: {name}")
                # Arquitectura auditada: operaciones espaciales cuadradas/simétricas.
                if any(values[0] != values[1] for values in (kernel, stride, dilation)):
                    raise ValueError("Campo receptivo escalar requiere simetría")
                receptive_field += (kernel[0] - 1) * dilation[0] * spatial_jump
                spatial_jump *= stride[0]
            if isinstance(module, nn.Conv2d):
                row.update(
                    canales_entrada=module.in_channels,
                    canales_salida=module.out_channels, groups=module.groups,
                )
                expected_parameters = (
                    module.out_channels * (module.in_channels // module.groups)
                    * module.kernel_size[0] * module.kernel_size[1]
                    + (module.out_channels if bias is not None else 0)
                )
                if row["parametros"] != expected_parameters:
                    raise AssertionError(f"Conteo convolucional incoherente: {name}")
            elif isinstance(module, nn.MaxPool2d):
                row["ceil_mode"] = module.ceil_mode
            elif isinstance(module, nn.Linear):
                row.update(in_features=module.in_features, out_features=module.out_features)
                expected_parameters = (
                    module.in_features * module.out_features
                    + (module.out_features if bias is not None else 0)
                )
                if row["parametros"] != expected_parameters:
                    raise AssertionError(f"Conteo lineal incoherente: {name}")
            elif isinstance(module, nn.Dropout):
                row["dropout_p"] = module.p
                row["inplace"] = module.inplace
            elif isinstance(module, nn.ReLU):
                row["inplace"] = module.inplace
            if output.ndim == 4:
                row.update(campo_receptivo=receptive_field, salto_espacial=spatial_jump)
            rows.append(row)
        return record

    for name, module in model.named_modules():
        if name and not list(module.children()):
            handles.append(module.register_forward_hook(make_hook(name)))
    try:
        model.eval()
        with torch.no_grad():
            logits = model(sample)
    finally:
        for handle in handles:
            handle.remove()

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if sum(row["parametros"] for row in rows) != total:
        raise AssertionError("Los módulos hoja no cubren los parámetros sin duplicación")
    if sum(row["parametros_entrenables"] for row in rows) != trainable:
        raise AssertionError("Conteo entrenable incoherente")
    if logits.shape != (sample.shape[0], 2) or not torch.isfinite(logits).all():
        raise AssertionError("La salida no contiene dos logits finitos por imagen")
    for previous, current in zip(rows, rows[1:]):
        if previous["salida"] != current["entrada"]:
            raise AssertionError("Discontinuidad en las dimensiones registradas")
    return rows, logits, total, trainable


def write_summary(path, model, sample, rows, logits, total, trainable, seed, dpi):
    counts = {
        kind: sum(isinstance(module, kind) for module in model.modules())
        for kind in (nn.Conv2d, nn.MaxPool2d, nn.Linear, nn.ReLU, nn.Flatten, nn.Dropout)
    }
    expected = {nn.Conv2d: 3, nn.MaxPool2d: 3, nn.Linear: 2}
    checks = [
        (f"{kind.__name__}: observado={counts[kind]}, esperado={value}", counts[kind] == value)
        for kind, value in expected.items()
    ]
    checks.append((f"Parámetros entrenables: observado={trainable}, esperado=3304898", trainable == 3304898))
    if not all(ok for _, ok in checks):
        raise AssertionError("La arquitectura observada difiere de la revisión esperada")
    source = ROOT / "src/classification/architectures.py"
    lines = [
        "INSPECCIÓN REAL DE CustomCNN — SIN ENTRENAMIENTO",
        "Fuente: src/classification/architectures.py",
        f"SHA256 de la fuente: {hashlib.sha256(source.read_bytes()).hexdigest()}",
        f"Python: {platform.python_version()}",
        f"PyTorch: {torch.__version__}", f"torchvision: {torchvision.__version__}",
        f"Semilla de esta inspección sintética: {seed} (no describe una corrida histórica)",
        f"Dispositivo: {sample.device}; dtype: {sample.dtype}; modo: eval; gradientes: desactivados",
        f"Entrada sintética: torch.rand, uniforme [0,1), forma {shape_text(sample.shape)}",
        "La entrada sintética no es una imagen de manzana ni acredita desempeño predictivo.",
        "No se carga el dataset, no se deserializan pesos y no se llama backward/step.",
        "", "CONFIGURACIÓN DE ENTRADA", repr(ARCH_CONFIG["custom"]),
        "Transform de entrenamiento:", transform_text(train=True),
        "Transform de validación/prueba/inferencia con sidecar custom:",
        transform_text(train=False),
        "", "MÓDULOS (contenedores mostrados, parámetros contados solo en hojas)", str(model),
        "", "CAPAS EN ORDEN DE EJECUCIÓN",
        "Capa | Tipo | Entrada -> Salida | Pesos | Sesgos | Total | Entrenables",
    ]
    for row in rows:
        lines.append(
            f"{row['orden']:02d} {row['capa']} | {row['tipo']} | "
            f"{row['entrada']} -> {row['salida']} | {row['parametros_pesos']} | "
            f"{row['parametros_sesgo']} | {row['parametros']} | {row['parametros_entrenables']}"
        )
        lines.append(f"   {row['configuracion']}")
    lines.extend([
        "", "CONTEOS OBSERVADOS",
        *(f"{kind.__name__}: {value}" for kind, value in counts.items()),
        f"Módulos hoja ejecutados: {len(rows)}",
        f"Parámetros totales: {total}", f"Parámetros entrenables: {trainable}",
        f"Parámetros no entrenables: {total - trainable}",
        f"Solo almacenamiento de parámetros float32: {sum(p.numel() * p.element_size() for p in model.parameters())} bytes",
        "", "VERIFICACIONES CONTRA LA PRIMERA REVISIÓN (tras medir)",
        *(f"{'OK' if ok else 'ERROR'}: {description}" for description, ok in checks),
        "OK: dimensiones Conv2d/MaxPool2d recalculadas con fórmula de salida.",
        "OK: parámetros Conv2d/Linear recalculados algebraicamente.",
        "OK: suma por capas coincide con model.parameters(); continuidad de dimensiones.",
        "", "SALIDA SINTÉTICA (pesos nuevos, sin aprendizaje)",
        f"Forma: {shape_text(logits.shape)}", f"Logits: {logits.tolist()}",
        f"Softmax externo ilustrativo: {torch.softmax(logits, dim=1).tolist()}",
        "Estos valores no son resultados de clasificación ni exactitud del modelo entrenado.",
        "", "INICIALIZACIÓN Y OPTIMIZADOR DE LA BIBLIOTECA LOCAL",
        f"Firma Adam: {inspect.signature(torch.optim.Adam)}",
    ])
    for kind in (nn.Conv2d, nn.Linear):
        initialization = inspect.getsource(kind.reset_parameters)
        lines.extend([
            f"{kind.__name__}.reset_parameters — {inspect.getsourcefile(kind)}:",
            initialization.rstrip(),
        ])
    lines.extend([
        "", "ARTEFACTOS",
        "arquitectura_capas.csv: una fila por módulo hoja; todas las formas incluyen lote.",
        "arquitectura_cnn.png: dimensiones sin lote en las tarjetas espaciales.",
        f"Diagrama: 12 × 17 pulgadas a {dpi} dpi = {12*dpi} × {17*dpi} píxeles.",
        "Softmax y argmax se dibujan fuera de CustomCNN; no son capas del modelo.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def draw_diagram(path, rows, total, trainable, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    # Las operaciones, dimensiones y parámetros provienen de los hooks, no de una copia de la red.
    spatial = [row for row in rows if row["capa"].startswith("features.")]
    dense = [row for row in rows if row["capa"].startswith("classifier.")]
    blocks = []
    for row in spatial:
        if row["tipo"] == "Conv2d" or not blocks:
            blocks.append([])
        blocks[-1].append(row)

    def without_batch(text):
        return text.split("×", 1)[1]

    def describe(row):
        kind = row["tipo"]
        if kind == "Conv2d":
            detail = f"{row['canales_salida']} filtros {row['kernel']}, s={row['stride']}, p={row['padding']}"
        elif kind == "MaxPool2d":
            detail = f"ventana {row['kernel']}, s={row['stride']}, p={row['padding']}"
        elif kind == "ReLU":
            detail = f"inplace={row['inplace']}"
        elif kind == "Linear":
            detail = f"{row['in_features']:,} → {row['out_features']:,}".replace(",", " ")
        elif kind == "Dropout":
            detail = f"p={row['dropout_p']} (activo solo al entrenar)"
        else:
            detail = row["configuracion"]
        dims = f"{without_batch(row['entrada'])} → {without_batch(row['salida'])}"
        return f"{kind}: {detail}\n    {dims}   |   parámetros: {row['parametros']:,}".replace(",", " ")

    fig, ax = plt.subplots(figsize=(12, 17), dpi=dpi)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.98, bottom=0.02)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 17)
    ax.axis("off")
    ax.text(6, 16.65, "CustomCNN · arquitectura implementada", ha="center", fontsize=23, weight="bold", color="#15324f")
    ax.text(6, 16.23, "Clasificación binaria del estado de conservación observable de manzanas", ha="center", fontsize=12)

    def card(top, height, title, body, color):
        x, width = 0.6, 10.8
        bottom = top - height
        ax.add_patch(FancyBboxPatch((x, bottom), width, height, boxstyle="round,pad=0.13", linewidth=1.5, edgecolor="#46627a", facecolor=color))
        ax.text(x + 0.24, top - 0.18, title, va="top", fontsize=15, weight="bold", color="#15324f")
        ax.text(x + 0.24, top - 0.57, body, va="top", fontsize=11.8, linespacing=1.55, color="#14283a")
        return bottom

    def arrow(top, bottom):
        ax.add_patch(FancyArrowPatch((6, top), (6, bottom), arrowstyle="-|>", mutation_scale=18, linewidth=1.6, color="#46627a"))

    bottom = card(15.75, 1.1, "Entrada", f"HSV de Pillow · {without_batch(rows[0]['entrada'])} · float32 en [0,1]\nLote de inspección: 1 imagen. Sin normalización ImageNet.", "#edf4fa")
    top = bottom - 0.4
    arrow(bottom - 0.13, top + 0.13)
    for index, block in enumerate(blocks, 1):
        body = "\n".join(describe(row) for row in block)
        bottom = card(top, 2.25, f"Bloque convolucional {index}", body, "#e8f3ed")
        top = bottom - 0.4
        arrow(bottom - 0.13, top + 0.13)
    bottom = card(top, 3.5, "Clasificador · salida de CustomCNN", "\n".join(describe(row) for row in dense), "#fff1dc")
    top = bottom - 0.4
    arrow(bottom - 0.13, top + 0.13)
    bottom = card(top, 1.04, "Decisión externa al modelo", "2 logits → softmax → argmax → fresh (0) / rotten (1)\nSoftmax no es una capa de CustomCNN; confianza sin calibración demostrada.", "#efeafa")
    ax.text(6, bottom - 0.4, f"Parámetros totales: {total:,}  |  Entrenables: {trainable:,}".replace(",", " "), ha="center", fontsize=14, weight="bold", color="#15324f")
    ax.text(6, bottom - 0.75, "Fuente: src/classification/architectures.py · dimensiones observadas con hooks", ha="center", fontsize=10)
    ax.text(6, bottom - 1.02, "Inspección sintética en eval(), sin entrenamiento y sin cargar checkpoints", ha="center", fontsize=10)
    fig.savefig(path, dpi=dpi, facecolor="white", metadata={"Title": "Arquitectura real de CustomCNN", "Description": "Generada con hooks; dimensiones y parámetros por capa; sin entrenamiento."})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "tesis")
    parser.add_argument("--seed", type=int, default=42, help="Solo para la inicialización/entrada sintéticas")
    parser.add_argument("--dpi", type=int, default=300, help="Resolución PNG, mínimo 300 dpi")
    args = parser.parse_args()
    if args.dpi < 300:
        parser.error("El diagrama para tesis requiere al menos 300 dpi")
    torch.manual_seed(args.seed)
    model = CustomCNN(num_classes=2).cpu()
    sample = torch.rand(1, 3, 128, 128, dtype=torch.float32)
    rows, logits, total, trainable = inspect_model(model, sample)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_summary(args.output_dir / "architecture_summary.txt", model, sample, rows, logits, total, trainable, args.seed, args.dpi)
    with (args.output_dir / "arquitectura_capas.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    draw_diagram(args.output_dir / "arquitectura_cnn.png", rows, total, trainable, args.dpi)
    print(f"CustomCNN: {len(rows)} módulos hoja; {total:,} parámetros, {trainable:,} entrenables.")
    print(f"Entrada: {shape_text(sample.shape)} -> salida: {shape_text(logits.shape)}")
    for row in rows:
        print(f"{row['capa']:14s} {row['tipo']:12s} {row['entrada']:16s} -> {row['salida']:16s} {row['parametros']:>9d}")
    print("Verificación: 3 Conv2d, 3 MaxPool2d, 2 Linear y 3304898 entrenables: OK.")
    print(f"Artefactos: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
