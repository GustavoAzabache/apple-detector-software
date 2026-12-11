"""Fixed, conservative source-image split. Never writes to dataset/.

Run with env/Scripts/python.exe -B scripts/create_group_split.py.
Existing manifests are immutable: a changed assignment/input requires a new,
explicitly versioned protocol, not a different training initialization seed.
"""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
RATIOS = (0.70, 0.15, 0.15)
SEED = 42
FIELDS = ["ruta_relativa", "clase", "etiqueta", "id_grupo", "nueva_particion",
          "incluir", "motivo_exclusion", "ruta_canonica", "sha256", "sha256_rgb"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_bytes(rows, fields=FIELDS):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: row[key] for key in fields} for row in rows)
    return stream.getvalue().encode("utf-8")


def rgb_image(path):
    with Image.open(path) as image:
        image.load()
        if image.mode == "RGBA":
            rgb = Image.new("RGB", image.size, "white")
            rgb.paste(image, mask=image.getchannel("A"))
            return rgb
        return image.convert("RGB")


def rgb_digest(image):
    h = hashlib.sha256(f"RGB:{image.width}:{image.height}:".encode())
    h.update(image.tobytes())
    return h.hexdigest()


def exclusion_reasons(rows, group_rows, pairs, registrations):
    """Quarantine whole groups; never manufacture singleton identities."""
    reasons = defaultdict(set)
    members = defaultdict(list)
    for row in rows:
        group = row["id_grupo"]
        members[group].append(row)
        if (not group or row["origen_resuelto"] != "True"
                or not row["base_verificada"] or row["legible"] != "True"):
            reasons[group].add("origen_o_lectura_no_resueltos")
    for group, values in members.items():
        if len({r["clase"] for r in values}) != 1:
            reasons[group].add("etiquetas_contradictorias")
        if any(group_rows[r["ruta_relativa"]]["origen_resuelto"] != "True" for r in values):
            reasons[group].add("origen_no_sustentado_en_tabla_grupos")
    for pair in pairs:
        if pair["id_grupo_a"] != pair["id_grupo_b"]:
            for key in ("id_grupo_a", "id_grupo_b"):
                reasons[pair[key]].add("relacion_visual_entre_bases_pendiente")
    for pair in registrations:
        if pair["soporte_geometrico_estricto"] == "True":
            for key in ("id_grupo_a", "id_grupo_b"):
                reasons[pair[key]].add("soporte_geometrico_entre_bases_pendiente")
    # An exact-content collision outside the audited grouping is not silently repaired.
    for field in ("sha256", "sha256_rgb"):
        buckets = defaultdict(list)
        for row in rows:
            buckets[row[field]].append(row)
        for values in buckets.values():
            if len({r["id_grupo"] for r in values}) > 1:
                for row in values:
                    reasons[row["id_grupo"]].add("contenido_exacto_entre_grupos_inconsistentes")
    return reasons


def stratified_assignment(groups):
    """Largest-remainder allocation per class; shuffle sorted IDs with local RNG.

    Each retained audited group has nine RGB contents in this dataset, so group
    stratification also balances images. Never optimize against model results.
    """
    rng = random.Random(SEED)
    assignment = {}
    for label in sorted(set(groups.values())):
        ids = sorted(g for g, c in groups.items() if c == label)
        if len(ids) < 3:
            raise ValueError(f"Insufficient groups for class {label}")
        rng.shuffle(ids)
        raw = [len(ids) * ratio for ratio in RATIOS]
        counts = [int(x) for x in raw]
        order = sorted(range(3), key=lambda i: (-(raw[i] - counts[i]), i))
        for index in order[:len(ids) - sum(counts)]:
            counts[index] += 1
        start = 0
        for split, count in zip(SPLITS, counts):
            for group in ids[start:start + count]:
                assignment[group] = split
            start += count
    return assignment


def make_manifest(rows, reasons):
    groups = {r["id_grupo"]: r["clase"] for r in rows if not reasons[r["id_grupo"]]}
    assignment = stratified_assignment(groups)
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["sha256_rgb"]].append(row)
    canonical = {}
    for pixel_hash, values in buckets.items():
        # Prefer a named base, then a named variant, then an anonymous alias.
        best = min(values, key=lambda r: (
            r["alias_anonimo"] == "True",
            r["patron_nombre"] != "screen_shot_sin_prefijo", r["ruta_relativa"]))
        canonical[pixel_hash] = best["ruta_relativa"]
    output = []
    for row in sorted(rows, key=lambda r: r["ruta_relativa"]):
        group = row["id_grupo"]
        path = row["ruta_relativa"]
        why = sorted(reasons[group])
        if path != canonical[row["sha256_rgb"]]:
            why.append("duplicado_rgb_exacto")
        output.append({
            **{k: row[k] for k in ("ruta_relativa", "clase", "etiqueta", "id_grupo", "sha256", "sha256_rgb")},
            "nueva_particion": assignment.get(group, "excluded"),
            "incluir": "False" if why else "True",
            "motivo_exclusion": ";".join(why),
            "ruta_canonica": canonical[row["sha256_rgb"]],
        })
    return output


def overlap_checks(rows):
    """Check ALL assigned files (including redundant aliases), not only active ones."""
    result = {}
    for field in ("id_grupo", "sha256", "sha256_rgb"):
        sets = {s: {r[field] for r in rows if r["nueva_particion"] == s} for s in SPLITS}
        result[field] = {
            f"{a}/{b}": sorted(sets[a] & sets[b])
            for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]
        }
    if any(values for pairs in result.values() for values in pairs.values()):
        raise ValueError(f"Cross-partition leakage: {result}")
    return result


def bits(values):
    return int.from_bytes(np.packbits(values.reshape(-1)).tobytes(), "big")


def perceptual(gray32, gray9):
    low = dctn(gray32, type=2, norm="ortho")[:8, :8]
    return bits(low > np.median(low)), bits(gray9[:, 1:] > gray9[:, :-1])


class BKTree:
    def __init__(self):
        self.root = None

    def add(self, value, index):
        if self.root is None:
            self.root = (value, [index], {})
            return
        node = self.root
        while True:
            distance = (node[0] ^ value).bit_count()
            if not distance:
                node[1].append(index)
                return
            if distance not in node[2]:
                node[2][distance] = (value, [index], {})
                return
            node = node[2][distance]

    def query(self, value, radius):
        stack = [self.root] if self.root else []
        while stack:
            node = stack.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= radius:
                for index in node[1]:
                    yield index, distance
            stack.extend(child for edge, child in node[2].items()
                         if distance - radius <= edge <= distance + radius)


def residual_scan(rows, features):
    """Fresh exhaustive threshold search, four orientations, unique active RGBs."""
    tree = BKTree()
    candidates = []
    for i, row in enumerate(rows):
        gray32, gray9 = features[row["sha256_rgb"]]
        ph, dh = perceptual(gray32, gray9)
        found = {}
        transforms = (lambda a: a, np.fliplr, np.flipud, lambda a: np.flipud(np.fliplr(a)))
        for name, transform in zip(("identity", "horizontal", "vertical", "180"), transforms):
            query_ph, query_dh = perceptual(transform(gray32), transform(gray9))
            for previous, distance in tree.query(query_ph, 6):
                other = rows[previous]
                if row["nueva_particion"] == other["nueva_particion"]:
                    continue
                other_dh = features[other["sha256_rgb"]][2]
                dh_distance = (other_dh ^ query_dh).bit_count()
                if dh_distance <= 10:
                    found.setdefault(previous, {
                        "ruta_a": other["ruta_relativa"], "ruta_b": row["ruta_relativa"],
                        "grupo_a": other["id_grupo"], "grupo_b": row["id_grupo"],
                        "phash_distance": distance, "dhash_distance": dh_distance,
                        "orientation_b": name, "decision": "pendiente_revision_no_declarar_independencia",
                    })
        candidates.extend(found.values())
        features[row["sha256_rgb"]] = (gray32, gray9, dh)
        tree.add(ph, i)
    return candidates


def counts(rows):
    output = {}
    for split in (*SPLITS, "excluded"):
        output[split] = {}
        for label in ("fresh", "rotten"):
            subset = [r for r in rows if r["nueva_particion"] == split and r["clase"] == label]
            active = [r for r in subset if r["incluir"] == "True"]
            output[split][label] = {
                "source_files": len(subset), "active_images": len(active),
                "groups": len({r["id_grupo"] for r in subset}),
                "active_groups": len({r["id_grupo"] for r in active}),
                "unique_rgb": len({r["sha256_rgb"] for r in subset}),
                "redundant_rgb_copies": len(subset) - len({r["sha256_rgb"] for r in subset}),
            }
    return output


def report(summary, verification):
    lines = ["# Protocolo fijo de partición corregida por origen de imagen", "",
             "## 1. Alcance y evidencia", "",
             "Se conserva `dataset/` sin cambios. Se utilizan los componentes IMG de la auditoría "
             "`06_auditoria_dataset.md`, sustentados por igualdad exacta o transformación contrastada. "
             "No son identificadores de frutas físicas ni certificados de autoría, sesión o licencia.", "",
             "## 2. Cuarentena conservadora", "",
             "No se crean identidades nuevas para procedencia desconocida. Se excluye el grupo completo "
             "si carece de origen/base/lectura resueltos, tiene etiquetas contradictorias, inconsistencias "
             "de contenido exacto entre grupos, o participa en cualquier candidato perceptual entre bases "
             "distintas o soporte geométrico estricto de la auditoría. No se fusionan grupos por similitud. "
             "Los motivos por archivo quedan en el manifiesto; `excluded` no es una partición de entrenamiento.", "",
             f"Grupos excluidos: **{summary['excluded_groups']}**; archivos excluidos por cuarentena: "
             f"**{summary['quarantined_files']}**. Grupos admitidos: **{summary['active_groups']}**; "
             f"contenidos RGB activos: **{summary['active_images']}**.", "",
             "La exclusión de bases visualmente parecidas induce sesgo de selección y reduce cobertura, "
             "diversidad y tamaño efectivo. No equivale a errores de etiqueta confirmados. El protocolo "
             "principal evalúa este subconjunto conservador, no todo el banco ni frutas independientes. "
             "Reincorporar casos exige revisión documentada y una nueva versión explícita del protocolo, "
             "nunca modificar silenciosamente el test publicado.", "",
             "## 3. Duplicados y unidad de partición", "",
             "Se identifican SHA256 de archivo y SHA256 de RGB completo (dimensiones incluidas, "
             "composición RGBA sobre blanco como el loader). Se conserva un representante por RGB exacto: "
             "preferir base nominal, después variante con nombre, después alias; desempate por ruta "
             "lexicográfica. Todas las copias y variantes heredan la partición de su grupo, pero las copias "
             "redundantes tienen `incluir=False` y no se cargan. Los originales no se borran. Las variantes "
             "no idénticas se conservan juntas, sin contarlas como frutas independientes.", "",
             f"Copias RGB excedentes en el banco completo: **{summary['redundant_rgb_copies_total']}**. "
             f"Copias redundantes desactivadas dentro de grupos admitidos: **{summary['inactive_duplicates_in_assigned_groups']}**.", "",
             "## 4. Estratificación y congelación", "",
             "Semilla de partición fija **42**. Por clase se ordenan los IMG, se barajan con un RNG local "
             "y se asignan 70/15/15 mediante restos mayores (desempate train/val/test). No se usa la "
             "partición Train/Test antigua ni resultados de modelos. La asignación es por grupos indivisibles. "
             "En esta ejecución cada grupo admitido aporta nueve contenidos RGB; por ello las proporciones "
             "por imágenes coinciden con las de grupos, salvo redondeo.", "",
             "La semilla de inicialización del entrenamiento NO interviene en esta asignación. Los experimentos "
             "deben leer los CSV congelados; no usar random_split ni volver a separar. Test queda reservado "
             "para evaluación final y validación para selección de hiperparámetros. No se entrenó ninguna red "
             "ni se modificó la arquitectura o el entrenamiento existente.", "",
             "## 5. Conteos", "",
             "`Archivos` incluye copias desactivadas; `Activas` cuenta contenidos seleccionados; "
             "`Grupos` cuenta unidades de origen auditadas, no individuos biológicos.", "",
             "| Partición | Clase | Archivos | Activas | Grupos | RGB únicos |",
             "|---|---|---:|---:|---:|---:|"]
    for split, labels in summary["counts"].items():
        for label, c in labels.items():
            lines.append(f"| {split} | {label} | {c['source_files']} | {c['active_images']} | {c['groups']} | {c['unique_rgb']} |")
    lines.extend(["", "Proporciones efectivas (solo imágenes activas):", ""])
    for split, ratio in summary["actual_ratios"].items():
        lines.append(f"- {split}: {ratio:.4%}.")
    lines.extend(["", "## 6. Verificación de fuga y revisión visual residual", "",
                  "Se recalcularon SHA256 binarios y RGB de todos los originales y se contrastaron con el "
                  "inventario auditado. Se verificaron las intersecciones de grupos y ambos hashes en "
                  "**todos** los archivos asignados, incluidas sus copias desactivadas: cero compartidos.", "",
                  "Se revisaron programáticamente todos los pares perceptuales y registros geométricos "
                  "de la auditoría frente a la nueva asignación. Además se repitió desde los píxeles una "
                  "búsqueda exhaustiva por umbrales sobre todos los RGB activos: pHash64 ≤6 y dHash64 ≤10, "
                  "identidad, flip horizontal, vertical y giro 180°. No se limita a comparar bases ni se "
                  "trunca la lista. Los candidatos entre bases conocidas se excluyeron previamente, "
                  "no se adjudicaron como identidades por inspección humana.", "",
                  f"Candidatos visuales residuales entre particiones: **{len(verification['residual_visual_candidates'])}**. "
                  "El detalle, umbrales, alcance y resultados están en `leakage_verification.json`.", "",
                  "**No se afirma eliminación completa de fuga.** Cero grupos/hashes compartidos demuestra "
                  "separación respecto de la evidencia auditada; cero candidatos bajo estos descriptores "
                  "no descarta otros recortes, vistas, sesiones o la misma fruta física. No hubo revisión "
                  "humana exhaustiva ni autenticación de procedencia externa. Para evaluar independencia "
                  "biológica hacen falta metadatos de captura o un nuevo banco prospectivo.", "",
                  "## 7. Uso y reproducción", "", "```powershell",
                  r".\env\Scripts\python.exe -B scripts/create_group_split.py",
                  r".\env\Scripts\python.exe -B scripts/create_group_split.py --verify-only",
                  "```", "",
                  "`docs/tesis/split_manifest.csv` contiene todos los originales, etiqueta, IMG, nueva "
                  "partición, hashes, representante y motivos de exclusión. `dataset_grouped/train.csv`, "
                  "`val.csv` y `test.csv` contienen solo filas activas y apuntan a las imágenes originales "
                  "mediante rutas relativas a la raíz del repositorio. No duplican imágenes.", "",
                  "El adaptador `scripts/grouped_dataset.py` permite cargar una partición con "
                  "`GroupedAppleDataset('train', transform=...)`, con la misma salida (RGB, etiqueta, ruta) "
                  "del loader anterior. No se ha cambiado el pipeline antiguo: usarlo con Train/Test "
                  "seguiría empleando la separación contaminada. En experimentos futuros hay que adoptar "
                  "explícitamente el adaptador y registrar el SHA256 del manifiesto.", "",
                  "Una ejecución posterior solo verifica los resultados existentes; rechaza cambios de "
                  "datos, entradas, código o asignaciones. `--verify-only` no escribe artefactos. Guardar "
                  "manifiestos, JSON, código y figura juntos para versionar este protocolo.", "",
                  f"SHA256 del manifiesto congelado: `{summary['manifest_sha256']}`.", "",
                  "![Distribución corregida](figuras/distribucion_dataset_corregido.png)", ""])
    return "\n".join(lines).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Recompute and compare; write nothing")
    args = parser.parse_args()
    docs = ROOT / "docs/tesis"
    inputs = [docs / name for name in (
        "06_auditoria_dataset.md", "dataset_inventory.csv", "grupos_manzanas.csv",
        "duplicados_exactos.csv", "duplicados_perceptuales.csv", "dataset_audit_summary.json",
        "figuras/dataset/registro_geometrico_candidatos.csv")]
    input_hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs}
    rows = read_csv(inputs[1])
    paths = [r["ruta_relativa"] for r in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate inventory paths")
    actual_paths = {p.relative_to(ROOT).as_posix() for p in (ROOT / "dataset").rglob("*")
                    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}}
    if actual_paths != set(paths):
        raise ValueError("Dataset coverage differs from audited inventory")
    group_rows = {r["ruta_relativa"]: r for r in read_csv(inputs[2])}
    if set(group_rows) != set(paths) or any(group_rows[r["ruta_relativa"]]["id_grupo"] != r["id_grupo"] for r in rows):
        raise ValueError("Group table disagrees with inventory")
    pairs = read_csv(inputs[4])
    registrations = read_csv(inputs[6])
    reasons = exclusion_reasons(rows, group_rows, pairs, registrations)
    manifest = make_manifest(rows, reasons)
    overlaps = overlap_checks(manifest)
    active = [r for r in manifest if r["incluir"] == "True"]
    active_hashes = {r["sha256_rgb"] for r in active}
    features = {}
    print(f"Verifying bytes and RGB for {len(rows)} original files...", flush=True)
    for row in rows:
        path = ROOT / row["ruta_relativa"]
        if not path.resolve().is_relative_to((ROOT / "dataset").resolve()):
            raise ValueError(f"Path outside original dataset: {path}")
        if digest(path) != row["sha256"]:
            raise ValueError(f"Binary hash mismatch: {path}")
        image = rgb_image(path)
        if rgb_digest(image) != row["sha256_rgb"]:
            raise ValueError(f"Decoded RGB mismatch: {path}")
        if row["sha256_rgb"] in active_hashes and row["sha256_rgb"] not in features:
            gray = image.convert("L")
            features[row["sha256_rgb"]] = (
                np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64),
                np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.float64))
    audit = json.loads(inputs[5].read_text(encoding="utf-8"))
    dataset_hash = hashlib.sha256("\n".join(f"{r['ruta_relativa']}\t{r['sha256']}" for r in rows).encode()).hexdigest()
    if dataset_hash != audit["dataset_manifest_sha256"]:
        raise ValueError("Dataset fingerprint disagrees with audit")
    print(f"Independent residual visual scan: {len(active)} unique contents...", flush=True)
    residual = residual_scan(active, features)
    assignment = {r["id_grupo"]: r["nueva_particion"] for r in manifest}
    known_cross = [p for p in pairs if assignment[p["id_grupo_a"]] in SPLITS
                   and assignment[p["id_grupo_b"]] in SPLITS
                   and assignment[p["id_grupo_a"]] != assignment[p["id_grupo_b"]]]
    if known_cross or residual:
        raise ValueError(f"Unresolved residual visual candidates: audit={len(known_cross)}, fresh={residual}")
    # A final binary pass also catches source changes during the scan.
    if any(digest(ROOT / r["ruta_relativa"]) != r["sha256"] for r in rows):
        raise ValueError("Original data changed during verification")
    verification = {
        "schema_version": 1, "binary_and_rgb_recomputed_files": len(rows),
        "original_integrity_before_and_after": True, "audit_dataset_sha256": dataset_hash,
        "overlaps_all_assigned_files": overlaps, "no_shared_groups": True,
        "no_shared_binary_hashes": True, "no_shared_rgb_hashes": True,
        "audited_perceptual_pairs_reviewed": len(pairs),
        "audited_geometric_pairs_reviewed": len(registrations),
        "audited_perceptual_cross_partition_candidates": len(known_cross),
        "fresh_visual_scan": {"unique_contents": len(active), "phash64_max": 6, "dhash64_max": 10,
                              "orientations": ["identity", "horizontal", "vertical", "180"],
                              "search": "exhaustive_within_thresholds_BK_tree_no_truncation"},
        "residual_visual_candidates": residual,
        "human_exhaustive_review": False, "physical_fruit_independence_certified": False,
        "complete_leakage_elimination_claimed": False,
        "limitations": ["Physical fruit and capture-session identity unknown",
                        "Thresholded perceptual hashes cannot exclude every visual relationship",
                        "Conservative exclusions induce selection bias; original license unresolved"],
    }
    manifest_data = csv_bytes(manifest)
    summary = {
        "schema_version": 1, "protocol": "conservative_source_image_v1", "split_seed": SEED,
        "training_seed_independent": True, "target_ratios": dict(zip(SPLITS, RATIOS)),
        "counts": counts(manifest), "original_files": len(rows),
        "original_groups": len({r['id_grupo'] for r in rows}),
        "excluded_groups": len({r['id_grupo'] for r in manifest if r['nueva_particion'] == 'excluded'}),
        "quarantined_files": sum(r['nueva_particion'] == 'excluded' for r in manifest),
        "active_images": len(active), "active_groups": len({r['id_grupo'] for r in active}),
        "redundant_rgb_copies_total": len(rows) - len({r['sha256_rgb'] for r in rows}),
        "inactive_duplicates_in_assigned_groups": sum(r['incluir'] == 'False' and r['nueva_particion'] in SPLITS for r in manifest),
        "actual_ratios": {s: sum(r['nueva_particion'] == s for r in active) / len(active) for s in SPLITS},
        "retained_unique_contents_per_group": dict(sorted(Counter(Counter(r['id_grupo'] for r in active).values()).items())),
        "manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
        "dataset_manifest_sha256": dataset_hash, "input_sha256": input_hashes,
        "script_sha256": digest(Path(__file__)),
        "deduplication": "one representative per exact decoded RGB; base, named variant, alias, path",
        "allocation": "class-stratified groups; local Random(42); largest remainder; sorted IDs",
    }
    outputs = {docs / "split_manifest.csv": manifest_data,
               docs / "split_summary.json": (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode(),
               docs / "leakage_verification.json": (json.dumps(verification, indent=2, ensure_ascii=False) + "\n").encode(),
               docs / "07_particion_corregida.md": report(summary, verification)}
    for split in SPLITS:
        outputs[ROOT / "dataset_grouped" / f"{split}.csv"] = csv_bytes([r for r in active if r["nueva_particion"] == split])
    outputs[ROOT / "dataset_grouped/README.md"] = (
        "# Fixed source-image split v1\n\n"
        "CSV manifests only; image paths are relative to the repository root.\n"
        "Use scripts.grouped_dataset.GroupedAppleDataset; do not repartition.\n"
        f"Split seed: 42. Manifest SHA256: {summary['manifest_sha256']}\n\n"
        "See docs/tesis/07_particion_corregida.md for exclusions and limitations.\n").encode()
    # Compare every existing artifact BEFORE writing anything. Partial stale output is not accepted.
    for path, data in outputs.items():
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Frozen artifact differs; explicit new protocol version required: {path}")
        if args.verify_only and not path.exists():
            raise ValueError(f"Missing frozen artifact: {path}")
    figure = docs / "figuras/distribucion_dataset_corregido.png"
    if args.verify_only:
        if not figure.exists():
            raise ValueError("Missing distribution figure")
    else:
        for path, data in outputs.items():
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        if not figure.exists():
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for ax, metric, title in zip(axes, ("active_images", "active_groups"),
                                         ("Imágenes RGB únicas activas", "Grupos de origen activos")):
                x = np.arange(3)
                for offset, label, color in ((-0.2, "fresh", "#2c8b57"), (0.2, "rotten", "#b66a3c")):
                    values = [summary["counts"][s][label][metric] for s in SPLITS]
                    bars = ax.bar(x + offset, values, width=0.4, label=label, color=color)
                    ax.bar_label(bars, padding=3)
                ax.set_xticks(x, ("Train", "Validación", "Test"))
                ax.set_title(title)
                ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
                ax.legend()
            fig.suptitle("Partición fija por grupos — semilla 42 (excluye casos dudosos)")
            fig.tight_layout()
            figure.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(figure, dpi=300)
            plt.close(fig)
    print(json.dumps({"verified": True, "active_images": len(active), "counts": summary["counts"],
                      "manifest_sha256": summary["manifest_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
