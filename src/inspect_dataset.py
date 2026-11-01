from pathlib import Path
from collections import Counter
from PIL import Image


DATASET_PATH = Path("dataset")

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tiff",
}


def inspect_images():
    images = [
        path
        for path in DATASET_PATH.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not images:
        print("No se encontraron imágenes.")
        return

    resolutions = Counter()
    formats = Counter()
    modes = Counter()

    widths = []
    heights = []

    invalid_images = []

    for path in images:
        try:
            with Image.open(path) as image:
                width, height = image.size

                resolutions[(width, height)] += 1
                formats[image.format] += 1
                modes[image.mode] += 1

                widths.append(width)
                heights.append(height)

        except Exception as error:
            invalid_images.append((path, str(error)))

    print("=" * 60)
    print("INFORMACIÓN DEL DATASET")
    print("=" * 60)

    print(f"Dataset: {DATASET_PATH.resolve()}")
    print(f"Total de imágenes: {len(images)}")

    print("\n--- Resoluciones ---")

    print(
        f"Resolución mínima: "
        f"{min(widths)}x{min(heights)}"
    )

    print(
        f"Resolución máxima: "
        f"{max(widths)}x{max(heights)}"
    )

    print("\nResoluciones más frecuentes:")

    for resolution, count in resolutions.most_common(10):
        print(f"  {resolution[0]}x{resolution[1]} → {count}")

    print("\n--- Formatos ---")

    for image_format, count in formats.items():
        print(f"  {image_format} → {count}")

    print("\n--- Modos de color ---")

    for mode, count in modes.items():
        print(f"  {mode} → {count}")

    print("\n--- Promedios ---")

    average_width = sum(widths) / len(widths)
    average_height = sum(heights) / len(heights)

    print(f"Ancho promedio:  {average_width:.2f}px")
    print(f"Alto promedio:   {average_height:.2f}px")

    print("\n--- Imágenes con problemas ---")

    if invalid_images:
        print(f"Imágenes no válidas: {len(invalid_images)}")

        for path, error in invalid_images[:10]:
            print(f"  {path}")
            print(f"    Error: {error}")
    else:
        print("No se encontraron imágenes inválidas.")

    print("\n--- Ejemplos ---")

    for path in images[:10]:
        try:
            with Image.open(path) as image:
                print(
                    f"  {path} → "
                    f"{image.size[0]}x{image.size[1]}, "
                    f"{image.format}, "
                    f"{image.mode}"
                )
        except Exception:
            pass

    print("=" * 60)


if __name__ == "__main__":
    inspect_images()