"""Check for a leaf, then predict its plant and condition with the residual CNN."""

import argparse
import warnings
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from backend.inference import LeafDiseasePredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a leaf photo, e.g. leaf.jpg")
    args = parser.parse_args()

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(args.image) as photo:
                if photo.format not in {"JPEG", "PNG", "WEBP"}:
                    parser.exit(1, "Use a JPEG, PNG or WebP image.\n")
                image = photo.copy()
    except (OSError, ValueError, UnidentifiedImageError,
            Image.DecompressionBombWarning, Image.DecompressionBombError) as error:
        parser.exit(1, f"Could not open {args.image}: {error}\n")

    result = LeafDiseasePredictor().predict(image)
    leaf = result["leaf"]
    print(f"Leaf score: {leaf['score']:.2%} (threshold {leaf['threshold']:.0%})")
    if not leaf["detected"]:
        print(result["message"])
        print("Disease classification skipped.")
        return
    print("Leaf detected. Residual CNN predictions:")
    for prediction in result["predictions"]:
        print(f"{prediction['label']}  {prediction['score']:.1%}")
    print("Scores are model outputs, not a guarantee of a correct diagnosis.")


if __name__ == "__main__":
    main()
