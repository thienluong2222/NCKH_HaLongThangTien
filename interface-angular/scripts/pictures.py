"""Prepare a picture for the site: crop it and save it as WebP in the widths the pages use.

The main picture of a record, always 4:3, goes to public/images/heritage:

    python scripts/pictures.py <picture> <slug> [--left 0.1] [--top 0.2] [--height 0.8]

--left, --top and --height are fractions of the picture; the width follows from 4:3. Without them the
largest 4:3 area in the middle is used. A tiny, blurred copy (<slug>-soft.webp) is saved along with it;
the pages stretch that one into a soft background.

Any other photograph, in any shape, goes to public/images/photos:

    python scripts/pictures.py <picture> <name> --widths 900 1600 2400 [--box 2520 150 3280 1290]
                               [--quality 70] [--tint blue] [--soft]

The numbers after --widths are the widths to save. --box cuts out an area first: left, top, right and
bottom in pixels of the original. --tint recolours the photo for a band with white text on it: every
shade that comes out is dark enough for that text. --soft saves the tiny, blurred copy as well.

The script prints the widths and the height that belong in src/app/data. Needs Pillow, which is in
backend/requirements.txt.
"""

import argparse
import io
from pathlib import Path

from PIL import Image, ImageCms, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "public" / "images"
RECORDS = ROOT / "src" / "app" / "data" / "heritage.ts"
RATIO = 4 / 3
WIDTHS = [400, 800, 1600]
SOFT_WIDTH = 96
QUALITY = 78

# From the darkest to the lightest shade. White on the lightest blue: 4.8 to 1, on the lightest night: 9.8 to 1.
TINTS = {
    "blue": ((15, 47, 97), (31, 92, 169), (53, 116, 192)),
    "night": ((7, 20, 38), (13, 33, 56), (39, 69, 107)),
}


def load(path):
    """Upright, in sRGB and opaque, whatever the camera or image tool saved."""
    picture = ImageOps.exif_transpose(Image.open(path))
    # Grey and CMYK files carry profiles that do not fit the RGB copy made here.
    profile = picture.info.get("icc_profile") if picture.mode in ("RGB", "RGBA") else None
    picture = picture.convert("RGB")
    if profile:
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        picture = ImageCms.profileToProfile(picture, source, ImageCms.createProfile("sRGB"))
    return picture


def crop(picture, left, top, height):
    box_height = min(picture.height * height, picture.width / RATIO)
    box_width = box_height * RATIO
    spare_x, spare_y = picture.width - box_width, picture.height - box_height
    x = spare_x / 2 if left is None else min(picture.width * left, spare_x)
    y = spare_y / 2 if top is None else min(picture.height * top, spare_y)
    return picture.crop((round(x), round(y), round(x + box_width), round(y + box_height)))


def tint(picture, name):
    dark, middle, light = TINTS[name]
    grey = ImageOps.autocontrast(ImageOps.grayscale(picture), cutoff=1)
    return ImageOps.colorize(grey, dark, light, mid=middle)


def save(picture, folder, name, widths, quality):
    """One file per width. A picture smaller than a width is saved once, at its own size: enlarging adds nothing."""
    saved = sorted({min(width, picture.width) for width in widths})
    for width in saved:
        height = round(width * picture.height / picture.width)
        write(picture.resize((width, height), Image.LANCZOS), folder / f"{name}-{width}.webp", quality)
    print(f"  widths: {saved}, height: {height}")


def save_soft(picture, folder, name):
    small = picture.resize((SOFT_WIDTH, round(SOFT_WIDTH * picture.height / picture.width)), Image.LANCZOS)
    vivid = ImageEnhance.Color(small).enhance(1.9)  # blurring mixes the colours towards grey
    write(vivid.filter(ImageFilter.GaussianBlur(5)), folder / f"{name}-soft.webp", 80)


def write(picture, file, quality):
    file.parent.mkdir(parents=True, exist_ok=True)
    picture.save(file, quality=quality, method=6)
    print(f"{file.relative_to(IMAGES).as_posix()}: {picture.width} x {picture.height} px, {file.stat().st_size / 1024:.0f} KB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture", type=Path)
    parser.add_argument("name", help="a slug from src/app/data/heritage.ts, or any name with --widths")
    parser.add_argument("--left", type=float)
    parser.add_argument("--top", type=float)
    parser.add_argument("--height", type=float, default=1)
    parser.add_argument("--widths", type=int, nargs="+", metavar="WIDTH")
    parser.add_argument("--box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--quality", type=int, default=QUALITY)
    parser.add_argument("--tint", choices=TINTS)
    parser.add_argument("--soft", action="store_true")
    args = parser.parse_args()
    picture = load(args.picture)

    if args.widths:
        if args.box:
            picture = picture.crop(args.box)
        if args.tint:
            picture = tint(picture, args.tint)
        save(picture, IMAGES / "photos", args.name, args.widths, args.quality)
        if args.soft:
            save_soft(picture, IMAGES / "photos", args.name)
        return

    if f"slug: '{args.name}'" not in RECORDS.read_text(encoding="utf-8"):
        parser.error(f"heritage.ts has no record called '{args.name}'")
    picture = crop(picture, args.left, args.top, args.height)
    save(picture, IMAGES / "heritage", args.name, WIDTHS, args.quality)
    save_soft(picture, IMAGES / "heritage", args.name)


if __name__ == "__main__":
    main()
