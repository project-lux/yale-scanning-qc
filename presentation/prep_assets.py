"""Prepare the images used by build_deck.js.

Run from the repo root:  .venv/bin/python presentation/prep_assets.py
Everything is written to presentation/assets/ as downscaled JPEG/PNG copies;
no original scan is modified.
"""
from pathlib import Path
import glob

from PIL import Image, ImageDraw, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

BAD = ROOT / "data/images/badscan/bad"
KEPT = ROOT / "data/images/kept"
PROJ = ROOT / "data/images/badscan/project"
CHAI = Path.home() / "chai-engine"


def one(pattern):
    hits = sorted(glob.glob(str(pattern)))
    if not hits:
        raise SystemExit(f"missing source image: {pattern}")
    return Path(hits[0])


def save_scaled(src, name, max_side=1300, quality=86):
    im = Image.open(src).convert("RGB")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    im.save(OUT / name, quality=quality)
    return im.size


# ---- single scans ---------------------------------------------------------
SINGLES = {
    # confirmed bad scans (legacy reviewer verdicts)
    "bad_hand.jpg": BAD / "*true-positive__0003.jpg",
    "bad_blur.jpg": BAD / "*true-positive__0011.jpg",
    "bad_cast.jpg": BAD / "Singular_images__*scan_252.jpg",
    "bad_dark.jpg": BAD / "*false-negative__0041.jpg",
    "bad_upside.jpg": BAD / "*true-positive__0005.jpg",
    # a clean page the model passed
    "clean_letter.jpg": PROJ / "ycal_mss_1616_s02_b017_f0015_ao3671983__*_0001.jpg",
    # page types (reviewer-confirmed)
    "pt_typed.jpg": KEPT / "0e1d9c285bb58c9b_*.jpg",
    "pt_hand.jpg": KEPT / "d4ca9b8693ad708b_*.jpg",
    "pt_photo.jpg": KEPT / "03845db085e33f5f_*.jpg",
    "pt_blank.jpg": KEPT / "0cc542efb9b2d061_*.jpg",
    # false positives: flagged by the model, cleared by a reviewer
    "fp_checker.jpg": KEPT / "c7ac9ec9fc5621b8_*.jpg",
    "fp_binding.jpg": KEPT / "2a331542d71cb4f7_*.jpg",
    "fp_pastedown.jpg": KEPT / "1c0b086f7d84fd46_03716139*.jpg",
    "fp_backcover.jpg": KEPT / "4e510344d39850ca_*.jpg",
    # CHAI examples
    "chai_broadside.jpg": CHAI / "inputs/lux_routing/08-*.jpg",
    "chai_legendary.jpg": CHAI / "inputs/lux_routing/18-*.jpg",
    "chai_herbarium.jpg": CHAI / "results/heritage-use-cases/inputs/peabody/YU.190608.jpg",
}
for name, pattern in SINGLES.items():
    print(name, save_scaled(one(pattern), name))

# ---- title hero: cover-crop the manuscript page ----------------------------
hero = Image.open(one(KEPT / "9903e1eacba15282_*.jpg")).convert("RGB")
tw, th = 7.733, 7.5  # inches on the slide
w, h = hero.size
# drop the dark mat edge, then crop to the slide region's aspect from the top
hero = hero.crop((int(w * 0.035), int(h * 0.05), int(w * 0.965), int(h * 0.97)))
w, h = hero.size
if w / h > tw / th:
    nw = int(h * tw / th)
    hero = hero.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
else:
    nh = int(w * th / tw)
    hero = hero.crop((0, 0, w, nh))
hero.save(OUT / "hero.jpg", quality=88)
print("hero.jpg", hero.size)

# ---- the wall: 44 scans, three of them bad ---------------------------------
COLS, ROWS = 11, 4
W_IN, H_IN = 12.53, 5.85
PX = 250
WW, WH = int(W_IN * PX), int(H_IN * PX)
cw, ch = WW / COLS, WH / ROWS
PAD = 16

clean = sorted(glob.glob(str(PROJ / "*.jpg")))
# spread the picks across the three collections in the folder
picks = clean[4:64:3] + clean[64:94]
picks = [p for p in picks][: COLS * ROWS]
bad_cells = {  # (row, col) -> image
    (1, 7): OUT / "bad_hand.jpg",
    (2, 2): OUT / "bad_blur.jpg",
    (3, 9): OUT / "bad_upside.jpg",
}
cells = []
it = iter(picks)
for r in range(ROWS):
    for c in range(COLS):
        cells.append(((r, c), bad_cells.get((r, c)) or next(it)))


def wall(reveal):
    im = Image.new("RGB", (WW, WH), (0, 0, 0))
    d = ImageDraw.Draw(im)
    for (r, c), src in cells:
        t = Image.open(src).convert("RGB")
        t.thumbnail((int(cw - 2 * PAD), int(ch - 2 * PAD)), Image.LANCZOS)
        is_bad = (r, c) in bad_cells
        if reveal and not is_bad:
            t = ImageEnhance.Brightness(t).enhance(0.28)
        x = int(c * cw + (cw - t.width) / 2)
        y = int(r * ch + (ch - t.height) / 2)
        im.paste(t, (x, y))
        if reveal and is_bad:
            m = 7
            d.rectangle(
                [x - m, y - m, x + t.width + m, y + t.height + m],
                outline=(255, 255, 255), width=5,
            )
    return im


wall(False).save(OUT / "wall.jpg", quality=86)
wall(True).save(OUT / "wall_reveal.jpg", quality=86)
print("wall.jpg / wall_reveal.jpg", (WW, WH))

# ---- a strip of scans for the staging-folder slide --------------------------
SW, SH = int(11.53 * PX), int(1.5 * PX)
strip = Image.new("RGB", (SW, SH), (0, 0, 0))
n = 12
scw = SW / n
for i, src in enumerate(clean[66:66 + n]):
    t = Image.open(src).convert("RGB")
    t.thumbnail((int(scw - 28), SH - 44), Image.LANCZOS)
    strip.paste(t, (int(i * scw + (scw - t.width) / 2), (SH - t.height) // 2))
strip.save(OUT / "strip.jpg", quality=86)
print("strip.jpg", strip.size)

# ---- 288 flags, 12 real: dot matrix -----------------------------------------
DC, DR, DOT, GAP = 24, 12, 44, 22
dw = DC * DOT + (DC - 1) * GAP
dh = DR * DOT + (DR - 1) * GAP
dots = Image.new("RGBA", (dw, dh), (0, 0, 0, 0))
d = ImageDraw.Draw(dots)
for i in range(DC * DR):
    r, c = divmod(i, DC)
    x, y = c * (DOT + GAP), r * (DOT + GAP)
    colour = (12, 35, 64, 255) if i < 12 else (201, 206, 214, 255)
    d.ellipse([x, y, x + DOT, y + DOT], fill=colour)
dots.save(OUT / "dots.png")
print("dots.png", dots.size)
