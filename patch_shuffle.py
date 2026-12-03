#!/usr/bin/env python3
"""Deterministic patch-derangement image shuffler (Pillow + NumPy).

The image is cut into a grid of patches. Patches are moved, never altered,
so every pixel value survives and the resolution stays the same. When the
width or height is not a multiple of the patch size, the leftover strips
become narrower edge patches. Patches can only trade places with patches of
the same shape, so the grid splits into up to four groups:

    interior  p x p
    right     p x rem_w    (right-hand strip)
    bottom    rem_h x p    (bottom strip)
    corner    rem_h x rem_w

Each group gets a uniformly random derangement (no patch keeps its place),
drawn from numpy's PCG64 seeded generator. A group with a single member
cannot be deranged; that only happens to the corner patch (or to a strip one
patch long) and is reported as a fixed patch rather than hidden.

The permutation is saved to JSON so the shuffle can be undone exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_SEED = 12345
DEFAULT_SIZES = (8, 16, 32, 64)
PERM_FORMAT = "patch-shuffle/1"


# --------------------------------------------------------------------------
# core maths
# --------------------------------------------------------------------------

def tile_grid(height: int, width: int, patch: int) -> list[tuple[int, int, int, int]]:
    """Row-major list of (y, x, h, w) covering every pixel exactly once."""
    tiles = []
    for y in range(0, height, patch):
        for x in range(0, width, patch):
            tiles.append((y, x, min(patch, height - y), min(patch, width - x)))
    return tiles


def random_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random derangement of range(n) by rejection sampling.

    About 1/e of random permutations have no fixed point, so this needs ~2.7
    draws on average. For n < 2 no derangement exists; the identity is
    returned and the caller reports the fixed point.
    """
    if n < 2:
        return np.arange(n)
    idx = np.arange(n)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return perm


def build_permutation(tiles, rng: np.random.Generator) -> np.ndarray:
    """perm[dst] = src over the global tile list, deranged within each shape group."""
    groups: dict[tuple[int, int], list[int]] = {}
    for i, (_, _, h, w) in enumerate(tiles):
        groups.setdefault((h, w), []).append(i)

    perm = np.arange(len(tiles))
    # Sorted so the order random numbers are drawn in never depends on dict order.
    for shape in sorted(groups):
        members = np.array(groups[shape])
        perm[members] = members[random_derangement(len(members), rng)]
    return perm


def apply_permutation(pixels: np.ndarray, tiles, perm) -> np.ndarray:
    """Destination tile i receives the pixels of source tile perm[i]."""
    out = np.empty_like(pixels)
    for dst, src in enumerate(perm):
        dy, dx, h, w = tiles[dst]
        sy, sx, sh, sw = tiles[src]
        assert (h, w) == (sh, sw), "permutation mixes patch shapes"
        out[dy:dy + h, dx:dx + w] = pixels[sy:sy + h, sx:sx + w]
    return out


def invert_permutation(pixels: np.ndarray, tiles, perm) -> np.ndarray:
    """Undo apply_permutation: source tile perm[i] gets back destination tile i."""
    out = np.empty_like(pixels)
    for dst, src in enumerate(perm):
        dy, dx, h, w = tiles[dst]
        sy, sx, _, _ = tiles[src]
        out[sy:sy + h, sx:sx + w] = pixels[dy:dy + h, dx:dx + w]
    return out


# --------------------------------------------------------------------------
# image I/O (keeps mode, palette and ICC profile intact)
# --------------------------------------------------------------------------

def load(path: Path) -> tuple[Image.Image, np.ndarray]:
    img = Image.open(path)
    img.load()
    return img, np.asarray(img).copy()


def to_image(pixels: np.ndarray, like: Image.Image) -> Image.Image:
    out = Image.fromarray(pixels, mode=like.mode) if like.mode != "1" else Image.fromarray(pixels)
    if like.mode == "P":
        out.putpalette(like.getpalette())
        if "transparency" in like.info:
            out.info["transparency"] = like.info["transparency"]
    return out


def save_png(img: Image.Image, path: Path, like: Image.Image) -> None:
    kwargs = {}
    if like.info.get("icc_profile"):
        kwargs["icc_profile"] = like.info["icc_profile"]
    if "transparency" in img.info:
        kwargs["transparency"] = img.info["transparency"]
    img.save(path, format="PNG", **kwargs)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_pixels(pixels: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str((pixels.shape, pixels.dtype.str)).encode())
    h.update(np.ascontiguousarray(pixels).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------
# operations
# --------------------------------------------------------------------------

def shuffle_pixels(pixels: np.ndarray, patch: int, seed: int):
    height, width = pixels.shape[:2]
    tiles = tile_grid(height, width, patch)
    perm = build_permutation(tiles, np.random.Generator(np.random.PCG64(seed)))
    return apply_permutation(pixels, tiles, perm), tiles, perm


def shuffle_file(src: Path, out_dir: Path, patch: int, seed: int) -> dict:
    img, pixels = load(src)
    shuffled, tiles, perm = shuffle_pixels(pixels, patch, seed)
    fixed = [int(i) for i in np.flatnonzero(perm == np.arange(len(perm)))]

    stem = f"{src.stem}_p{patch}_s{seed}"
    png_path = out_dir / f"{stem}.png"
    perm_path = out_dir / f"{stem}.perm.json"
    save_png(to_image(shuffled, img), png_path, img)

    record = {
        "format": PERM_FORMAT,
        "source": src.name,
        "source_sha256": sha256_file(src),
        "source_pixels_sha256": sha256_pixels(pixels),
        "width": pixels.shape[1],
        "height": pixels.shape[0],
        "mode": img.mode,
        "patch": patch,
        "seed": seed,
        "rng": "numpy PCG64, rejection-sampled derangement per patch-shape group",
        "tiles": len(tiles),
        "fixed_patches": fixed,
        "perm": [int(p) for p in perm],  # perm[dst] = src, row-major tile order
    }
    perm_path.write_text(json.dumps(record, separators=(",", ":")))
    return {"png": png_path, "perm": perm_path, "pixels": shuffled,
            "tiles": len(tiles), "fixed": fixed}


def unshuffle_file(shuffled_png: Path, perm_json: Path, out_path: Path) -> np.ndarray:
    record = json.loads(perm_json.read_text())
    if record.get("format") != PERM_FORMAT:
        raise SystemExit(f"{perm_json}: not a {PERM_FORMAT} permutation file")
    img, pixels = load(shuffled_png)
    if pixels.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(f"{shuffled_png}: size {pixels.shape[1]}x{pixels.shape[0]} does not "
                         f"match permutation {record['width']}x{record['height']}")
    tiles = tile_grid(record["height"], record["width"], record["patch"])
    perm = np.array(record["perm"])
    if len(perm) != len(tiles) or sorted(perm.tolist()) != list(range(len(tiles))):
        raise SystemExit(f"{perm_json}: permutation is not valid for this grid")
    restored = invert_permutation(pixels, tiles, perm)
    save_png(to_image(restored, img), out_path, img)
    return restored


# --------------------------------------------------------------------------
# comparison sheet
# --------------------------------------------------------------------------

def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def comparison_sheet(panels: list[tuple[str, Path]], out_path: Path,
                     panel_width: int = 640, columns: int = 3) -> None:
    """Grid of labelled panels. Panels are downscaled for viewing only;
    the full-resolution PNGs are the real outputs."""
    imgs = [(label, Image.open(p).convert("RGB")) for label, p in panels]
    w0, h0 = imgs[0][1].size
    pw, ph = panel_width, round(panel_width * h0 / w0)
    pad, label_h = 16, 44
    rows = -(-len(imgs) // columns)
    sheet = Image.new("RGB", (columns * (pw + pad) + pad, rows * (ph + label_h + pad) + pad),
                      (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    font = _font(24)
    for i, (label, im) in enumerate(imgs):
        r, c = divmod(i, columns)
        x = pad + c * (pw + pad)
        y = pad + r * (ph + label_h + pad)
        draw.text((x, y + 8), label, fill=(235, 235, 235), font=font)
        sheet.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + label_h))
    sheet.save(out_path, format="PNG")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def cmd_shuffle(args) -> int:
    src = args.input.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    before = sha256_file(src)
    _, original_pixels = load(src)
    sizes = sorted(set(args.sizes))
    failures = 0

    print(f"input  {src}  {original_pixels.shape[1]}x{original_pixels.shape[0]}  "
          f"sha256 {before[:16]}")
    results = []
    for patch in sizes:
        if patch < 1:
            raise SystemExit("patch size must be >= 1")
        res = shuffle_file(src, out_dir, patch, args.seed)
        results.append((patch, res))
        line = (f"p={patch:<4} tiles={res['tiles']:<6} fixed={len(res['fixed'])}  "
                f"-> {res['png'].name}")
        if res["fixed"]:
            line += "  (single-member edge group; cannot be deranged)"
        print(line)

        if not args.no_verify:
            checks = verify(src, out_dir, patch, args.seed, original_pixels, res)
            for name, ok in checks:
                print(f"         {'PASS' if ok else 'FAIL'}  {name}")
                failures += not ok

    if sha256_file(src) != before:
        print("FAIL  original file changed on disk")
        failures += 1
    elif not args.no_verify:
        print("         PASS  original file byte-identical after run")

    if not args.no_sheet:
        sheet = out_dir / f"{src.stem}_s{args.seed}_comparison.png"
        panels = [("Original", src)] + [(f"{p}x{p} patches  (seed {args.seed})", r["png"])
                                        for p, r in results]
        comparison_sheet(panels, sheet)
        print(f"sheet  {sheet}")

    return 1 if failures else 0


def verify(src, out_dir, patch, seed, original_pixels, res) -> list[tuple[str, bool]]:
    shuffled = res["pixels"]
    _, saved = load(res["png"])
    again, _, _ = shuffle_pixels(original_pixels, patch, seed)
    restored_path = out_dir / f".verify_restore_p{patch}.png"
    restored = unshuffle_file(res["png"], res["perm"], restored_path)
    restored_path.unlink()
    perm = np.array(json.loads(res["perm"].read_text())["perm"])
    multiset_same = np.array_equal(
        np.sort(original_pixels.reshape(-1, *original_pixels.shape[2:]), axis=0),
        np.sort(shuffled.reshape(-1, *shuffled.shape[2:]), axis=0))
    return [
        ("same resolution, mode and dtype", saved.shape == original_pixels.shape
         and saved.dtype == original_pixels.dtype),
        ("saved PNG is lossless (matches in-memory result)", np.array_equal(saved, shuffled)),
        ("same pixel values, only moved", bool(multiset_same)),
        ("no patch left in place" if not res["fixed"] else
         f"derangement holds except {len(res['fixed'])} unavoidable fixed patch(es)",
         int(np.sum(perm == np.arange(len(perm)))) == len(res["fixed"])),
        ("same seed + config reproduces identical output", np.array_equal(again, shuffled)),
        ("unshuffle restores the original exactly", np.array_equal(restored, original_pixels)),
    ]


def cmd_unshuffle(args) -> int:
    out = args.output or args.shuffled.with_name(args.shuffled.stem + "_restored.png")
    restored = unshuffle_file(args.shuffled, args.perm, out)
    record = json.loads(args.perm.read_text())
    match = sha256_pixels(restored) == record["source_pixels_sha256"]
    print(f"restored -> {out}")
    print(f"{'PASS' if match else 'FAIL'}  pixels match the recorded original")
    return 0 if match else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("shuffle", help="derange patches, save PNGs + permutations + sheet")
    s.add_argument("input", type=Path)
    s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    s.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES),
                   metavar="N", help="patch sizes in pixels (default: 8 16 32 64)")
    s.add_argument("--out", type=Path, default=Path("output"))
    s.add_argument("--no-sheet", action="store_true", help="skip the comparison sheet")
    s.add_argument("--no-verify", action="store_true", help="skip the verification checks")
    s.set_defaults(func=cmd_shuffle)

    u = sub.add_parser("unshuffle", help="reverse a shuffle using its .perm.json")
    u.add_argument("shuffled", type=Path)
    u.add_argument("perm", type=Path)
    u.add_argument("-o", "--output", type=Path)
    u.set_defaults(func=cmd_unshuffle)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
