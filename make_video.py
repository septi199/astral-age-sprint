#!/usr/bin/env python3
"""Astral Age Sprint — make the pilot video, end to end, from code alone.

Everything in the video is generated here: nebula skies, chrome geometry,
glowing sigils, the hooded traveller, and the synth-pad soundtrack. No
borrowed footage, art, music, logos or characters from other properties.
Deterministic: the same seed always renders the same video.

Output: video.mp4 (1080x1920, H.264 + AAC, ~59 s) and keyframes.jpg
(the 8-still sheet, made with the exact commands from the bounty rules).

Usage: python3 make_video.py [output-dir]
Requires: python3 + numpy + Pillow, ffmpeg + ffprobe on PATH.
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
FPS = 24
SCENE_LEN = 8.0          # seconds per shot
XFADE = 0.7              # crossfade seconds between shots
N_SCENES = 8
SEED = 20261207
rng = np.random.default_rng(SEED)

SERIF_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# ---------------------------------------------------------------- helpers
def lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def vgrad(size, top, bottom):
    """Vertical gradient image."""
    w, h = size
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    top_a = np.array(top, dtype=np.float32)
    bot_a = np.array(bottom, dtype=np.float32)
    arr = (top_a * (1 - t) + bot_a * t).astype(np.uint8)
    arr = np.repeat(arr, w, axis=1)
    return Image.fromarray(arr, "RGB")


def add_stars(img, count, ymax=1.0, bright=14):
    """Scatter stars; a few bright ones get a cross flare."""
    d = ImageDraw.Draw(img, "RGBA")
    for _ in range(count):
        x = int(rng.uniform(0, W))
        y = int(rng.uniform(0, H * ymax))
        r = float(rng.choice([1, 1, 1, 2, 2, 3]))
        b = int(rng.uniform(120, 255))
        warm = int(rng.uniform(0, 40))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(b, b - warm // 2, 255, 255))
    for _ in range(bright):
        x = int(rng.uniform(40, W - 40))
        y = int(rng.uniform(40, H * ymax - 40))
        b = int(rng.uniform(200, 255))
        L = int(rng.uniform(10, 26))
        d.line([x - L, y, x + L, y], fill=(b, b, 255, 140), width=2)
        d.line([x, y - L, x, y + L], fill=(b, b, 255, 140), width=2)
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 255, 255))
    return img


def nebula(img, palette, seed_scale=1.0, strength=0.85, y0=0, y1=1.0):
    """Soft coloured clouds: low-res noise, upscaled, blurred, screened on."""
    lw, lh = 54, 96
    base = rng.random((lh, lw)).astype(np.float32)
    cloud = Image.fromarray((base * 255).astype(np.uint8), "L")
    cloud = cloud.resize((W, int(H * (y1 - y0))), Image.BICUBIC)
    cloud = cloud.filter(ImageFilter.GaussianBlur(28))
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        if t < 0.5:
            lut[i] = lerp(palette[0], palette[1], t * 2)
        else:
            lut[i] = lerp(palette[1], palette[2], (t - 0.5) * 2)
    coloured = Image.fromarray(lut[np.array(cloud)], "RGB")
    region = img.crop((0, int(H * y0), W, int(H * y1)))
    screened = np.minimum(
        np.array(region, dtype=np.int16)
        + (np.array(coloured, dtype=np.int16) * strength).astype(np.int16),
        255).astype(np.uint8)
    img.paste(Image.fromarray(screened, "RGB"), (0, int(H * y0)))
    return img


def glow_layer(img, draw_fn, blur=18, alpha=200):
    """Draw on a transparent layer, blur it, composite as a glow."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(layer, "RGBA"))
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer), (0, 0))
    return img.convert("RGB")


def vignette(img, strength=0.45):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2, H / 2
    dist = np.sqrt(((x - cx) / (W * 0.62)) ** 2 + ((y - cy) / (H * 0.62)) ** 2)
    mask = np.clip(1 - strength * np.clip(dist - 0.55, 0, 1) ** 1.5, 0, 1)
    arr = (np.array(img, dtype=np.float32) * mask[..., None]).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def traveller(d, cx, base_y, h, glow=(150, 120, 255), rim=True):
    """Hooded traveller silhouette with a staff tipped by a glowing orb."""
    w = h * 0.42
    pts = [
        (cx - 0.20 * w, base_y),
        (cx - 0.34 * w, base_y - 0.52 * h),
        (cx - 0.24 * w, base_y - 0.82 * h),
        (cx - 0.10 * w, base_y - 0.97 * h),
        (cx + 0.10 * w, base_y - 0.97 * h),
        (cx + 0.24 * w, base_y - 0.82 * h),
        (cx + 0.34 * w, base_y - 0.52 * h),
        (cx + 0.20 * w, base_y),
    ]
    d.polygon(pts, fill=(8, 5, 20, 255))
    d.ellipse([cx - 0.11 * w, base_y - h - 0.10 * w,
               cx + 0.11 * w, base_y - h + 0.10 * w], fill=(8, 5, 20, 255))
    # staff + orb
    sx = cx + 0.30 * w
    d.line([sx, base_y, sx, base_y - h * 1.02], fill=(8, 5, 20, 255), width=7)
    d.ellipse([sx - 11, base_y - h * 1.02 - 26, sx + 11, base_y - h * 1.02 - 4],
              fill=glow + (255,))
    if rim:
        d.line([cx - 0.24 * w, base_y - 0.82 * h, cx - 0.34 * w, base_y - 0.52 * h],
               fill=glow + (160,), width=3)
        d.line([cx - 0.10 * w, base_y - 0.97 * h, cx - 0.24 * w, base_y - 0.82 * h],
               fill=glow + (160,), width=3)


def sigil(d, cx, cy, r, color, width=5):
    """Concentric sigil rings with radial ticks and small glyph diamonds."""
    for rr, ww in ((r, width), (int(r * 0.78), 3), (int(r * 0.55), 4)):
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                  outline=color + (255,), width=ww)
    for k in range(24):
        a = math.radians(k * 15)
        x0 = cx + int(math.cos(a) * r * 0.82)
        y0 = cy + int(math.sin(a) * r * 0.82)
        x1 = cx + int(math.cos(a) * r * 0.97)
        y1 = cy + int(math.sin(a) * r * 0.97)
        d.line([x0, y0, x1, y1], fill=color + (230,), width=3)
    for k in range(8):
        a = math.radians(k * 45 + 22)
        gx = cx + int(math.cos(a) * r * 0.66)
        gy = cy + int(math.sin(a) * r * 0.66)
        s = 12
        d.polygon([(gx, gy - s), (gx + s, gy), (gx, gy + s), (gx - s, gy)],
                  outline=color + (255,), width=2)


def spaced_text(d, xy, text, font, fill, spacing=8, anchor="mm"):
    """Draw text with manual letter spacing, centred on xy."""
    widths = [d.textlength(ch, font=font) for ch in text]
    total = sum(widths) + spacing * (len(text) - 1)
    x, y = xy
    if anchor == "mm":
        x -= total / 2
    for ch, wch in zip(text, widths):
        d.text((x, y), ch, font=font, fill=fill, anchor="lm")
        x += wch + spacing


def _fit_font(path, size, text, spacing, max_w):
    """Shrink a font until the spaced text fits inside max_w."""
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    font = ImageFont.truetype(path, size)
    total = sum(probe.textlength(ch, font=font) for ch in text) \
        + spacing * (len(text) - 1)
    while total > max_w and size > 24:
        size = int(size * 0.92)
        font = ImageFont.truetype(path, size)
        total = sum(probe.textlength(ch, font=font) for ch in text) \
            + spacing * (len(text) - 1)
    return font


def title_block(img, title, sub, ty, glow=(170, 140, 255)):
    """Glowing title + subtitle, centred at height ty."""
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay, "RGBA")
    f_title = _fit_font(SERIF_BOLD, 118, title, 26, W - 100)
    f_sub = _fit_font(SANS, 36, sub, 10, W - 120)
    spaced_text(od, (W // 2, ty), title, f_title, glow + (255,), spacing=26)
    spaced_text(od, (W // 2, ty + 120), sub, f_sub, (235, 230, 255, 255),
                spacing=10)
    overlay = overlay.filter(ImageFilter.GaussianBlur(6))
    img = Image.alpha_composite(img.convert("RGBA"), overlay)
    d = ImageDraw.Draw(img, "RGBA")
    spaced_text(d, (W // 2, ty), title, f_title, (245, 242, 255, 255), spacing=26)
    spaced_text(d, (W // 2, ty + 120), sub, f_sub, (235, 230, 255, 255),
                spacing=10)
    return img.convert("RGB")


# ---------------------------------------------------------------- scenes
def scene_ridge():
    img = vgrad((W, H), (16, 8, 44), (58, 20, 96))
    img = nebula(img, [(30, 10, 70), (120, 50, 180), (30, 180, 190)], y1=0.75)
    img = add_stars(img, 420, ymax=0.8)
    d = ImageDraw.Draw(img, "RGBA")
    # ringed planet
    px, py, pr = 800, 330, 120
    glow_layer(img, lambda g: g.ellipse(
        [px - pr - 30, py - pr - 30, px + pr + 30, py + pr + 30],
        fill=(200, 150, 255, 60)), blur=30)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([px - pr - 190, py - 26, px + pr + 190, py + 26],
              outline=(220, 200, 255, 220), width=10)
    for i in range(pr, 0, -1):
        t = i / pr
        d.ellipse([px - i, py - i, px + i, py + i],
                  fill=lerp((240, 200, 255), (90, 40, 140), t) + (255,))
    d.arc([px - pr - 190, py - 26, px + pr + 190, py + 26],
          start=15, end=165, fill=(235, 220, 255, 255), width=10)
    # ridge
    ridge = [(0, 1920), (0, 1560), (180, 1480), (360, 1540), (540, 1440),
             (720, 1520), (900, 1460), (1080, 1540), (1080, 1920)]
    d.polygon(ridge, fill=(10, 6, 26, 255))
    traveller(d, 540, 1500, 330)
    img = title_block(img, "ASTRAL AGE", "EPISODE ONE  ·  THE STAR CALLS", 430)
    return vignette(img)


def scene_nebula_sigil():
    img = vgrad((W, H), (8, 20, 50), (40, 8, 70))
    img = nebula(img, [(10, 90, 120), (150, 60, 200), (20, 200, 170)], y1=1.0)
    img = nebula(img, [(60, 10, 90), (220, 120, 60), (120, 40, 160)], y1=0.6)
    img = add_stars(img, 500, ymax=1.0)
    glow_layer(img, lambda g: sigil(g, 540, 880, 330, (140, 240, 255)), blur=22)
    d = ImageDraw.Draw(img, "RGBA")
    sigil(d, 540, 880, 330, (150, 235, 255))
    d.ellipse([540 - 26, 880 - 26, 540 + 26, 880 + 26],
              fill=(200, 245, 255, 255))
    return vignette(img)


def scene_chrome_gate():
    img = vgrad((W, H), (6, 6, 26), (30, 12, 60))
    img = nebula(img, [(20, 10, 60), (110, 60, 190), (40, 170, 200)], y1=0.7)
    img = add_stars(img, 460, ymax=0.85)
    # glowing portal
    glow_layer(img, lambda g: g.ellipse(
        [390, 560, 690, 1330], fill=(120, 200, 255, 90)), blur=40)
    d = ImageDraw.Draw(img, "RGBA")
    # chrome arch: two pillars + arc top, metallic bands
    for x0 in (330, 690):
        for i, col in enumerate([(200, 210, 235), (120, 130, 165),
                                 (235, 240, 255), (90, 95, 130)]):
            d.rectangle([x0 + i * 15, 520, x0 + i * 15 + 15, 1420],
                        fill=col + (255,))
    d.arc([330, 340, 810, 820], start=180, end=360,
          fill=(235, 240, 255, 255), width=60)
    d.ellipse([390, 560, 690, 1330], outline=(190, 225, 255, 255), width=8)
    for t in np.linspace(0, 1, 24):
        y = 560 + t * 770
        wdt = 150 * math.sin(math.pi * t) + 6
        d.ellipse([540 - wdt, y - 3, 540 + wdt, y + 3],
                  fill=(170, 215, 255, int(60 + 120 * math.sin(math.pi * t))))
    # floor + small traveller
    d.polygon([(0, 1920), (0, 1420), (1080, 1420), (1080, 1920)],
              fill=(12, 8, 30, 255))
    traveller(d, 540, 1440, 200)
    return vignette(img)


def scene_sigil_ground():
    img = vgrad((W, H), (10, 6, 34), (44, 16, 80))
    img = nebula(img, [(24, 8, 64), (140, 50, 190), (30, 190, 180)], y1=0.55)
    img = add_stars(img, 380, ymax=0.55)
    d = ImageDraw.Draw(img, "RGBA")
    # perspective ground
    d.polygon([(0, 1920), (0, 1080), (1080, 1080), (1080, 1920)],
              fill=(14, 8, 34, 255))
    # sigil ellipse on the ground, glowing
    glow_layer(img, lambda g: g.ellipse(
        [140, 1180, 940, 1680], outline=(160, 220, 255, 200), width=14),
        blur=24)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([140, 1180, 940, 1680], outline=(170, 225, 255, 255), width=6)
    d.ellipse([260, 1260, 820, 1600], outline=(170, 225, 255, 220), width=4)
    for k in range(16):
        a = math.radians(k * 22.5)
        x0 = 540 + int(math.cos(a) * 400)
        y0 = 1430 + int(math.sin(a) * 250 * 0.62)
        x1 = 540 + int(math.cos(a) * 360)
        y1 = 1430 + int(math.sin(a) * 250 * 0.62)
        d.line([x0, y0, x1, y1], fill=(170, 225, 255, 200), width=3)
    # light rays from the sigil
    for k in range(7):
        x = 180 + k * 120
        d.line([540, 1430, x, 1080], fill=(150, 200, 255, 60), width=10)
    traveller(d, 540, 1290, 260)
    return vignette(img)


def scene_star_tunnel():
    img = vgrad((W, H), (20, 4, 48), (70, 10, 90))
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = 540, 900
    for _ in range(240):
        a = rng.uniform(0, 2 * math.pi)
        r0 = rng.uniform(60, 420)
        r1 = r0 + rng.uniform(60, 420)
        b = int(rng.uniform(90, 255))
        col = (b, int(b * 0.75), 255, int(rng.uniform(60, 200)))
        d.line([cx + math.cos(a) * r0, cy + math.sin(a) * r0,
                cx + math.cos(a) * r1, cy + math.sin(a) * r1],
               fill=col, width=int(rng.choice([2, 2, 3, 5])))
    glow_layer(img, lambda g: g.ellipse(
        [cx - 130, cy - 130, cx + 130, cy + 130], fill=(255, 240, 255, 200)),
        blur=50)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([cx - 70, cy - 70, cx + 70, cy + 70], fill=(255, 250, 255, 255))
    img = add_stars(img, 200, ymax=1.0, bright=6)
    return vignette(img)


def scene_walk():
    img = vgrad((W, H), (24, 8, 52), (96, 44, 30))
    img = nebula(img, [(40, 12, 80), (220, 120, 80), (250, 190, 120)], y1=0.6)
    img = add_stars(img, 300, ymax=0.6)
    # horizon light
    glow_layer(img, lambda g: g.ellipse(
        [240, 980, 840, 1380], fill=(255, 210, 140, 160)), blur=60)
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([(0, 1920), (0, 1180), (1080, 1180), (1080, 1920)],
              fill=(16, 8, 26, 255))
    # light beams
    for k in range(5):
        x = 340 + k * 100
        d.line([540, 1180, x, 1920], fill=(255, 200, 120, 40), width=16)
    traveller(d, 540, 1560, 430, glow=(255, 210, 140))
    return vignette(img)


def scene_portal():
    img = vgrad((W, H), (10, 8, 40), (52, 18, 88))
    img = nebula(img, [(26, 10, 70), (130, 60, 200), (30, 180, 190)], y1=0.7)
    img = add_stars(img, 420, ymax=0.8)
    # chrome spires
    d = ImageDraw.Draw(img, "RGBA")
    for x0, hgt, wdt in ((80, 420, 90), (300, 560, 110), (700, 500, 100),
                         (900, 380, 80)):
        d.polygon([(x0, 1920), (x0, 1920 - hgt), (x0 + wdt // 2, 1920 - hgt - 90),
                   (x0 + wdt, 1920 - hgt), (x0 + wdt, 1920)],
                  fill=(70, 75, 110, 255))
        d.line([x0 + wdt // 2, 1920 - hgt - 90, x0 + wdt // 2, 1920 - hgt],
               fill=(200, 210, 240, 255), width=4)
    # great portal ring
    glow_layer(img, lambda g: g.ellipse(
        [290, 330, 790, 830], outline=(150, 220, 255, 220), width=26), blur=26)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([290, 330, 790, 830], outline=(190, 235, 255, 255), width=10)
    d.ellipse([340, 380, 740, 780], outline=(150, 220, 255, 200), width=5)
    for k in range(12):
        a = math.radians(k * 30)
        x0 = 540 + int(math.cos(a) * 250)
        y0 = 580 + int(math.sin(a) * 250)
        x1 = 540 + int(math.cos(a) * 275)
        y1 = 580 + int(math.sin(a) * 275)
        d.line([x0, y0, x1, y1], fill=(190, 235, 255, 230), width=4)
    d.polygon([(0, 1920), (0, 1500), (1080, 1500), (1080, 1920)],
              fill=(10, 6, 26, 255))
    traveller(d, 540, 1520, 210)
    return vignette(img)


def scene_remembered():
    img = scene_portal()
    d = ImageDraw.Draw(img, "RGBA")
    # traveller large, back by the end, before the portal
    traveller(d, 540, 1620, 520, glow=(170, 200, 255))
    img = title_block(img, "ASTRAL AGE", "THE STAR CALLS", 300)
    return img


SCENES = [scene_ridge, scene_nebula_sigil, scene_chrome_gate,
          scene_sigil_ground, scene_star_tunnel, scene_walk,
          scene_portal, scene_remembered]


# ---------------------------------------------------------------- audio
def synth_pad(path, seconds, sr=44100):
    """Slow synth-pad chord progression, all sine stacks, no samples."""
    chords = [  # (root Hz, chord tones in semitones)
        (110.00, [0, 3, 7, 12]),    # Am
        (87.31, [0, 4, 7, 12]),     # F
        (130.81, [0, 4, 7, 12]),    # C
        (98.00, [0, 4, 7, 12]),     # G
    ]
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    out = np.zeros(n, dtype=np.float32)
    per = seconds / len(chords)
    for ci, (root, tones) in enumerate(chords):
        s0 = int(ci * per * sr)
        s1 = int(min((ci + 1) * per, seconds) * sr)
        seg = np.zeros(s1 - s0, dtype=np.float32)
        tt = t[s0:s1] - t[s0]
        for semi in tones:
            f = root * 2 ** (semi / 12)
            for det in (-1.5, 0.0, 1.5):
                seg += 0.11 * np.sin(2 * np.pi * f * (1 + det / 1200) * tt)
        seg += 0.16 * np.sin(2 * np.pi * (root / 2) * tt)  # sub
        # slow attack + release envelope, gentle swell
        env = np.minimum(tt / 2.5, 1.0) * np.minimum(
            (per - tt) / 2.5, 1.0).clip(0, 1)
        env *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.07 * tt)
        out[s0:s1] += seg * env
    # soft high shimmer, very quiet
    out += 0.012 * np.sin(2 * np.pi * 1320 * t) * np.sin(2 * np.pi * 0.05 * t)
    out = np.tanh(out * 1.4) * 0.8
    pcm = (out * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- build
def run(cmd, cwd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(outdir, exist_ok=True)
    tmp = os.path.join(outdir, ".frames")
    os.makedirs(tmp, exist_ok=True)

    scene_pngs = []
    for i, fn in enumerate(SCENES):
        p = os.path.join(tmp, f"scene-{i}.png")
        print(f"rendering scene {i + 1}/{N_SCENES}: {fn.__name__}", flush=True)
        fn().save(p)
        scene_pngs.append(p)

    # slow zoom per scene, then crossfade chain
    seg_paths = []
    for i, p in enumerate(scene_pngs):
        seg = os.path.join(tmp, f"seg-{i}.mp4")
        run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", p,
             "-vf", "zoompan=z='1+0.08*on/192':x='iw/2-(iw/zoom/2)':"
                    "y='ih/2-(ih/zoom/2)':d=192:s=1080x1920:fps=24",
             "-t", str(SCENE_LEN), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             seg], outdir)
        seg_paths.append(seg)

    audio = os.path.join(tmp, "pad.wav")
    total = N_SCENES * SCENE_LEN - (N_SCENES - 1) * XFADE
    print(f"synth audio ({total:.1f}s)", flush=True)
    synth_pad(audio, total + 1.0)

    # xfade chain: offsets 7.3, 14.6, ...
    filt = ""
    last = "0:v"
    for i in range(1, N_SCENES):
        off = i * (SCENE_LEN - XFADE)
        filt += f"[{last}][{i}:v]xfade=transition=fade:duration={XFADE}:offset={off:.1f}[x{i}];"
        last = f"x{i}"
    filt = filt[:-1]
    inputs = []
    for s in seg_paths:
        inputs += ["-i", s]
    video = os.path.join(outdir, "video.mp4")
    run(["ffmpeg", "-v", "error", "-y", *inputs,
         "-i", audio, "-filter_complex", filt,
         "-map", f"[{last}]", "-map", f"{N_SCENES}:a",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
         "-preset", "medium", "-c:a", "aac", "-b:a", "128k",
         "-shortest", video], outdir)

    # keyframes sheet with the exact commands from the bounty rules
    run(["bash", "-c",
         'D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4); '
         'for i in 0 1 2 3 4 5 6 7; do '
         'T=$(awk -v i=$i -v d="$D" \'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }\'); '
         'ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 '
         '-vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png; '
         'done; '
         'ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" '
         '-frames:v 1 -q:v 3 keyframes.jpg'], outdir)
    for i in range(8):
        os.remove(os.path.join(outdir, f"still-{i}.png"))

    vsize = os.path.getsize(video)
    ksize = os.path.getsize(os.path.join(outdir, "keyframes.jpg"))
    print(f"video.mp4: {vsize/1e6:.2f} MB, keyframes.jpg: {ksize/1e3:.0f} KB")
    print("done:", video)


if __name__ == "__main__":
    main()
