"""Draws the AIQ app icon and writes assets/aiq.png, aiq-256.png, aiq.ico and aiq.icns.
A rounded tile of 8x8-style blocks in different shades (the per-block quantization
choice) with the AIQ letters. Run from the repo root: python3 scripts/make_icons.py"""
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import random, sys

S = 1024
FONT = sys.argv[1] if len(sys.argv) > 1 else "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf"

def icon():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    pad, rad = 64, 210
    # background gradient (deep blue -> teal), clipped to a rounded square
    grad = Image.new("RGBA", (S, S))
    gd = ImageDraw.Draw(grad)
    for y in range(S):
        t = y / (S - 1)
        c = (int(28 + 0 * t), int(40 + 120 * t), int(120 + 60 * t), 255)
        gd.line([(0, y), (S, y)], fill=c)
    # block grid: 6x4 tiles in the upper part, shades like a mode map
    rnd = random.Random(7)
    tiles = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bd = ImageDraw.Draw(tiles)
    n, top, left, size = 6, 170, 170, (S - 340) // 6
    for r in range(4):
        for c in range(n):
            a = rnd.choice([18, 34, 52, 74])
            x0, y0 = left + c * size, top + r * size
            bd.rounded_rectangle([x0 + 8, y0 + 8, x0 + size - 8, y0 + size - 8], radius=18, fill=(255, 255, 255, a))
    grad = Image.alpha_composite(grad, tiles)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([pad, pad, S - pad, S - pad], radius=rad, fill=255)
    # soft shadow
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 18, S - pad, S - pad + 18], radius=rad, fill=(0, 0, 0, 110))
    img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(22)))
    img.paste(grad, (0, 0), mask)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 330)
    txt = "AIQ"
    w = d.textlength(txt, font=f)
    d.text(((S - w) / 2, 560), txt, font=f, fill=(255, 255, 255, 255))
    return img

im = icon()
im.resize((512, 512), Image.LANCZOS).save("assets/aiq.png")
im.resize((256, 256), Image.LANCZOS).save("assets/aiq-256.png")
im.save("assets/aiq.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
im.save("assets/aiq.icns")
print("ok")
