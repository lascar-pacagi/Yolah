"""The application's icon (icon.png, 1024 x 1024): two figurines of the game on its board.
From the repository: python3 app/packaging/icon.py (needs Pillow)."""
from PIL import Image, ImageDraw

N, M = 1024, 100                      # the canvas, and the margin macOS wants around the shape
box = (M, M, N - M, N - M)
mask = Image.new("L", (N * 2, N * 2), 0)
ImageDraw.Draw(mask).rounded_rectangle([2 * v for v in box], 2 * 185, fill=255)
mask = mask.resize((N, N), Image.LANCZOS)

body = Image.new("RGBA", (N, N))
d = ImageDraw.Draw(body)
for y in range(N):                    # background: the menu's dark blue, lighter at the top
    t = y / N
    d.line([(0, y), (N, y)], fill=(int(62 - 40 * t), int(78 - 50 * t), int(118 - 70 * t), 255))
def at(i, j):                         # a corner of the board, in perspective
    z = 1 / (1 + 0.30 * j)
    return N / 2 + (i - 2) * 330 * z, 330 + 640 * z * z
for j in range(4):
    for i in range(-1, 5):
        c = (226, 200, 155, 255) if (i + j) % 2 else (150, 104, 66, 255)
        d.polygon([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], fill=c)

def figurine(name, size, x, y):
    sheet = Image.open(f"app/assets/art/{name}.png").convert("RGBA")
    h = 192                           # the first frame
    f = sheet.crop((0, 0, h, h))
    f = f.crop(f.getbbox())
    f = f.resize((int(f.width * size / f.height), size), Image.LANCZOS)
    body.alpha_composite(f, (int(x - f.width / 2), int(y - f.height)))
figurine("fig_sentinel_blanc", 360, 700, 640)
figurine("fig_core", 560, 400, 860)

icon = Image.new("RGBA", (N, N))
icon.paste(body, (0, 0), mask)
icon.save("app/packaging/icon.png", optimize=True)
