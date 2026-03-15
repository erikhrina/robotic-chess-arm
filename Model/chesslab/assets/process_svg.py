from pathlib import Path
import cairosvg
from PIL import Image

def split_chess_sprite_svg(svg_path: str, out_dir: str, tile_px: int = 128):
    svg_path = Path(svg_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Render size: 6 tiles wide, 2 tiles high
    png_bytes = cairosvg.svg2png(
        url=str(svg_path),
        output_width=6 * tile_px,
        output_height=2 * tile_px
    )

    img = Image.open(__import__("io").BytesIO(png_bytes)).convert("RGBA")

    order = ["k", "q", "b", "n", "r", "p"]
    rows = [("w", 0), ("b", 1)]  # (prefix, row_index)

    for prefix, r in rows:
        for c, piece in enumerate(order):
            left = c * tile_px
            top = r * tile_px
            right = left + tile_px
            bottom = top + tile_px
            tile = img.crop((left, top, right, bottom))
            tile.save(out_dir / f"{prefix}{piece}.png")

    return img.size

size = split_chess_sprite_svg("Model/assets/Chess_Pieces_Sprite.svg", "Model/assets", tile_px=256)
print("Rendered sprite size:", size)
