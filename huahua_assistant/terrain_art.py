"""S8 terrain artwork from the same extracted atlas as the existing paint frames."""
from functools import lru_cache
from pathlib import Path

from PIL import Image

from .models import TileState

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "terrain"


@lru_cache(maxsize=32)
def _source(name: str) -> Image.Image:
    with Image.open(ASSET_DIR / f"{name}.png") as source:
        return source.convert("RGBA")


@lru_cache(maxsize=128)
def terrain_icon(state: TileState, size: int) -> Image.Image:
    """Blank paper + brush, black-hole void, ice-cube obstacle; no text overlay."""
    size = max(1, int(size))
    name = {TileState.VOID: "void", TileState.BLOCKED: "blocked_ice",
            TileState.FADED: "faded"}.get(state, "blank_base")
    tile = _source(name).resize((size, size), Image.Resampling.LANCZOS)
    if state == TileState.BLANK:
        brush = _source("blank_brush")
        width = max(1, round(size * .60))
        height = max(1, round(width * brush.height / brush.width))
        brush = brush.resize((width, height), Image.Resampling.LANCZOS)
        tile.alpha_composite(brush, ((size-width)//2, (size-height)//2))
    return tile


@lru_cache(maxsize=64)
def initial_marker(completed: bool, size: int) -> Image.Image:
    """Original yellow/white exclamation badge for unfinished/finished goals."""
    name = "initial_completed" if completed else "initial_pending"
    return _source(name).resize((max(1, size), max(1, size)), Image.Resampling.LANCZOS)
