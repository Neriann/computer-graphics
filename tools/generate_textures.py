#!/usr/bin/env python3
"""Generates the texture set used by laboratory 3.

Every texture is written to assets/textures as an 8-bit RGB PNG, so the
application can load all of them from the filesystem with stb_image.  The
emissive textures are based on a tileable Perlin noise implementation.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

SIZE = 512
OUTPUT = os.path.join(os.path.dirname(__file__), "..", "assets", "textures")

rng = np.random.default_rng(20261108)


def save(name: str, rgb: np.ndarray) -> None:
    os.makedirs(OUTPUT, exist_ok=True)
    data = np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(data, "RGB").save(os.path.join(OUTPUT, name), optimize=True)
    print("wrote", os.path.join(OUTPUT, name), data.shape)


def grid_coords(size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    axis = (np.arange(size, dtype=np.float32) + 0.5) / size
    return np.meshgrid(axis, axis, indexing="xy")


def fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def perlin(size: int, resolution: int, seed: int) -> np.ndarray:
    """Tileable 2D Perlin noise in [-1, 1]."""
    rng = np.random.default_rng(seed)
    angles = rng.random((resolution, resolution), dtype=np.float32) * (2.0 * np.pi)
    gradients = np.stack((np.cos(angles), np.sin(angles)), axis=-1)

    coords = np.arange(size, dtype=np.float32) * (resolution / size)
    x, y = np.meshgrid(coords, coords, indexing="xy")

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    xf = x - x0
    yf = y - y0
    x1 = (x0 + 1) % resolution
    y1 = (y0 + 1) % resolution
    x0 %= resolution
    y0 %= resolution

    def dot(ix: np.ndarray, iy: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        gx = gradients[iy, ix, 0]
        gy = gradients[iy, ix, 1]
        return gx * dx + gy * dy

    n00 = dot(x0, y0, xf, yf)
    n10 = dot(x1, y0, xf - 1.0, yf)
    n01 = dot(x0, y1, xf, yf - 1.0)
    n11 = dot(x1, y1, xf - 1.0, yf - 1.0)

    u = fade(xf)
    v = fade(yf)
    nx0 = n00 * (1.0 - u) + n10 * u
    nx1 = n01 * (1.0 - u) + n11 * u
    return nx0 * (1.0 - v) + nx1 * v


def fbm(size: int, base_resolution: int, octaves: int, seed: int,
        persistence: float = 0.5) -> np.ndarray:
    result = np.zeros((size, size), dtype=np.float32)
    amplitude = 1.0
    total = 0.0
    for octave in range(octaves):
        result += amplitude * perlin(size, base_resolution << octave, seed + octave * 101)
        total += amplitude
        amplitude *= persistence
    return result / total


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hash_grid(size: int, cells: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.random((cells, cells), dtype=np.float32)
    coords = (np.arange(size) * cells // size) % cells
    return values[np.ix_(coords, coords)]


def colorize(value: np.ndarray, dark: tuple[float, float, float],
             light: tuple[float, float, float]) -> np.ndarray:
    dark_array = np.array(dark, dtype=np.float32)
    light_array = np.array(light, dtype=np.float32)
    return dark_array + (light_array - dark_array) * value[..., None]


def make_grid_textures() -> None:
    x, y = grid_coords()
    cells = 8
    cell = 1.0 / cells
    fx = np.mod(x, cell) / cell
    fy = np.mod(y, cell) / cell
    inside_x = smoothstep(0.0, 0.045, fx) * smoothstep(0.0, 0.045, 1.0 - fx)
    inside_y = smoothstep(0.0, 0.045, fy) * smoothstep(0.0, 0.045, 1.0 - fy)
    inner = inside_x * inside_y
    line = 1.0 - inner

    panel_id = hash_grid(SIZE, cells, 11)
    glow = fbm(SIZE, 8, 4, 21)
    surface = 0.25 + 0.35 * glow + 0.2 * panel_id

    rgb = colorize(inner * surface, (0.025, 0.035, 0.055), (0.10, 0.16, 0.23))
    rgb += line[..., None] * np.array([0.10, 0.62, 0.78], dtype=np.float32)
    rgb += (np.maximum(glow - 0.25, 0.0) * inner)[..., None] * np.array(
        [0.05, 0.25, 0.35], dtype=np.float32)
    save("albedo_grid.png", rgb)

    specular = 0.12 + 0.55 * inner * (0.35 + 0.65 * panel_id) + 0.30 * line
    specular += 0.12 * smoothstep(0.1, 0.7, glow) * inner
    save("specular_grid.png", np.repeat(np.clip(specular, 0.0, 1.0)[..., None], 3, axis=2))


def make_brick_textures() -> None:
    x, y = grid_coords()
    rows = 8
    cols = 4
    row = np.floor(y * rows).astype(np.int32)
    offset = np.where(row % 2 == 0, 0.0, 0.5 / cols)
    bx = np.mod(x + offset, 1.0 / cols) / (1.0 / cols)
    by = np.mod(y * rows, 1.0)
    gap = 0.055
    mortar = (bx < gap) | (bx > 1.0 - gap) | (by < gap * 2.2) | (by > 1.0 - gap * 2.2)

    brick_id = hash_grid(SIZE, 32, 31)
    grain = fbm(SIZE, 16, 4, 32)
    shade = 0.30 + 0.25 * brick_id + 0.10 * grain

    brick_rgb = colorize(shade, (0.28, 0.075, 0.045), (0.82, 0.34, 0.19))
    rgb = np.where(mortar[..., None], np.array([0.28, 0.27, 0.25], dtype=np.float32), brick_rgb)
    rgb += (~mortar)[..., None] * grain[..., None] * np.array([0.08, 0.03, 0.02], dtype=np.float32)
    save("albedo_bricks.png", rgb)

    specular = np.where(mortar, 0.04, 0.35 + 0.45 * brick_id + 0.15 * grain)
    save("specular_bricks.png", np.repeat(np.clip(specular, 0.0, 1.0)[..., None], 3, axis=2))


def make_wood_textures() -> None:
    x, y = grid_coords()
    planks = 5
    plank = np.floor(x * planks).astype(np.int32)
    px = np.mod(x * planks, 1.0)
    gap = (px < 0.025) | (px > 0.975)
    plank_id = hash_grid(SIZE, planks, 41)
    noise = fbm(SIZE, 8, 4, 42)
    rings = 0.5 + 0.5 * np.sin((y * 26.0 + noise * 7.0 + plank_id * 5.0) * np.pi)
    grain = smoothstep(0.2, 0.85, rings) * 0.7 + 0.3 * (0.5 + 0.5 * noise)
    knot_x = np.mod(x * 9.0 + 0.3, 3.0) - 0.5
    knot_y = np.mod(y * 17.0 + 0.1, 2.0) - 0.25
    knot = 1.0 - smoothstep(0.0, 0.22, np.sqrt(knot_x * knot_x + knot_y * knot_y))
    tone = 0.35 + 0.35 * plank_id + 0.2 * grain - 0.18 * knot

    rgb = colorize(tone, (0.16, 0.07, 0.025), (0.68, 0.38, 0.15))
    rgb = np.where(gap[..., None], np.array([0.06, 0.028, 0.012], dtype=np.float32), rgb)
    save("albedo_wood.png", rgb)

    specular = np.where(gap, 0.03, 0.28 + 0.35 * grain + 0.15 * plank_id - 0.15 * knot)
    save("specular_wood.png", np.repeat(np.clip(specular, 0.0, 1.0)[..., None], 3, axis=2))


def make_marble_textures() -> None:
    x, y = grid_coords()
    noise = fbm(SIZE, 6, 5, 51)
    warp = fbm(SIZE, 4, 3, 52)
    vein_field = x * 7.0 + y * 3.0 + noise * 4.0 + warp * 1.5
    veins = np.abs(np.sin(vein_field * np.pi))
    vein = smoothstep(0.0, 0.16, veins) ** 0.4
    fine = smoothstep(0.55, 0.75, np.abs(np.sin((x * 31.0 + y * 17.0 + noise * 9.0) * np.pi)))

    base = 0.70 + 0.25 * smoothstep(-0.5, 0.8, noise)
    rgb = colorize(base, (0.60, 0.60, 0.63), (0.96, 0.96, 0.94))
    rgb *= (0.55 + 0.45 * vein)[..., None]
    rgb += fine[..., None] * np.array([0.05, 0.04, 0.05], dtype=np.float32)
    rgb *= np.array([1.0, 0.99, 0.96], dtype=np.float32)
    save("albedo_marble.png", rgb)

    specular = 0.45 + 0.5 * vein + 0.08 * noise
    save("specular_marble.png", np.repeat(np.clip(specular, 0.0, 1.0)[..., None], 3, axis=2))


def make_metal_textures() -> None:
    x, y = grid_coords()
    cells = 4
    cell = 1.0 / cells
    fx = np.mod(x, cell) / cell
    fy = np.mod(y, cell) / cell
    edge = np.maximum(
        smoothstep(0.0, 0.018, fx) * smoothstep(0.0, 0.018, 1.0 - fx),
        smoothstep(0.0, 0.018, fy) * smoothstep(0.0, 0.018, 1.0 - fy),
    )
    panel_id = hash_grid(SIZE, cells, 61)
    brushed = fbm(SIZE, 64, 3, 62)
    brushed = 0.5 + 0.5 * np.sin(y * 900.0 + brushed * 20.0)
    rivet_x = np.mod(x, cell) - cell * 0.5
    rivet_y = np.mod(y, cell) - cell * 0.5
    rivet_distance = np.sqrt(rivet_x * rivet_x + rivet_y * rivet_y)
    rivet = 1.0 - smoothstep(0.012, 0.02, rivet_distance)
    rivet_ring = smoothstep(0.018, 0.024, rivet_distance) * (1.0 - smoothstep(0.024, 0.03, rivet_distance))

    base = 0.18 + 0.20 * panel_id + 0.10 * brushed
    rgb = colorize(edge * base + (1.0 - edge) * 0.04,
                   (0.025, 0.03, 0.035), (0.42, 0.46, 0.50))
    rgb += rivet[..., None] * np.array([0.35, 0.38, 0.42], dtype=np.float32)
    rgb -= rivet_ring[..., None] * np.array([0.10, 0.10, 0.10], dtype=np.float32)
    save("albedo_metal.png", rgb)

    specular = 0.45 * edge + 0.35 * brushed * edge + 0.8 * rivet
    save("specular_metal.png", np.repeat(np.clip(specular, 0.0, 1.0)[..., None], 3, axis=2))


def make_floor_textures() -> None:
    x, y = grid_coords()
    cells = 4
    cell = 1.0 / cells
    fx = np.mod(x, cell) / cell
    fy = np.mod(y, cell) / cell
    grout = (fx < 0.035) | (fx > 0.965) | (fy < 0.035) | (fy > 0.965)
    tile_id = hash_grid(SIZE, cells, 71)
    noise = fbm(SIZE, 8, 5, 72)
    speckle = fbm(SIZE, 64, 2, 73)

    base = 0.30 + 0.18 * tile_id + 0.16 * noise
    rgb = colorize(base, (0.14, 0.14, 0.15), (0.52, 0.50, 0.46))
    rgb += (speckle * 0.05)[..., None]
    rgb = np.where(grout[..., None], np.array([0.055, 0.055, 0.06], dtype=np.float32), rgb)
    save("albedo_floor.png", rgb)

    specular = np.where(grout, 0.03, 0.30 + 0.30 * tile_id + 0.12 * noise)
    save("specular_floor.png", np.repeat(np.clip(specular, 0.0, 1.0)[..., None], 3, axis=2))


def make_emissive_noise() -> None:
    x, y = grid_coords()
    cells = 4
    grid = np.maximum(
        smoothstep(0.0, 0.02, np.mod(x, 1.0 / cells) * cells) *
        smoothstep(0.0, 0.02, 1.0 - np.mod(x, 1.0 / cells) * cells),
        smoothstep(0.0, 0.02, np.mod(y, 1.0 / cells) * cells) *
        smoothstep(0.0, 0.02, 1.0 - np.mod(y, 1.0 / cells) * cells),
    )
    noise = fbm(SIZE, 6, 5, 81)
    noise2 = fbm(SIZE, 10, 4, 82)
    field = noise * 0.65 + noise2 * 0.35
    glow = smoothstep(-0.30, 0.30, field)
    palette = colorize(smoothstep(-0.5, 0.9, noise2), (0.04, 0.28, 0.85), (1.0, 0.22, 0.72))
    rgb = (0.10 + 0.90 * glow)[..., None] * palette
    rgb += (grid * 0.30 * glow)[..., None] * np.array([0.2, 0.9, 1.0], dtype=np.float32)
    rgb += smoothstep(0.40, 0.70, field)[..., None] * np.array([0.75, 0.90, 1.0], dtype=np.float32)
    save("emissive_noise.png", rgb)


def make_emissive_circuit() -> None:
    x, y = grid_coords()
    cells_x = 8
    cells_y = 5
    fx = np.mod(x, 1.0 / cells_x) * cells_x
    fy = np.mod(y, 1.0 / cells_y) * cells_y
    horizontal = smoothstep(0.0, 0.035, fy) * smoothstep(0.0, 0.035, 1.0 - fy)
    vertical = smoothstep(0.0, 0.03, fx) * smoothstep(0.0, 0.03, 1.0 - fx)
    active_rows = hash_grid(SIZE, cells_y, 91)
    active_cols = hash_grid(SIZE, cells_x, 92)
    lines = horizontal * active_rows + vertical * active_cols
    lines = np.clip(lines, 0.0, 1.0)
    nodes = (1.0 - smoothstep(0.0, 0.06, np.abs(fx - 0.5))) * \
            (1.0 - smoothstep(0.0, 0.06, np.abs(fy - 0.5)))
    noise = 0.7 + 0.3 * (0.5 + 0.5 * fbm(SIZE, 16, 3, 93))
    rgb = (lines * noise)[..., None] * np.array([0.25, 0.85, 1.0], dtype=np.float32)
    rgb += (nodes * 0.9)[..., None] * np.array([1.0, 0.75, 0.35], dtype=np.float32)
    save("emissive_circuit.png", rgb)


if __name__ == "__main__":
    make_grid_textures()
    make_brick_textures()
    make_wood_textures()
    make_marble_textures()
    make_metal_textures()
    make_floor_textures()
    make_emissive_noise()
    make_emissive_circuit()
