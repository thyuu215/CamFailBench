"""CamFailBench shared input cameras, Supplement A.1 (Eqs. S1–S2 and Table S2)."""
from pathlib import Path
import numpy as np

# Index in each tuple is (one-based rank within split and scene category - 1) % 2.
SETTINGS = (
    ("T00_static", ("none",)),
    ("T01_small_yaw", ("left", "right")),
    ("T02_large_yaw", ("right", "left")),
    ("T03_forward", ("forward",)),
    ("T04_backward", ("backward",)),
    ("T05_lateral", ("left", "right")),
    ("T06_orbit", ("counter_clockwise", "clockwise")),
    ("T07_forward_orbit", ("clockwise", "counter_clockwise")),
)
# The timestamps preserve the shared file layout. Motion is uniform in sample index.
CLOCK = [195562033, 195828967, 196095900, 196396200, 196663133, 196963433,
         197230367, 197530667, 197797600, 198097900, 198364833, 198665133,
         198932067, 199232367, 199499300, 199799600]
INTRINSICS = (0.507650910, 0.902490531, 0.5, 0.5)


def variants(rank):
    if rank < 1:
        raise ValueError("Use a one-based rank")
    for name, choices in SETTINGS:
        direction = choices[(rank - 1) % len(choices)]
        yield name + ("_" + direction if len(choices) > 1 else ""), direction


def path_samples(variant, direction):
    """Return world-space centers and camera-to-world yaw angles in radians."""
    t = np.linspace(0., 1., 16)
    c, yaw = np.zeros((16, 3)), np.zeros(16)
    setting = int(variant[1:3])
    side = 1 if direction in ("right", "clockwise") else -1
    if setting in (1, 2):
        yaw = side * t * np.deg2rad(15 if setting == 1 else 45)
    elif setting in (3, 4):
        c[:, 2] = t * (0.20 if setting == 3 else -0.20)
    elif setting == 5:
        c[:, 0] = side * t * 0.25
    elif setting in (6, 7):
        radius = 0.45
        alpha, advance = (30, 0.) if setting == 6 else (25, 0.15)
        phi = t * np.deg2rad(alpha)
        c[:, 0] = -side * radius * np.sin(phi)
        c[:, 2] = radius * (1 - np.cos(phi)) + t * advance
        yaw = np.arctan2(-c[:, 0], radius - c[:, 2])
    elif setting != 0:
        raise ValueError(variant)
    return c, yaw


def camera_rows(variant, direction):
    center, yaw = path_samples(variant, direction)
    w2c = np.tile(np.eye(3, 4), (16, 1, 1))
    w2c[:, 0, 0] = w2c[:, 2, 2] = np.cos(yaw)
    w2c[:, 0, 2] = -np.sin(yaw)
    w2c[:, 2, 0] = np.sin(yaw)
    w2c[:, :, 3] = -(w2c[:, :, :3] @ center[:, :, None])[:, :, 0]
    return np.column_stack((CLOCK, np.tile((*INTRINSICS, 0., 0.), (16, 1)),
                            w2c.reshape(16, 12)))


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for variant, direction in sorted(set(variants(1)) | set(variants(2))):
        with (folder / (variant + ".txt")).open("w", encoding="ascii", newline="\n") as f:
            f.write("camdoctor_" + variant + "\n")
            np.savetxt(f, camera_rows(variant, direction), fmt="%.9f")


if __name__ == "__main__":
    generate("CamFailBench/trajectories/shared")
