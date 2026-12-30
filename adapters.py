"""CamFailBench camera-file adapters for the seven generators in Supplement A.2."""
import json
import numpy as np


FORMATS = (
    ("CameraCtrl", 16, "shared", "txt"),
    ("OmniCamera", 41, "omnicamera", "json"),
    ("UCPE / Wan", 81, "ucpe_wan", "npz"),
    ("Wan2.1-Fun", 81, "wan21_fun", "txt"),
    ("CMG / OpenSora", 16, "shared", "txt"),
    ("Astronex", 17, "astronex", "npz"),
    ("MotionCtrl / VC", 16, "motionctrl_vc", "json"),
)


def resample(c2w, count):
    """Linear camera centers, spherical interpolation of camera orientations."""
    t = np.linspace(0., 1., len(c2w))
    u = np.linspace(0., 1., count)
    out = np.tile(np.eye(4), (count, 1, 1))
    # All shared cameras rotate only around y. Unwrapped yaw interpolation
    # is exactly shortest-arc SLERP on this subgroup of SO(3).
    if not np.allclose(c2w[:, :3, 1], [0., 1., 0.], atol=1e-7):
        raise ValueError("Expected yaw-only CamFailBench data")
    yaw = np.unwrap(np.arctan2(c2w[:, 0, 2], c2w[:, 2, 2]))
    angles = np.interp(u, t, yaw)
    out[:, 0, 0] = out[:, 2, 2] = np.cos(angles)
    out[:, 0, 2] = np.sin(angles)
    out[:, 2, 0] = -np.sin(angles)
    for axis in range(3):
        out[:, axis, 3] = np.interp(u, t, c2w[:, axis, 3])
    return out


def omni_string(camera):
    # Undo the loader's axis conversion and convert centers to its numerical scale.
    x = camera.copy()
    x[:3, 3] *= 100
    x[:3, 1] *= -1
    rows = x[:, [2, 0, 1, 3]].T
    return " ".join("[" + " ".join(f"{v:.10f}" for v in row) + "]" for row in rows)


def encode(source, root):
    for _, _, folder, _ in FORMATS:
        (root / folder).mkdir(parents=True, exist_ok=True)
    stem = source.stem
    table = np.loadtxt(source, skiprows=1)
    if table.shape != (16, 19) or not np.isfinite(table).all():
        raise ValueError(f"Invalid trajectory in {source}")
    if not np.allclose(table[:, 1:7], table[0, 1:7]):
        raise ValueError("Expected fixed intrinsics")
    fx, fy, cx, cy = table[0, 1:5]
    w2c = np.tile(np.eye(4), (16, 1, 1))
    w2c[:, :3, :] = table[:, 7:].reshape(16, 3, 4)
    c2w = np.linalg.inv(w2c)

    relative = (w2c @ c2w[0])[:, :3].reshape(16, 12)
    (root / "motionctrl_vc" / (stem + ".json")).write_text(
        json.dumps(relative.tolist(), indent=2) + "\n", encoding="utf-8")
    omni = {f"frame{i}": {"cam01": omni_string(cam)}
            for i, cam in enumerate(resample(c2w, 41))}
    (root / "omnicamera" / (stem + ".json")).write_text(
        json.dumps(omni, indent=2) + "\n", encoding="utf-8")
    poses = resample(np.linalg.inv(c2w[0]) @ c2w, 81)
    np.savez(root / "ucpe_wan" / (stem + ".npz"), pose=poses[:, :3, :],
             x_fov=np.degrees(2 * np.arctan(0.5 / fx)), xi=0.)
    wan = np.tile(table[0], (81, 1))
    wan[:, 0] = np.interp(np.linspace(0, 1, 81), np.linspace(0, 1, 16), table[:, 0])
    wan[:, 7:] = np.linalg.inv(resample(c2w, 81))[:, :3, :].reshape(81, 12)
    with (root / "wan21_fun" / source.name).open("w", encoding="ascii", newline="\n") as f:
        f.write(source.read_text(encoding="ascii").splitlines()[0] + "\n")
        np.savetxt(f, wan, fmt="%.9f")
    K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]], dtype=np.float32)
    np.savez(root / "astronex" / (stem + ".npz"),
             viewmats=np.linalg.inv(resample(c2w, 17)).astype(np.float32),
             Ks=np.tile(K, (17, 1, 1)))
