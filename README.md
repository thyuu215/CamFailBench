# CamFailBench

Camera inputs and prompt pairing for *CamDoctor: Benchmarking, Diagnosing, and Correcting Failures in Camera-Controlled Video Generation*.

Haoyu Tang, Lisheng Wen, Lei Zhang · Chongqing University

[Dataset on Hugging Face](https://huggingface.co/datasets/thyuu215/CamFailBench)

## Build the benchmark

Use Python 3.9+ with NumPy. The build runs on CPU and needs no model weights.

```sh
python -m pip install -r requirements.txt
python build_benchmark.py --out ./benchmark
```

The output contains `CamFailBench.csv` (960 evaluation inputs), `Dev240.csv` (240 development inputs), `prompts.csv`, `formats.csv` and a `trajectories/` directory. All file references are relative to the output directory. The build overwrites the generated files in the chosen output directory.

- `generate_trajectories.py` implements the eight settings and 13 directional variants in Supplement A.1. It preserves the normalized intrinsics and sample timestamps. The motion parameter is the normalized sample index.
- `build_benchmark.py` ranks prompt IDs within each category and split, then assigns odd/even directions according to Table S2. The two splits are disjoint.
- `adapters.py` exports the camera input files used with the seven generators in Supplement A.2. Camera centers are linearly interpolated. The shared rotations are all about the y-axis, so interpolating unwrapped yaw follows the shortest rotation arc.

## Read a sample

```python
import csv
from pathlib import Path
import numpy as np

root = Path("benchmark")
with (root / "CamFailBench.csv").open(encoding="utf-8") as f:
    row = next(r for r in csv.DictReader(f)
               if r["prompt_id"] == "SO003" and r["trajectory_id"] == "T07")
with (root / "formats.csv").open(encoding="utf-8") as f:
    fmt = {r["generator"]: r["path_template"] for r in csv.DictReader(f)}
source = root / row["trajectory_path"]
poses = np.loadtxt(source, skiprows=1)[:, 7:].reshape(16, 3, 4)
native = root / fmt["Astronex"].format(**row)
with np.load(native) as camera:
    print(row["prompt_text"], poses.shape, camera["viewmats"].shape)
```

Each row selects one file for the chosen generator. Pass the corresponding prompt and camera data to that generator's own input pipeline. Model-specific inference, native ray encoding and camera conditioning are performed by the respective generators. See Tables S8–S9 in the supplement for native settings and adapters.

## Citation

```bibtex
@article{tang2026camdoctor,
  title   = {{CamDoctor}: Benchmarking, Diagnosing, and Correcting
             Failures in Camera-Controlled Video Generation},
  author  = {Haoyu Tang and Lisheng Wen and Lei Zhang},
  journal = {arXiv preprint arXiv:2612.48447},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.48447},
  url     = {https://arxiv.org/abs/2612.48447}
}
```
