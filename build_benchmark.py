"""Build CamFailBench and Dev240 from the prompt inventory and shared cameras."""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import shutil
from generate_trajectories import variants, generate
from adapters import encode, FORMATS


def inventory(source):
    groups = defaultdict(list)
    ids, texts = set(), set()
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            ident, text = row["prompt_id"], row["prompt_text"]
            if ident in ids or text in texts:
                raise ValueError("Duplicate prompt: " + ident)
            ids.add(ident)
            texts.add(text)
            groups[row["split"], ident[:2]].append((ident, text))
    if len(ids) != 150:
        raise ValueError("Expected the complete 150-prompt inventory")
    return groups


def build(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = Path(__file__).resolve().parent / "prompts.csv"
    groups = inventory(prompts)
    if prompts != (out / "prompts.csv").resolve():
        shutil.copyfile(prompts, out / "prompts.csv")
    cameras = out / "trajectories"
    generate(cameras / "shared")
    for path in sorted((cameras / "shared").glob("T*.txt")):
        encode(path, cameras)
    for split, count in (("CamFailBench", 24), ("Dev240", 6)):
        dest = out / (split + ".csv")
        with dest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["prompt_id", "category", "prompt_text", "trajectory_id",
                             "trajectory_variant_id", "direction", "trajectory_path"])
            for category in ("NW", "SI", "SO", "SS", "SB"):
                items = sorted(groups[split, category])
                if len(items) != count:
                    raise ValueError(f"Wrong prompt count for {split}/{category}")
                for rank, (pid, prompt) in enumerate(items, 1):
                    for variant, direction in variants(rank):
                        path = "trajectories/shared/" + variant + ".txt"
                        writer.writerow([pid, category, prompt, variant[:3], variant, direction, path])
        print(f"{dest}: {count * 5 * 8} pairs")
    with (out / "formats.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["generator", "steps", "path_template"])
        for name, steps, folder, ext in FORMATS:
            writer.writerow([name, steps, f"trajectories/{folder}/{{trajectory_variant_id}}.{ext}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("CamFailBench"))
    build(parser.parse_args().out)
