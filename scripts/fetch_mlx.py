"""Fetch only MLX weights and tokenizer metadata for the tested public revisions."""

import argparse, hashlib, json, subprocess, urllib.request
from pathlib import Path

REVISIONS = {
    "Qwen3.5-2B-4bit": "674aaa7240b91e8012fcad5d791b7dfe5ba90207",
    "Qwen3.5-2B-6bit": "ba2bcf03dd5b502646de7e32b003cf538f2ca4d6",
    "Qwen3.5-2B-8bit": "562fb8ea19bbe7565a3ddf5b7d49899ea2c88d2b",
    "gemma-4-12B-it-4bit": "73bcf09092aa277861d5a191b989b666f7f32e8f",
    "gemma-4-12B-it-OptiQ-4bit": "de9e183868050b34bf6b4272518500ffcebf15b3",
    "gemma-4-12B-it-5bit": "a2fa92fa5bdba1fc4be9d927a5d5188c17d87d09",
    "gemma-4-12B-it-6bit": "2fe53aeb9b8686eefa543a60d6aa364c5b219aac",
    "gemma-4-E4B-it-4bit": "475b9088d29754a3379866cf5aeb6b41acd313c2",
    "Spark-X2.6-4B-OptiQ-4bit": "6d83e911abefcbbb9c7c595e6517264f36db03dd",
    "Spark-X2.6-4B-MLX-8bit": "c82f9fceef5e5aba1dac60d5710dac631e24e519",
    "Spark-X2.6-4B-BF16": "12ccdad6047e5a42fc84915b73ec854b50b6cba5",
    "Qwen3.8-27B-2bit": "39d5487ad4442961b64098e15aa11ce05e6f9976",
    "Qwen3.5-4B-BF16": "475632ded9a95863da4e4b235ab9ccbc5d3cc6bf",
    "MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit": "60061fc7499d25ce238e0687154557e504ea690a",
    "Ornith-1.5-9B-OptiQ-4bit": "15fa783d15b32f030b7bf2356940ba5cfb55c8ec",
}
REPOS = {  # the rest are mlx-community/<name>
    "Spark-X2.6-4B-MLX-8bit": "abenzerps/Spark-X2.6-4B-MLX-8bit",
    "Spark-X2.6-4B-BF16": "XHToken/Spark-X2.6-4B",
    "Qwen3.8-27B-2bit": "keXjos/Qwen3.8-27B-mlx-2Bit",
    "Qwen3.5-4B-BF16": "mlx-community/Qwen3.5-4B-MLX-bf16",
}
ROOT = Path(__file__).resolve().parent / "models"


def fetch(name):
    commit = REVISIONS[name]
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    repo = REPOS.get(name, "mlx-community/" + name)
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{repo}/revision/{commit}?blobs=true", timeout=45
    ) as f:
        meta = json.load(f)
    assert meta["sha"] == commit
    for item in sorted(meta["siblings"], key=lambda x: -x["size"]):
        fn = item["rfilename"]
        if Path(fn).name != fn or not fn.endswith((".json", ".jinja", ".safetensors", ".model", ".txt")):
            continue
        dest = folder / fn
        part = folder / (fn + ".part")
        if not dest.exists():
            print(name, fn, item["size"], flush=True)
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--retry",
                    "3",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "45",
                    "--continue-at",
                    "-",
                    "-o",
                    str(part),
                    f"https://huggingface.co/{repo}/resolve/{commit}/{fn}",
                ],
                check=True,
            )
            source = part
        else:
            source = dest
        if source.stat().st_size != item["size"]:
            raise ValueError(fn)
        if "lfs" in item:
            with source.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != item["lfs"]["sha256"]:
                    raise ValueError(fn)
        if source == part:
            part.replace(dest)
    (folder / "REVISION").write_text(commit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=REVISIONS)
    for name in p.parse_args().names:
        fetch(name)
