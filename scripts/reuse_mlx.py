"""Repack the Ollama Qwen3.5 MLX text tensors without requantization."""

import hashlib, json, shutil, struct
from pathlib import Path
from fetch_mlx import ROOT, REVISIONS


def pack(size):
    store = Path.home() / ".ollama/models"
    gemma = size in ("e4b", "12b")
    layer_root = "model.language_model." if gemma else "language_model."
    data = (
        store
        / "manifests/registry.ollama.ai/library"
        / ("gemma4" if gemma else "qwen3.5")
        / (size + "-mlx")
    ).read_bytes()
    mode = "mxfp8" if size in ("0.8b", "2b") else "nvfp4"
    names = {"e4b": "gemma-4-E4B-mixed", "12b": "gemma-4-12B-NVFP4"}
    out = ROOT / names.get(size, f"Qwen3.5-{size.upper()}-{mode.upper()}")
    out.mkdir(exist_ok=True, parents=True)
    info = {}
    offset = 0
    parts = []
    scales = {}
    for layer in json.loads(data)["layers"]:
        name = layer.get("name", "")
        path = store / "blobs" / layer["digest"].replace(":", "-")
        if name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "generation_config.json"):
            shutil.copyfile(path, out / name)
        if name == "config.json":
            cfg = json.loads(path.read_bytes())
            cfg["quantization"] = {
                "mode": mode,
                "group_size": 32 if mode == "mxfp8" else 16,
                "bits": 8 if mode == "mxfp8" else 4,
            }
            (out / name).write_text(json.dumps(cfg, indent=2))
        if not name.startswith(layer_root):
            continue
        with path.open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            pos = f.tell()
        meta = header.pop("__metadata__", {})
        assert meta.get("quant_type", mode) in ({"nvfp4", "mxfp8"} if gemma else {mode})
        for key, x in header.items():
            if key.endswith(".weight.global_scale"):
                # mlx-lm rejects these. nvfp4_scale.py attaches them after its strict load.
                assert x["dtype"] == "F32" and x["shape"] == []
                with path.open("rb") as f:
                    f.seek(pos + x["data_offsets"][0])
                    layer_name = key.removesuffix(".weight.global_scale").removeprefix(layer_root)
                    scales["language_model.model." + layer_name] = f.read(4)
                continue
            key = key.replace(".weight.scale", ".scales")
            assert key not in info
            x["data_offsets"] = [i + offset for i in x["data_offsets"]]
            info[key] = x
        offset += path.stat().st_size - pos
        parts.append((path, pos))
    header = json.dumps(info, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    tmp = out / "weights.part"
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        for path, pos in parts:
            with path.open("rb") as src:
                src.seek(pos)
                shutil.copyfileobj(src, f, 1024**2)
    assert tmp.stat().st_size == 8 + len(header) + offset
    tmp.replace(out / "model.safetensors")
    if scales:
        head = {k: dict(dtype="F32", shape=[], data_offsets=[4 * i, 4 * i + 4]) for i, k in enumerate(scales)}
        head = json.dumps(head, separators=(",", ":")).encode()
        head += b" " * (-len(head) % 8)
        (out / "global_scales.safetensors").write_bytes(
            struct.pack("<Q", len(head)) + head + b"".join(scales.values())
        )
    if gemma:
        source = {"e4b": "gemma-4-E4B-it-4bit", "12b": "gemma-4-12B-it-4bit"}[size]
        template = ROOT / ("gemma-e4b-template.jinja" if size == "e4b" else source + "/chat_template.jinja")
        if not template.exists():
            raise FileNotFoundError(f"Provide MLX {source} chat_template.jinja from {REVISIONS[source]}")
        shutil.copyfile(template, out / "chat_template.jinja")
    (out / "REVISION").write_text(hashlib.sha256(data).hexdigest())
    print(out, len(info), offset)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("sizes", nargs="+", choices=["0.8b", "2b", "4b", "9b", "e4b", "12b"])
    for s in p.parse_args().sizes:
        pack(s)
