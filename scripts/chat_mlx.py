"""mlx_lm.chat for a local model folder, with NVFP4 global scales attached after loading."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
import sys
from pathlib import Path
import mlx_lm.chat as chat
from fetch_mlx import ROOT
from nvfp4_scale import attach

folder = ROOT / Path(sys.argv[1]).name
load = chat.load


def load_scaled(path, *args, **kwargs):
    result = load(path, *args, **kwargs)
    attach(result[0], Path(path))
    return result


chat.load = load_scaled
sys.argv = ["mlx_lm.chat", "--model", str(folder), "--temp", "0", "--seed", "42", "--prefill-step-size", "512", *sys.argv[2:]]
chat.main()
