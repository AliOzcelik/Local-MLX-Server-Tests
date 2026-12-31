from functools import partial
from .nvmetal import mma
from .metal_trial import trial

trial("mma", {f"parts{p}": partial(mma, parts=p) for p in (2, 4, 8, 16)}, width=8, runs=8)
