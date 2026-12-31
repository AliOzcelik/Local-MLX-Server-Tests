from .metal_trial import trial
from .nvmetal import single, wide, SINGLE, WIDE
from functools import partial

v = {f"lanes{l}_{mode}": partial(wide, lanes=l, fast=mode) for l in (8, 16, 32) for mode in (False, True, 2)}
trial("width2", v, 2, runs=12)
v = {f"rows{r}_{mode}": partial(single, rows=r, fast=mode) for r in (1, 2, 4, 8) for mode in (False, True, 2)}
trial("rows", v, runs=12)
