from functools import partial
from .nvmetal import mma, MMA
from .metal_trial import trial
from .metal_tune import pair, shuffle, patch


def fold(src):
    return src.replace(
        "float2(nvscale(sc[idx]),nvscale(sc[idx+1]))", "float2(nvscale(sc[idx]),nvscale(sc[idx+1]))*16384.0f"
    ).replace("*16384.0f*scale[t]", "*scale[t]")


def direct(src):
    return (
        patch(
            src,
            "threadgroup float2 exchange",
            "if(part==0)",
            """
threadgroup float2 exchange[(P-1)*Tiles*32];
if(part){
#pragma unroll
for(uint t=0;t<Tiles;t++){
    exchange[((part-1)*Tiles+t)*32+lane]=float2(accum[t].thread_elements()[0],accum[t].thread_elements()[1]);
}}
threadgroup_barrier(mem_flags::mem_threadgroup);
""",
        )
        .replace(
            "float2 result=exchange[t*32+lane];",
            "float2 result=float2(accum[t].thread_elements()[0],accum[t].thread_elements()[1]);",
        )
        .replace("exchange[(p*Tiles+t)*32+lane]", "exchange[((p-1)*Tiles+t)*32+lane]")
    )


def half2(src):
    return (
        src.replace("float2 scale[Tiles]", "half2 scale[Tiles]")
        .replace("scale[t]=float2", "scale[t]=half2")
        .replace(
            "float2(as_type<half2>(fields))*16384.0f*scale[t]",
            "float2((as_type<half2>(fields)*16384.0h)*scale[t])",
        )
    )


if __name__ == "__main__":
    for kind in ["gate", "down"]:
        variants = dict(
            scalar=MMA, packed=pair, fold=fold(pair), reduction=direct(fold(pair)), half=half2(pair), fast=shuffle
        )
        trial("tile1", {key: partial(mma, parts=4, tiles=1, source=s) for key, s in variants.items()}, 8, kind, 12)
        trial("tile2", {key: partial(mma, parts=4, tiles=2, source=s) for key, s in variants.items()}, 8, kind, 8)
