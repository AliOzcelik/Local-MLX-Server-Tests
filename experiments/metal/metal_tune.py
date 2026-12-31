from functools import partial
from .nvmetal import mma, MMA
from .metal_trial import trial


def patch(src, start, end, body):
    return src[: src.index(start)] + body + src[src.index(end, src.index(start)) :]


pair = patch(
    MMA,
    "            uint2 z",
    "            simdgroup_float8x8 W;",
    """
            const uint lo=packed[t][j/8],hi=packed[t][j/8+2];
            const uint shift=(j%8)*4;
            const uint z=((lo>>shift)&15u)|(((hi>>shift)&15u)<<16);
            const uint fields=((z&0x00070007u)<<9)|((z&0x00080008u)<<12);
            float2 values=float2(as_type<half2>(fields))*16384.0f*scale[t];
""",
)
vector = (
    pair.replace(
        "    uint4 packed[Tiles];",
        """    bfloat4 left[4],right[4];
    #pragma unroll
    for(int h=0;h<4;h++){
        left[h]=((const device bfloat4*)xp)[h];
        right[h]=((const device bfloat4*)(xp+K))[h];
    }
    uint4 packed[Tiles];""",
    )
    .replace("float(xp[j])", "float(left[j/4][j%4])")
    .replace("float(xp[K+j])", "float(right[j/4][j%4])")
)
half = (
    vector.replace("float2 scale[Tiles]", "half2 scale[Tiles]")
    .replace("scale[t]=float2", "scale[t]=half2")
    .replace(
        "float2(as_type<half2>(fields))*16384.0f*scale[t]", "float2((as_type<half2>(fields)*16384.0h)*scale[t])"
    )
)
shuffle = patch(
    half,
    "            const uint lo",
    "            const uint fields",
    """
            const uint lo=packed[t][j/8],hi=packed[t][j/8+2];
            const uint joined=(j%8<4)? ((lo&65535u)|(hi<<16)):((lo>>16)|(hi&0xffff0000u));
            const uint z=joined>>((j%4)*4);
""",
)
if __name__ == "__main__":
    for kind in ("gate", "down"):
        trial(
            "decode",
            {
                key: partial(mma, parts=4, source=src)
                for key, src in zip(
                    ("basic", "packed", "vector", "half", "shuffle"), (MMA, pair, vector, half, shuffle)
                )
            },
            8,
            kind,
        )
        trial(
            "tiles",
            {f"tile{t}": partial(mma, parts=4, tiles=t, source=shuffle) for t in (1, 2, 3, 4, 5, 6, 8)},
            8,
            kind,
        )
