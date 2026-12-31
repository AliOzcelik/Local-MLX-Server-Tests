from functools import partial
from .nvmetal import mma
from .metal_trial import trial
from .metal_tune import shuffle, patch
from .metal_tile import direct, fold
from .metal_layout import fp


def pairscale(src):
    return src.replace(
        "float2(nvscale(sc[idx]),nvscale(sc[idx+1]))*16384.0f",
        "float2(as_type<half2>(ushort2(*((const device uchar2*)(sc+idx)))<<7))*4194304.0f",
    )


def vec8(src):
    return patch(
        src,
        "    bfloat4 left",
        "    uint4 packed",
        """    vec<bfloat,8> left[2],right[2];
    #pragma unroll
    for(int h=0;h<2;h++){
        left[h]=((const device vec<bfloat,8>*)xp)[h];
        right[h]=((const device vec<bfloat,8>*)(xp+K))[h];
    }
""",
    ).replace("[j/4][j%4]", "[j/8][j%8]")


def frag(src):
    return src.replace(
        "X.thread_elements()[0]=float(left[j/4][j%4]);\n        X.thread_elements()[1]=float(right[j/4][j%4]);",
        "reinterpret_cast<thread float2&>(X.thread_elements())=float2(left[j/4][j%4],right[j/4][j%4]);",
    ).replace(
        "W.thread_elements()[0]=values.x;\n            W.thread_elements()[1]=values.y;",
        "reinterpret_cast<thread float2&>(W.thread_elements())=values;",
    )


base = fold(fp(shuffle))
combined = pairscale(direct(frag(base)))
if __name__ == "__main__":
    for kind in ("gate", "down"):
        variants = dict(
            half=shuffle,
            fold=base,
            direct=direct(base),
            pairscale=pairscale(base),
            frag=frag(base),
            combo=combined,
            vec8=vec8(combined),
        )
        trial(
            "native_layout",
            {name: partial(mma, parts=4, tiles=1, source=src) for name, src in variants.items()},
            8,
            kind,
            14,
        )
