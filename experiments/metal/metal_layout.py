from functools import partial
import mlx.core as mx
from .metal_tune import shuffle, patch
from .metal_tile import direct, fold
from .metal_trial import trial
from .nvmetal import mma, MMA


def pack(w, sc, g, order=True, zip16=True):
    n, k8 = w.shape
    w = w.reshape(n // 8, 8, k8 // 16, 4, 4)
    sc = sc.reshape(n // 8, 8, k8 // 16, 4, 2)
    if order:
        # Permute row and group bits to the physical order of SIMD lanes.
        lane = mx.arange(32)
        indices = (((lane >> 2) & 4) | ((lane >> 1) & 3)) * 4 + ((lane >> 2) & 2) + (lane & 1)

        def tile(x):
            return x.transpose(0, 2, 1, 3, 4).reshape(-1, 32, x.shape[-1])[:, indices, :]

        w, sc = tile(w), tile(sc)
    if zip16:
        # Each word now contains four adjacent FP4 pairs in parallel halfwords.
        w = w.view(mx.uint16).reshape(-1, 2, 4).transpose(0, 2, 1)
        w = mx.contiguous(w).view(mx.uint32)
    return mx.contiguous(w.reshape(n, k8)), mx.contiguous(sc.reshape(n, -1)), g


def transform(parts, **kw):
    ret = []
    for p in parts:
        ret.append(pack(*p, **kw))
        mx.eval(ret[-1])
    return ret


def reorder(s):
    return s.replace("(row+8*t)*(K/16)+base/16+b", "((row/8+t)*(K/128)+base/128)*64+lane*2")


def zipped(s):
    return patch(
        s,
        "            const uint lo",
        "            const uint fields",
        """            const uint z=packed[t][j/4]>>((j%4)*4);
""",
    )


def fp(s):
    return (
        s.replace("half2 scale[Tiles]", "float2 scale[Tiles]")
        .replace("scale[t]=half2", "scale[t]=float2")
        .replace(
            "float2((as_type<half2>(fields)*16384.0h)*scale[t])",
            "float2(as_type<half2>(fields))*16384.0f*scale[t]",
        )
    )


if __name__ == "__main__":
    for order, zip16 in [(True, False), (False, True), (True, True)]:
        src = reorder(shuffle) if order else shuffle
        if zip16:
            src = zipped(src)
        variants = {"half": src, "fold": fold(fp(src)), "direct": direct(fold(fp(src)))}
        trial(
            f"layout{int(order)}{int(zip16)}",
            {
                key + str(t): partial(mma, parts=4, tiles=t, source=s)
                for key, s in variants.items()
                for t in (1, 2, 4)
            },
            8,
            runs=10,
            transform=partial(transform, order=order, zip16=zip16),
        )
