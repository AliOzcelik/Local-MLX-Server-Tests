"""Specialized NVFP4/BF16 Metal experiments. Group size 16, rows packed as U32."""

from functools import lru_cache
import mlx.core as mx

HEADER = r"""
inline float nvscale(uchar code) {
    ushort b=ushort(code&127);
    ushort bits=(b<<7) | ((code&128)<<8) | ((b==127)?0x4000:0);
    return float(as_type<half>(bits))*256.0f;
}
inline float4 unpack4(uint v) {
    uint4 codes=(uint4(v)>>uint4(0,4,8,12))&15u;
    ushort4 fields=ushort4(((codes&7u)<<9)|((codes&8u)<<12));
    return float4(as_type<half4>(fields))*16384.0f;
}
inline float four(float4 a,float4 b) {
    return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
}
"""
SINGLE = r"""
const uint id=thread_position_in_grid.x;
const uint lane=id%32, row0=(id/32)*R;
float acc[R]={};
for(uint i=lane;i<K/8;i+=32){
    const device bfloat4 *xs=(const device bfloat4*)x;
    float4 a=float4(xs[2*i]), b=float4(xs[2*i+1]);
    #pragma unroll
    for(uint j=0;j<R;j++){
        uint r=row0+j;
        uint code=w[r*(K/8)+i];
        float s=nvscale(sc[r*(K/16)+i/2]);
        float v=four(a,unpack4(code))+four(b,unpack4(code>>16));
        acc[j]+=s*v;
    }
}
#pragma unroll
for(uint j=0;j<R;j++){
    float val=simd_sum(acc[j]);
    if(lane==0) y[row0+j]=bfloat(val*(gs/2688.0f));
}
"""


@lru_cache(None)
def build(source, fast):
    return mx.fast.metal_kernel(
        name="bilig_nv",
        input_names=["x", "w", "sc", "gs"],
        output_names=["y"],
        header=HEADER,
        source=source,
        compile_options=dict(math_mode="relaxed" if fast == 2 else "fast" if fast else "safe"),
    )


def single(x, w, sc, gs, rows=4, threads=64, fast=False, source=SINGLE):
    k = x.shape[-1]
    n = w.shape[0]
    assert x.size == k and k % 256 == 0 and n % (threads // 32 * rows) == 0
    return build(source, fast)(
        inputs=[x, w, sc, gs],
        template=[("K", k), ("R", rows)],
        grid=(n // rows * 32, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[x.shape[:-1] + (n,)],
        output_dtypes=[mx.bfloat16],
    )[0]


WIDE = r"""
const uint id=thread_position_in_grid.x;
const uint row=id/L, lane=id%L;
float sum[M]={};
for(uint g=lane;g<K/16;g+=L){
    uint idx=row*(K/16)+g;
    uint2 p=((const device uint2*)w)[idx];
    float s=nvscale(sc[idx]);
    float4 v[4]={unpack4(p.x),unpack4(p.x>>16),unpack4(p.y),unpack4(p.y>>16)};
    #pragma unroll
    for(uint m=0;m<M;m++){
        const device bfloat4 *a=(const device bfloat4*)(x+m*K+16*g);
        float d=0;
        #pragma unroll
        for(uint t=0;t<4;t++) d+=dot(v[t],float4(a[t]));
        sum[m]+=d*s;
    }
}
#pragma unroll
for(uint m=0;m<M;m++){
    float val=sum[m];
    #pragma unroll
    for(uint n=L/2;n>0;n/=2) val+=simd_shuffle_down(val,n);
    if(lane==0) y[m*N+row]=bfloat(val*(gs/2688.0f));
}
"""


def wide(x, w, sc, gs, lanes=32, threads=64, fast=False, source=WIDE):
    k = x.shape[-1]
    n = w.shape[0]
    m = x.size // k
    assert k % 16 == 0 and (n * lanes) % threads == 0
    return build(source, fast)(
        inputs=[x, w, sc, gs],
        template=[("K", k), ("N", n), ("M", m), ("L", lanes)],
        grid=(n * lanes, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[x.shape[:-1] + (n,)],
        output_dtypes=[mx.bfloat16],
    )[0]


# 8 token matrix tiles. Each lane holds two adjacent values of an 8x8 fragment.
MMA = r"""
const uint lane=thread_index_in_simdgroup;
const uint part=simdgroup_index_in_threadgroup;
const uint a=((lane>>2)&4) | ((lane>>1)&3);
const uint b=((lane>>1)&4) | ((lane&1)<<1);
const uint row=threadgroup_position_in_grid.x*(8*Tiles)+a;
simdgroup_float8x8 accum[Tiles];
#pragma unroll
for(int t=0;t<Tiles;t++) accum[t]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
for(uint base=part*128;base<K;base+=P*128){
    const device bfloat* xp=x+b*K+base+16*a;
    uint4 packed[Tiles];
    float2 scale[Tiles];
    #pragma unroll
    for(int t=0;t<Tiles;t++){
        uint idx=(row+8*t)*(K/16)+base/16+b;
        packed[t]=*((const device uint4*)(w+idx*2));
        scale[t]=float2(nvscale(sc[idx]),nvscale(sc[idx+1]));
    }
    #pragma unroll
    for(uint j=0;j<16;j++){
        simdgroup_float8x8 X;
        X.thread_elements()[0]=float(xp[j]);
        X.thread_elements()[1]=float(xp[K+j]);
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint2 z=uint2(packed[t][j/8],packed[t][j/8+2])>>((j%8)*4);
            ushort2 fields=ushort2(((z&7u)<<9)|((z&8u)<<12));
            float2 values=float2(as_type<half2>(fields))*16384.0f*scale[t];
            simdgroup_float8x8 W;
            W.thread_elements()[0]=values.x;
            W.thread_elements()[1]=values.y;
            simdgroup_multiply_accumulate(accum[t],W,X,accum[t]);
        }
    }
}
threadgroup float2 exchange[P*Tiles*32];
#pragma unroll
for(uint t=0;t<Tiles;t++){
    exchange[(part*Tiles+t)*32+lane]=float2(accum[t].thread_elements()[0],accum[t].thread_elements()[1]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(part==0){
    #pragma unroll
    for(uint t=0;t<Tiles;t++){
        float2 result=exchange[t*32+lane];
        #pragma unroll
        for(uint p=1;p<P;p++) result+=exchange[(p*Tiles+t)*32+lane];
        result*=gs/2688.0f;
        y[b*N+row+8*t]=bfloat(result.x);
        y[(b+1)*N+row+8*t]=bfloat(result.y);
    }
}
"""


def mma(x, w, sc, gs, parts=8, tiles=4, fast=False, source=MMA):
    k = x.shape[-1]
    n = w.shape[0]
    assert x.size == 8 * k and k % 128 == 0 and n % (8 * tiles) == 0
    return build(source, fast)(
        inputs=[x, w, sc, gs],
        template=[("K", k), ("N", n), ("P", parts), ("Tiles", tiles)],
        grid=(n // (8 * tiles) * 32 * parts, 1, 1),
        threadgroup=(32 * parts, 1, 1),
        output_shapes=[x.shape[:-1] + (n,)],
        output_dtypes=[mx.bfloat16],
    )[0]
