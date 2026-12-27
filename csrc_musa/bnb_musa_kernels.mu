// bnb_musa native MUSA kernels (v0.3.0)
// Compiled with:  /usr/local/musa/bin/mcc -shared -fPIC -O3 -o libbitsandbytes_musa.so bnb_musa_kernels.mu
//
// Implements the hot quantization kernels of bnb_musa on the Moore Threads MUSA GPU:
//   * quantize_4bit / dequantize_4bit   (NF4 / FP4 blockwise, block size 32..4096)
//   * fused GEMM  C[M,N] = A[M,K] @ dequant_4bit(B[N,K])^T   (never materialises the weight)
//   * dequantize_3bit (symmetric blockwise 3-bit, 3 bytes / 8 codes, center=3.5)
//   * fused GEMM  x[M,K] @ dequant_3bit(W[N,K])^T
//   * fused transposed GEMM  dy[M,N] @ dequant_3bit(W[N,K])
//
// All entry points are plain C ABI functions taking raw device pointers + a musaStream_t
// (0 = default stream; Python passes torch.musa.current_stream().musa_stream).
// DTYPE ids: 0 = float32, 1 = bfloat16 (__mt_bfloat16), 2 = float16 (__half).

#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>

// ---------------------------------------------------------------------------
// 4-bit code tables (must match bitsandbytes.backends.utils / default ops)
// ---------------------------------------------------------------------------
__constant__ float kNF4_CODE[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};

__constant__ float kFP4_CODE[16] = {
    0.0f, 0.0052083334885537624f, 0.6666666865348816f, 1.0f, 0.3333333432674408f, 0.5f, 0.1666666716337204f, 0.25f,
    -0.0f, -0.0052083334885537624f, -0.6666666865348816f, -1.0f, -0.3333333432674408f, -0.5f, -0.1666666716337204f, -0.25f};

// midpoints of the *sorted* code values (torch.bucketize bounds, right=False)
__constant__ float kNF4_MID[15] = {
    -0.8480963706970215f, -0.6106328964233398f, -0.4599952697753906f, -0.33967941999435425f,
    -0.23460739850997925f, -0.13791173696517944f, -0.045525018125772476f, 0.03979014977812767f,
    0.120255246758461f, 0.2035212516784668f, 0.2920137643814087f, 0.3893125355243683f,
    0.5016634464263916f, 0.6427869200706482f, 0.8614784479141235f};

__constant__ float kFP4_MID[15] = {
    -0.8333333730697632f, -0.5833333730697632f, -0.4166666865348816f, -0.2916666865348816f,
    -0.2083333432674408f, -0.0859375f, -0.0026041667442768812f, 0.0f,
    0.0026041667442768812f, 0.0859375f, 0.2083333432674408f, 0.2916666865348816f,
    0.4166666865348816f, 0.5833333730697632f, 0.8333333730697632f};

// sorted bucket -> original code index (torch.argsort(FP4 table))
__constant__ int kFP4_ORDER[16] = {11, 10, 13, 12, 15, 14, 9, 0, 8, 1, 6, 7, 4, 5, 2, 3};

// ---------------------------------------------------------------------------
// dtype helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float to_float(float x) { return x; }
__device__ __forceinline__ float to_float(__mt_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_float(__half x) { return __half2float(x); }

template <typename T>
__device__ __forceinline__ void store_float(float v, T* p);

template <>
__device__ __forceinline__ void store_float<float>(float v, float* p) { *p = v; }
template <>
__device__ __forceinline__ void store_float<__mt_bfloat16>(float v, __mt_bfloat16* p) { *p = __float2bfloat16(v); }
template <>
__device__ __forceinline__ void store_float<__half>(float v, __half* p) { *p = __float2half(v); }

// Looks the midpoint / order tables up from shared memory (constant-memory gathers with
// divergent indices are serialized per warp; shared-memory lookups are much cheaper).
__device__ __forceinline__ int quantize_code_4bit(float x, int quant_type, const float* s_mid, const int* s_ord) {
    int k = 0;
#pragma unroll
    for (int i = 0; i < 15; ++i) k += (x > s_mid[i]) ? 1 : 0;
    return (quant_type == 0) ? k : s_ord[k];
}

// ---------------------------------------------------------------------------
// 4-bit quantize: one thread block per quantization block
//   packed layout: byte i = (q[2i] << 4) | q[2i+1];  absmax: one fp32 per block
// ---------------------------------------------------------------------------
template <typename T>
__global__ void quantize_4bit_kernel(const T* __restrict__ A, long long n, int blocksize,
                                     int quant_type, unsigned char* __restrict__ out,
                                     float* __restrict__ absmax_out) {
    __shared__ float smem[256];
    __shared__ float s_mid[16];
    __shared__ int s_ord[16];
    int tid = threadIdx.x;
    if (tid < 15) s_mid[tid] = (quant_type == 0) ? kNF4_MID[tid] : kFP4_MID[tid];
    if (tid < 16) s_ord[tid] = kFP4_ORDER[tid];
    __syncthreads();
    long long b = blockIdx.x;
    long long start = b * (long long)blocksize;
    int len = (int)((n - start < (long long)blocksize) ? (n - start) : (long long)blocksize);
    float mx = 0.0f;
    for (int i = tid; i < len; i += blockDim.x) {
        float v = fabsf(to_float(A[start + i]));
        mx = fmaxf(mx, v);
    }
    smem[tid] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    float raw = smem[0];
    float denom = fmaxf(raw, 1e-38f);
    if (tid == 0) {
        // full blocks store the raw max; a partial remainder block stores the clamped value
        // (matches bitsandbytes default quantize_4bit exactly)
        absmax_out[b] = (len == blocksize) ? raw : denom;
    }
    float inv = 1.0f / denom;
    int npairs = (len + 1) / 2;
    for (int j = tid; j < npairs; j += blockDim.x) {
        int i0 = 2 * j;
        int i1 = i0 + 1;
        float s0 = to_float(A[start + i0]) * inv;
        s0 = fminf(fmaxf(s0, -1.0f), 1.0f);
        float s1 = (i1 < len) ? to_float(A[start + i1]) * inv : 0.0f;
        s1 = fminf(fmaxf(s1, -1.0f), 1.0f);
        int q0 = quantize_code_4bit(s0, quant_type, s_mid, s_ord);
        int q1 = quantize_code_4bit(s1, quant_type, s_mid, s_ord);
        out[(start >> 1) + j] = (unsigned char)((q0 << 4) | q1);
    }
}

// ---------------------------------------------------------------------------
// 4-bit dequantize: out[e] = code[q] * absmax[e / blocksize]
// ---------------------------------------------------------------------------
template <typename OT>
__global__ void dequantize_4bit_kernel(const unsigned char* __restrict__ packed,
                                       const float* __restrict__ absmax, long long n, int shift,
                                       int quant_type, OT* __restrict__ out) {
    __shared__ float s_code[16];
    if (threadIdx.x < 16) s_code[threadIdx.x] = (quant_type == 0) ? kNF4_CODE[threadIdx.x] : kFP4_CODE[threadIdx.x];
    __syncthreads();
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; e < n; e += stride) {
        unsigned char byte = packed[e >> 1];
        int q = (e & 1) ? (int)(byte & 0x0F) : (int)(byte >> 4);
        float val = s_code[q] * absmax[e >> shift];
        store_float<OT>(val, &out[e]);
    }
}

// ---------------------------------------------------------------------------
// fused 4-bit GEMM: C[M,N] = A[M,K] @ dequant_4bit(B[N,K])^T
//   tiling: BM=32 (M), BN=32 (N), BK=16 (K); 256 threads; each thread computes
//   2x2 outputs in scalar registers.  Small tiles keep 56 SMs busy even for small M.
//   NB: shift instead of division — 64-bit integer division inside the K loop is
//   ~10x slower on MUSA (measured).
// ---------------------------------------------------------------------------
#define GBM 32
#define GBN 32
#define GBK 16

template <typename AT, typename CT>
__global__ void gemm_4bit_kernel(const AT* __restrict__ A, const unsigned char* __restrict__ B,
                                 const float* __restrict__ absmax, int M, int N, int K,
                                 int shift, int quant_type, CT* __restrict__ C) {
    __shared__ float As[GBM][GBK + 1];
    __shared__ float Bs[GBN][GBK + 1];
    __shared__ float s_code[16];
    int tid = threadIdx.x;
    if (tid < 16) s_code[tid] = (quant_type == 0) ? kNF4_CODE[tid] : kFP4_CODE[tid];
    __syncthreads();
    int ty = tid >> 4;   // 0..15 -> rows ty*2, ty*2+1
    int tx = tid & 15;   // 0..15 -> cols tx*2, tx*2+1
    int m0 = blockIdx.y * GBM;
    int n0 = blockIdx.x * GBN;
    int r0 = m0 + ty * 2;
    int r1 = r0 + 1;
    int c0 = tx * 2;
    float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
    for (int k0 = 0; k0 < K; k0 += GBK) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int t = tid + it * 256;
            int r = t >> 4;
            int c = t & 15;
            int gm = m0 + r;
            int gk = k0 + c;
            As[r][c] = (gm < M && gk < K) ? to_float(A[(long long)gm * K + gk]) : 0.0f;
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int t = tid + it * 256;
            int r = t >> 4;
            int c = t & 15;
            int gn = n0 + r;
            int gk = k0 + c;
            float v = 0.0f;
            if (gn < N && gk < K) {
                long long e = (long long)gn * K + gk;
                unsigned char byte = B[e >> 1];
                int q = (e & 1) ? (int)(byte & 0x0F) : (int)(byte >> 4);
                v = s_code[q] * absmax[e >> shift];
            }
            Bs[r][c] = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GBK; ++kk) {
            float x0 = As[ty * 2][kk];
            float x1 = As[ty * 2 + 1][kk];
            float y0 = Bs[c0 + 0][kk];
            float y1 = Bs[c0 + 1][kk];
            a00 = fmaf(x0, y0, a00); a01 = fmaf(x0, y1, a01);
            a10 = fmaf(x1, y0, a10); a11 = fmaf(x1, y1, a11);
        }
        __syncthreads();
    }
    if (r0 < M) {
        long long base = (long long)r0 * N + n0 + c0;
        if (n0 + c0 + 0 < N) store_float<CT>(a00, &C[base + 0]);
        if (n0 + c0 + 1 < N) store_float<CT>(a01, &C[base + 1]);
    }
    if (r1 < M) {
        long long base = (long long)r1 * N + n0 + c0;
        if (n0 + c0 + 0 < N) store_float<CT>(a10, &C[base + 0]);
        if (n0 + c0 + 1 < N) store_float<CT>(a11, &C[base + 1]);
    }
}

// ---------------------------------------------------------------------------
// 3-bit dequantize: symmetric blockwise, value = code*absmax/3.5 - absmax
//   layout: per block of `block` elements (block % 8 == 0), 3 bytes per 8 codes,
//   code j of a group = (v >> 3j) & 7 with v = b0 | b1<<8 | b2<<16.
//   One thread handles one group of 8 codes.
// ---------------------------------------------------------------------------
template <typename OT>
__global__ void dequantize_3bit_kernel(const unsigned char* __restrict__ packed,
                                       const float* __restrict__ absmax, long long n, int shift,
                                       OT* __restrict__ out) {
    long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ngroups = (n + 7) / 8;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; g < ngroups; g += stride) {
        int bpb = ((1 << shift) >> 3) * 3;
        long long blk = (g * 8) >> shift;
        long long grp_in_blk = g & ((long long)((1 << shift) >> 3) - 1);
        const unsigned char* p = packed + blk * bpb + grp_in_blk * 3;
        int v = (int)p[0] | ((int)p[1] << 8) | ((int)p[2] << 16);
        float am = absmax[blk];
        float scale = am / 3.5f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            long long e = g * 8 + j;
            if (e < n) store_float<OT>((float)((v >> (3 * j)) & 7) * scale - am, &out[e]);
        }
    }
}

// decode one 3-bit weight element e (row-major N x K packed blocks)
__device__ __forceinline__ float decode_3bit_elem(const unsigned char* __restrict__ packed,
                                                  const float* __restrict__ absmax, long long e,
                                                  int block_shift, int bpb) {
    long long blk = e >> block_shift;
    int within = (int)(e & ((1LL << block_shift) - 1));
    const unsigned char* p = packed + blk * bpb + (within >> 3) * 3;
    int v = (int)p[0] | ((int)p[1] << 8) | ((int)p[2] << 16);
    int code = (v >> (3 * (within & 7))) & 7;
    float am = absmax[blk];
    return (float)code * (am / 3.5f) - am;
}

// fused 3-bit GEMM: out[M,N] = x[M,K] @ dequant_3bit(W[N,K])^T, out is float32
//   tiling: BM=32, BN=32, BK=16; 256 threads; 2x2 scalar accumulators.
template <typename AT>
__global__ void gemm_3bit_kernel(const AT* __restrict__ A, const unsigned char* __restrict__ B,
                                 const float* __restrict__ absmax, int M, int N, int K, int block_shift,
                                 float* __restrict__ C) {
    __shared__ float As[GBM][GBK + 1];
    __shared__ float Bs[GBN][GBK + 1];
    int tid = threadIdx.x;
    int ty = tid >> 4;
    int tx = tid & 15;
    int m0 = blockIdx.y * GBM;
    int n0 = blockIdx.x * GBN;
    int r0 = m0 + ty * 2;
    int r1 = r0 + 1;
    int c0 = tx * 2;
    int bpb = ((1 << block_shift) >> 3) * 3;
    float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
    for (int k0 = 0; k0 < K; k0 += GBK) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int t = tid + it * 256;
            int r = t >> 4;
            int c = t & 15;
            int gm = m0 + r;
            int gk = k0 + c;
            As[r][c] = (gm < M && gk < K) ? to_float(A[(long long)gm * K + gk]) : 0.0f;
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int t = tid + it * 256;
            int r = t >> 4;
            int c = t & 15;
            int gn = n0 + r;
            int gk = k0 + c;
            float v = 0.0f;
            if (gn < N && gk < K) v = decode_3bit_elem(B, absmax, (long long)gn * K + gk, block_shift, bpb);
            Bs[r][c] = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GBK; ++kk) {
            float x0 = As[ty * 2][kk];
            float x1 = As[ty * 2 + 1][kk];
            float y0 = Bs[c0 + 0][kk];
            float y1 = Bs[c0 + 1][kk];
            a00 = fmaf(x0, y0, a00); a01 = fmaf(x0, y1, a01);
            a10 = fmaf(x1, y0, a10); a11 = fmaf(x1, y1, a11);
        }
        __syncthreads();
    }
    if (r0 < M) {
        long long base = (long long)r0 * N + n0 + c0;
        if (n0 + c0 + 0 < N) C[base + 0] = a00;
        if (n0 + c0 + 1 < N) C[base + 1] = a01;
    }
    if (r1 < M) {
        long long base = (long long)r1 * N + n0 + c0;
        if (n0 + c0 + 0 < N) C[base + 0] = a10;
        if (n0 + c0 + 1 < N) C[base + 1] = a11;
    }
}

// fused transposed 3-bit GEMM: out[M,K] = dy[M,N] @ dequant_3bit(W[N,K])
template <typename AT>
__global__ void gemm_3bit_t_kernel(const AT* __restrict__ A, const unsigned char* __restrict__ W,
                                   const float* __restrict__ absmax, int M, int N, int K, int block_shift,
                                   float* __restrict__ C) {
    __shared__ float As[GBM][GBK + 1];   // dy tile: 32 (m) x 16 (n)
    __shared__ float Bs[GBK][GBN + 1];   // W tile:  16 (n) x 32 (k)
    int tid = threadIdx.x;
    int ty = tid >> 4;
    int tx = tid & 15;
    int m0 = blockIdx.y * GBM;
    int k0 = blockIdx.x * GBN;
    int r0 = m0 + ty * 2;
    int r1 = r0 + 1;
    int c0 = tx * 2;
    int bpb = ((1 << block_shift) >> 3) * 3;
    float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
    for (int n0 = 0; n0 < N; n0 += GBK) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int t = tid + it * 256;
            int r = t >> 4;
            int c = t & 15;
            int gm = m0 + r;
            int gn = n0 + c;
            As[r][c] = (gm < M && gn < N) ? to_float(A[(long long)gm * N + gn]) : 0.0f;
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int t = tid + it * 256;
            int kk = t >> 5;    // 0..15 -> n offset
            int jj = t & 31;    // 0..31 -> k offset
            int gn = n0 + kk;
            int gk = k0 + jj;
            float v = 0.0f;
            if (gn < N && gk < K) v = decode_3bit_elem(W, absmax, (long long)gn * K + gk, block_shift, bpb);
            Bs[kk][jj] = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GBK; ++kk) {
            float x0 = As[ty * 2][kk];
            float x1 = As[ty * 2 + 1][kk];
            float y0 = Bs[kk][c0 + 0];
            float y1 = Bs[kk][c0 + 1];
            a00 = fmaf(x0, y0, a00); a01 = fmaf(x0, y1, a01);
            a10 = fmaf(x1, y0, a10); a11 = fmaf(x1, y1, a11);
        }
        __syncthreads();
    }
    if (r0 < M) {
        long long base = (long long)r0 * K + k0 + c0;
        if (k0 + c0 + 0 < K) C[base + 0] = a00;
        if (k0 + c0 + 1 < K) C[base + 1] = a01;
    }
    if (r1 < M) {
        long long base = (long long)r1 * K + k0 + c0;
        if (k0 + c0 + 0 < K) C[base + 0] = a10;
        if (k0 + c0 + 1 < K) C[base + 1] = a11;
    }
}

// ---------------------------------------------------------------------------
// 4-bit blockwise optimizer update (AdamW4bit / Lion4bit / SGD4bit / RMSprop4bit /
// Adagrad4bit / AdEMAMix4bit).  n must be a multiple of 256; one thread block of
// 256 threads handles one 256-element block.  State contract (same as the torch
// fallback in bnb_musa/optim4bit/*.py):
//   state : ceil(n/2) uint8 per state (high nibble = even index), absmax: blocks fp32
//   qmap  : first moment m / slow EMA s3 -> value(code) = code*2/15 - 1  (16 symmetric
//           levels, code 8 == 0)
//           second moment v >= 0 -> value(code) = code/15  (16 *unsigned* levels, code 0 == 0;
//           bnb-cpu dev17 semantics, v0.4.0)
//   AdEMAMix: state1 = [s1 half | s3 half], absmax1 = [am1 blocks | am3 blocks]
// ---------------------------------------------------------------------------
#define OPT_MUSA_BS 256
#define OPT_ADAM 0
#define OPT_MOMENTUM 1
#define OPT_LION 2
#define OPT_RMSPROP 3
#define OPT_ADAGRAD 4
#define OPT_ADEMAMIX 5

__device__ __forceinline__ float qmap4_val(int c) { return (float)c * (2.0f / 15.0f) - 1.0f; }

__device__ __forceinline__ float q4_deq_elem(const unsigned char* state, const float* absmax, int e, int b) {
    unsigned char byte = state[e >> 1];
    int q = (e & 1) ? (int)(byte & 0x0F) : (int)(byte >> 4);
    return qmap4_val(q) * absmax[b];
}

__device__ __forceinline__ unsigned char q4_requant_code(float v, float am) {
    if (!(am > 0.0f)) return (unsigned char)8;
    float x = (v / am + 1.0f) * 7.5f;
    int c = (int)rintf(x);
    c = (c < 0) ? 0 : ((c > 15) ? 15 : c);
    return (unsigned char)c;
}

// v >= 0: unsigned 16-level map (code c -> c/15), full resolution on [0, 1].
__device__ __forceinline__ float qmap4_u_val(int c) { return (float)c * (1.0f / 15.0f); }

__device__ __forceinline__ float q4_deq_v_elem(const unsigned char* state, const float* absmax, int e, int b) {
    unsigned char byte = state[e >> 1];
    int q = (e & 1) ? (int)(byte & 0x0F) : (int)(byte >> 4);
    return qmap4_u_val(q) * absmax[b];
}

__device__ __forceinline__ unsigned char q4_requant_code_u(float v, float am) {
    if (!(am > 0.0f)) return (unsigned char)0;   // zero block -> code 0 (value 0)
    float x = v / am * 15.0f;
    int c = (int)rintf(x);
    c = (c < 1) ? 1 : ((c > 15) ? 15 : c);      // non-zero blocks never store 0
    return (unsigned char)c;
}

__device__ __forceinline__ float block_absmax(float val, float* red, int tid) {
    __syncthreads();
    red[tid] = fabsf(val);
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
        __syncthreads();
    }
    return red[0];
}

__global__ void optimizer_update_4bit_blockwise_kernel(
    int opt_id, const float* __restrict__ g, float* __restrict__ p,
    unsigned char* __restrict__ state1, unsigned char* __restrict__ state2,
    float* __restrict__ absmax1, float* __restrict__ absmax2,
    int n, float b1, float b2, float b3, float alpha, float eps, int step, float lr, float wd) {
    __shared__ float red[256];
    __shared__ unsigned char sc1[256];
    __shared__ unsigned char sc2[256];
    __shared__ unsigned char sc3[256];
    int tid = threadIdx.x;
    int b = blockIdx.x;
    int e = (b << 8) + tid;
    int blocks = n >> 8;
    int half = n >> 1;
    float g0 = g[e];
    float pv = p[e];
    float pn = pv;

    if (opt_id == OPT_ADAM) {
        float m = q4_deq_elem(state1, absmax1, e, b);
        float v = q4_deq_v_elem(state2, absmax2, e, b);
        m = m * b1 + (1.0f - b1) * g0;
        v = v * b2 + (1.0f - b2) * g0 * g0;
        float c1 = 1.0f - powf(b1, (float)step);
        float c2 = sqrtf(1.0f - powf(b2, (float)step));
        float step_size = -lr * c2 / c1;
        pn = pv + step_size * m / (sqrtf(v) + c2 * eps);
        if (wd > 0.0f) pn = pn * (1.0f - lr * wd);
        p[e] = pn;
        float am1 = block_absmax(m, red, tid);
        sc1[tid] = q4_requant_code(m, am1);
        float am2 = block_absmax(v, red, tid);
        sc2[tid] = q4_requant_code_u(v, am2);
        __syncthreads();
        if (tid < 128) {
            state1[(b << 7) + tid] = (unsigned char)(((int)sc1[2 * tid] << 4) | (int)sc1[2 * tid + 1]);
            state2[(b << 7) + tid] = (unsigned char)(((int)sc2[2 * tid] << 4) | (int)sc2[2 * tid + 1]);
        }
        if (tid == 0) { absmax1[b] = am1; absmax2[b] = am2; }
        return;
    }

    if (opt_id == OPT_ADEMAMIX) {
        float m = q4_deq_elem(state1, absmax1, e, b);
        float s3 = q4_deq_elem(state1 + half, absmax1 + blocks, e, b);
        float v = q4_deq_v_elem(state2, absmax2, e, b);
        v = v * b2 + (1.0f - b2) * g0 * g0;
        m = m * b1 + (1.0f - b1) * g0;
        s3 = s3 * b3 + (1.0f - b3) * g0;
        float c1 = 1.0f - powf(b1, (float)step);
        float c2 = sqrtf(1.0f - powf(b2, (float)step));
        pn = pv - lr * ((m / c1 + alpha * s3) / (sqrtf(v) / c2 + eps));
        if (wd > 0.0f) pn = pn * (1.0f - lr * wd);
        p[e] = pn;
        float am1 = block_absmax(m, red, tid);
        sc1[tid] = q4_requant_code(m, am1);
        float am3 = block_absmax(s3, red, tid);
        sc3[tid] = q4_requant_code(s3, am3);
        float am2 = block_absmax(v, red, tid);
        sc2[tid] = q4_requant_code_u(v, am2);
        __syncthreads();
        if (tid < 128) {
            state1[(b << 7) + tid] = (unsigned char)(((int)sc1[2 * tid] << 4) | (int)sc1[2 * tid + 1]);
            state1[half + (b << 7) + tid] = (unsigned char)(((int)sc3[2 * tid] << 4) | (int)sc3[2 * tid + 1]);
            state2[(b << 7) + tid] = (unsigned char)(((int)sc2[2 * tid] << 4) | (int)sc2[2 * tid + 1]);
        }
        if (tid == 0) { absmax1[b] = am1; absmax1[blocks + b] = am3; absmax2[b] = am2; }
        return;
    }

    // one-state families (momentum / lion / rmsprop / adagrad)
    float m = q4_deq_elem(state1, absmax1, e, b);
    float gv = g0;
    if (wd > 0.0f && opt_id != OPT_LION) gv = g0 + pv * wd;
    if (opt_id == OPT_MOMENTUM) {
        m = (step == 1) ? gv : m * b1 + gv;
        pn = pv - lr * m;
    } else if (opt_id == OPT_LION) {
        float upd = m * b1 + (1.0f - b1) * gv;
        float base = (wd > 0.0f) ? pv * (1.0f - lr * wd) : pv;
        float sg = (upd > 0.0f) ? 1.0f : ((upd < 0.0f) ? -1.0f : 0.0f);
        pn = base - lr * sg;
        m = m * b2 + (1.0f - b2) * gv;
    } else if (opt_id == OPT_RMSPROP) {
        m = m * b1 + (1.0f - b1) * gv * gv;
        pn = pv - lr * g0 / (sqrtf(m) + eps);
    } else if (opt_id == OPT_ADAGRAD) {
        m = m + gv * gv;
        pn = pv - lr * g0 / (sqrtf(m) + eps);
    }
    p[e] = pn;
    float am1 = block_absmax(m, red, tid);
    sc1[tid] = q4_requant_code(m, am1);
    __syncthreads();
    if (tid < 128) state1[(b << 7) + tid] = (unsigned char)(((int)sc1[2 * tid] << 4) | (int)sc1[2 * tid + 1]);
    if (tid == 0) absmax1[b] = am1;
}

// ---------------------------------------------------------------------------
// C ABI launchers
// ---------------------------------------------------------------------------
#define DT_F32 0
#define DT_BF16 1
#define DT_F16 2

template <typename T>
static int launch_quantize_4bit(const void* A, long long n, int blocksize, int quant_type,
                                unsigned char* out, float* absmax, musaStream_t stream) {
    long long nb = (n + blocksize - 1) / blocksize;
    quantize_4bit_kernel<T><<<(unsigned int)nb, 256, 0, stream>>>((const T*)A, n, blocksize, quant_type, out, absmax);
    return (int)musaGetLastError();
}

static int pow2_shift(int v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int s = 0;
    while ((1 << s) < v) ++s;
    return s;
}

template <typename OT>
static int launch_dequantize_4bit(const unsigned char* packed, const float* absmax, long long n,
                                  int shift, int quant_type, void* out, musaStream_t stream) {
    int threads = 256;
    long long blocks = (n + threads - 1) / threads;
    if (blocks > 65535L) blocks = 65535L;
    dequantize_4bit_kernel<OT><<<(unsigned int)blocks, threads, 0, stream>>>(packed, absmax, n, shift, quant_type, (OT*)out);
    return (int)musaGetLastError();
}

template <typename AT, typename CT>
static int launch_gemm_4bit(const void* A, const unsigned char* B, const float* absmax, int M, int N, int K,
                            int shift, int quant_type, void* C, musaStream_t stream) {
    dim3 grid((N + GBN - 1) / GBN, (M + GBM - 1) / GBM, 1);
    gemm_4bit_kernel<AT, CT><<<grid, 256, 0, stream>>>((const AT*)A, B, absmax, M, N, K, shift, quant_type, (CT*)C);
    return (int)musaGetLastError();
}

template <typename OT>
static int launch_dequantize_3bit(const unsigned char* packed, const float* absmax, long long n, int shift,
                                  void* out, musaStream_t stream) {
    long long ngroups = (n + 7) / 8;
    int threads = 256;
    long long blocks = (ngroups + threads - 1) / threads;
    if (blocks > 65535L) blocks = 65535L;
    dequantize_3bit_kernel<OT><<<(unsigned int)blocks, threads, 0, stream>>>(packed, absmax, n, shift, (OT*)out);
    return (int)musaGetLastError();
}

template <typename AT>
static int launch_gemm_3bit(const void* A, const unsigned char* B, const float* absmax, int M, int N, int K,
                            int block_shift, float* C, musaStream_t stream) {
    dim3 grid((N + GBN - 1) / GBN, (M + GBM - 1) / GBM, 1);
    gemm_3bit_kernel<AT><<<grid, 256, 0, stream>>>((const AT*)A, B, absmax, M, N, K, block_shift, C);
    return (int)musaGetLastError();
}

template <typename AT>
static int launch_gemm_3bit_t(const void* A, const unsigned char* W, const float* absmax, int M, int N, int K,
                              int block_shift, float* C, musaStream_t stream) {
    dim3 grid((K + GBN - 1) / GBN, (M + GBM - 1) / GBM, 1);
    gemm_3bit_t_kernel<AT><<<grid, 256, 0, stream>>>((const AT*)A, W, absmax, M, N, K, block_shift, C);
    return (int)musaGetLastError();
}

extern "C" {

const char* bnb_musa_abi_version(void) { return "bnb_musa-native-0.4.0"; }

int bnb_musa_quantize_4bit(const void* A, long long n, int blocksize, int quant_type, int in_dtype,
                           void* out_packed, float* out_absmax, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    if (in_dtype == DT_F32) return launch_quantize_4bit<float>(A, n, blocksize, quant_type, (unsigned char*)out_packed, out_absmax, st);
    if (in_dtype == DT_BF16) return launch_quantize_4bit<__mt_bfloat16>(A, n, blocksize, quant_type, (unsigned char*)out_packed, out_absmax, st);
    if (in_dtype == DT_F16) return launch_quantize_4bit<__half>(A, n, blocksize, quant_type, (unsigned char*)out_packed, out_absmax, st);
    return -2;
}

int bnb_musa_dequantize_4bit(const unsigned char* packed, const float* absmax, long long n, int blocksize,
                             int quant_type, int out_dtype, void* out, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    int shift = pow2_shift(blocksize);
    if (shift < 0) return -3;
    if (out_dtype == DT_F32) return launch_dequantize_4bit<float>(packed, absmax, n, shift, quant_type, out, st);
    if (out_dtype == DT_BF16) return launch_dequantize_4bit<__mt_bfloat16>(packed, absmax, n, shift, quant_type, out, st);
    if (out_dtype == DT_F16) return launch_dequantize_4bit<__half>(packed, absmax, n, shift, quant_type, out, st);
    return -2;
}

int bnb_musa_gemm_4bit(const void* A, int a_dtype, int M, int N, int K, const unsigned char* packed,
                       const float* absmax, int blocksize, int quant_type, void* C, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    int shift = pow2_shift(blocksize);
    if (shift < 0) return -3;
#define GEMM4(AT) launch_gemm_4bit<AT, AT>(A, packed, absmax, M, N, K, shift, quant_type, C, st)
    if (a_dtype == DT_F32) return GEMM4(float);
    if (a_dtype == DT_BF16) return GEMM4(__mt_bfloat16);
    if (a_dtype == DT_F16) return GEMM4(__half);
#undef GEMM4
    return -2;
}

int bnb_musa_dequantize_3bit(const unsigned char* packed, const float* absmax, long long n, int block,
                             int out_dtype, void* out, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    int shift = pow2_shift(block);
    if (shift < 3) return -3;   // 3-bit groups need block >= 8 and a power of two
    if (out_dtype == DT_F32) return launch_dequantize_3bit<float>(packed, absmax, n, shift, out, st);
    if (out_dtype == DT_BF16) return launch_dequantize_3bit<__mt_bfloat16>(packed, absmax, n, shift, out, st);
    if (out_dtype == DT_F16) return launch_dequantize_3bit<__half>(packed, absmax, n, shift, out, st);
    return -2;
}

int bnb_musa_gemm_3bit(const void* A, int a_dtype, int M, int N, int K, const unsigned char* packed,
                       const float* absmax, int block, float* C, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    int shift = pow2_shift(block);
    if (shift < 3) return -3;
    if (a_dtype == DT_F32) return launch_gemm_3bit<float>(A, packed, absmax, M, N, K, shift, C, st);
    if (a_dtype == DT_BF16) return launch_gemm_3bit<__mt_bfloat16>(A, packed, absmax, M, N, K, shift, C, st);
    if (a_dtype == DT_F16) return launch_gemm_3bit<__half>(A, packed, absmax, M, N, K, shift, C, st);
    return -2;
}

int bnb_musa_gemm_3bit_transposed(const void* A, int a_dtype, int M, int N, int K, const unsigned char* packed,
                                  const float* absmax, int block, float* C, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    int shift = pow2_shift(block);
    if (shift < 3) return -3;
    if (a_dtype == DT_F32) return launch_gemm_3bit_t<float>(A, packed, absmax, M, N, K, shift, C, st);
    if (a_dtype == DT_BF16) return launch_gemm_3bit_t<__mt_bfloat16>(A, packed, absmax, M, N, K, shift, C, st);
    if (a_dtype == DT_F16) return launch_gemm_3bit_t<__half>(A, packed, absmax, M, N, K, shift, C, st);
    return -2;
}


int bnb_musa_optimizer_update_4bit_blockwise(int opt_id, const float* g, float* p,
                                             unsigned char* state1, unsigned char* state2,
                                             float* absmax1, float* absmax2,
                                             int n, float b1, float b2, float b3, float alpha, float eps,
                                             int step, float lr, float wd, void* stream) {
    if (n <= 0 || (n & 255) != 0) return -4;
    int blocks = n >> 8;
    optimizer_update_4bit_blockwise_kernel<<<blocks, 256, 0, (musaStream_t)stream>>>(
        opt_id, g, p, state1, state2, absmax1, absmax2, n, b1, b2, b3, alpha, eps, step, lr, wd);
    return (int)musaGetLastError();
}

}  // extern "C"
