// ============================================================================
// common_leaf.cu — Shared Leaf Evaluator & RLE Emitter for Table 3(a)
//
// All four interval tests in Table 3(a) (`Box`, `4-cand.`, `2-cand.`, `Endpt`)
// store (stream, threshold, lo, hi) in the first four int32 fields of each
// unresolved leaf node (differing only in node pitch) and invoke these common
// sequential binary64 FMA leaf and RLE emission kernels.
// ============================================================================

#include "common.cuh"
extern "C" __global__ void common_leaf(
    const double* x, int T, const double* gains, const double* thresholds,
    const int* nodes, int pitch, int n, int width, int* frames) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * width) return;
    const int* row = nodes + (i / width) * pitch;
    const int g = row[2] + i % width;
    if (g < row[3])
        frames[i] = ewma_first_passage_seq_fma64(x + (long long)row[0] * T,
                                                  T, gains[g], thresholds[4 * row[0] + row[1]]);
}

extern "C" __global__ void common_emit(
    const int* nodes, int pitch, int n, int width, const int* frames,
    RleSegment* segments, int* count, int cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int* row = nodes + i * pitch;
    const int lo = row[2], hi = row[3], group = 4 * row[0] + row[1];
    if (hi <= lo) return;
    int start = lo, value = frames[i * width];
    for (int j = 1; j < hi - lo; ++j) {
        const int x = frames[i * width + j];
        if (x != value) {
            emit_rle_segment(group, start, lo + j, value, segments, count, cap);
            start = lo + j;
            value = x;
        }
    }
    emit_rle_segment(group, start, hi, value, segments, count, cap);
}
