//
//  parallel_reduction.metal
//  MyTool
//
//  Created by Luke Tinnermeier on 12/3/26.
//

#include <metal_stdlib>

using namespace metal;

kernel void parallel_reduction(
                               device const float* input [[buffer(0)]],
                               device atomic_float* output [[buffer(1)]],
                               constant uint& count [[buffer(2)]],
                               threadgroup float* partials [[threadgroup(0)]],
                               uint gid [[thread_position_in_grid]],
                               uint lid [[thread_position_in_threadgroup]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_id [[simdgroup_index_in_threadgroup]],
                               uint simd_size [[threads_per_simdgroup]],
                               uint tg_size [[threads_per_threadgroup]]
                               ) {
    // 1. Each thread loads its element
    float val = (gid < count) ? input[gid] : 0.0f;
    
    // 2. Reduce within each SIMD-group using shuffles
    //      No shared memory needed; values pass directly between lanes
    for (uint offset = simd_size / 2; offset > 0; offset /= 2) val += simd_shuffle_down(val, offset);
    
    // 3. Lane 0 of each SIMD-group writes to the threadgroup memory
    uint num_simdgroups = (tg_size + simd_size - 1) / simd_size;
    if (simd_lane == 0) partials[simd_id] = val;
    
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // 4. First SIMD-group reduces the partial sums
    if (simd_id == 0) {
        val = (lid < num_simdgroups) ? partials[lid] : 0.0f;
        for (uint offset = simd_size / 2; offset > 0; offset /= 2) val += simd_shuffle_down(val, offset);
    }
    
    // 5. Thread 0 atomically adds this threadgroup's total
    if (lid == 0) atomic_fetch_add_explicit(output, val, memory_order_relaxed);
}
