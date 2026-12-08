-- Overview --
vector_add
PASS: all 1000000 additions verified
GPU: Apple M3 Max
Library: "/Users/luke/Library/Developer/Xcode/DerivedData/GPU_Tests-hafxpqmymdhaxygrcwidfafdciqt/Build/Products/Debug/gpu_tests.metallib"
-- Stats --
Logical threads launched: 1000000
Threads per full threadgroup: 256
Threadgroups: 3907
SIMD execution width: 32
-- Timing --
GPU command-buffer time: 0.0717917ms
Submit-and-wait time: 3.61525ms
-- Overview --
matmul_tiled
PASS: 64 * 64 identity-matrix multiplication verified
GPU: Apple M3 Max
Library: "/Users/luke/Library/Developer/Xcode/DerivedData/GPU_Tests-hafxpqmymdhaxygrcwidfafdciqt/Build/Products/Debug/gpu_tests.metallib"
-- Stats --
Logical threads launched: 4096
Threads per full threadgroup: 256
Threadgroups: 16
SIMD execution width: 32
-- Timing --
GPU command-buffer time: 0.020625ms
Submit-and-wait time: 0.337ms
-- Overview --
parallel_reduction
PASS: sum of 16000000 ones = 1.6e+07
GPU: Apple M3 Max
Library: "/Users/luke/Library/Developer/Xcode/DerivedData/GPU_Tests-hafxpqmymdhaxygrcwidfafdciqt/Build/Products/Debug/gpu_tests.metallib"
-- Stats --
Logical threads launched: 16000000
Threads per full threadgroup: 256
Threadgroups: 62500
SIMD execution width: 32
-- Timing --
GPU command-buffer time: 0.568708ms
Submit-and-wait time: 2.12446ms
-- Overview --
adjust_brightness
PASS: 3072000000 pixels verified, including alpha
GPU: Apple M3 Max
Library: "/Users/luke/Library/Developer/Xcode/DerivedData/GPU_Tests-hafxpqmymdhaxygrcwidfafdciqt/Build/Products/Debug/gpu_tests.metallib"
-- Stats --
Logical threads launched: 3072000000
Threads per full threadgroup: 64
Threadgroups: 48000000
SIMD execution width: 32
-- Timing --
GPU command-buffer time: 151.268ms
Submit-and-wait time: 2961.56ms
