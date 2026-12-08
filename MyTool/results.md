# Results
## Single Tests

### Parallel Reduction
INPUT: 16'777'216
##### Overview
parallel_reduction
PASS: sum of 16777216 ones = 1.67772e+07
GPU: Apple M3 Max
Library: "/Users/luke/Library/Developer/Xcode/DerivedData/GPU_Tests-hafxpqmymdhaxygrcwidfafdciqt/Build/Products/Debug/gpu_tests.metallib"
##### Stats
Logical threads launched: 16777216
Threads per full threadgroup: 256
Threadgroups: 65536
SIMD execution width: 32
##### Timing
GPU command-buffer time: 0.282125ms
Submit-and-wait time: 5.42175ms
(Throughput) Elements per second: 5.94673e+10


### Adjust Brightness
INPUT: 32768 x 32768 image

##### Overview
adjust_brightness
PASS: 1073741824 pixels verified, including alpha
GPU: Apple M3 Max
Library: "/Users/luke/Library/Developer/Xcode/DerivedData/GPU_Tests-hafxpqmymdhaxygrcwidfafdciqt/Build/Products/Debug/gpu_tests.metallib"
##### Stats
Logical threads launched: 1073741824
Threads per full threadgroup: 64
Threadgroups: 16777216
SIMD execution width: 32
##### Timing
GPU command-buffer time: 53.6298ms
Submit-and-wait time: 704.166ms
(Throughput) Pixels per second: 2.00214e+10

## Multiple Iterations
### Parallel Reduction
##### Overview
parallel_reduction
PASS: sum of 16777216 ones = 1.67772e+07
Measured runs: 100
Median GPU time: 0.589917 ms
Fastest GPU time: 0.277625 ms
Slowest GPU time: 1.3945 ms
Median throughput: 2.844e+10 elements/second


### Adjust Brightness
##### Overview
adjust_brightness
PASS: 1073741824 pixels verified, including alpha
Measured runs: 100
Median GPU time: 45.425 ms
Fastest GPU time: 45.167 ms
Slowest GPU time: 48.0243 ms
Median throughput: 2.36377e+10 pixels/second
