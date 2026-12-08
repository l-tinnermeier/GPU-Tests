#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <chrono>
#include <vector>
#include <cstdint>
#include <cstdlib>

#include <simd/simd.h>

using namespace std;
using std::min;
using std::cout;
using std::cerr;
using std::size_t;
using std::string;
using std::to_string;
using std::exception;
using std::runtime_error;
using std::filesystem::path;

// Helper function that ensures a given object was instantiated correctly
static void require(const void* object, const string& message, NS::Error* error = nullptr) {
    if (!object) {
        string detail = error ? error->localizedDescription()->utf8String() : "";
        throw runtime_error(message + (detail.empty() ? "" : ": " + detail));
    }
}

void verifyResults(string functionName, size_t N, vector<NS::SharedPtr<MTL::Buffer>>& buffersRaw, uint32_t width, uint32_t height) {
    cout << "-- Overview --" << endl;
    cout << functionName << endl;
    
    
    if (functionName == "vector_add") {
        
        const auto* a = static_cast<float*>(buffersRaw.at(0)->contents());
        const auto* b = static_cast<float*>(buffersRaw.at(1)->contents());
        const auto* c = static_cast<float*>(buffersRaw.at(2)->contents());
        
        // Verifying results
        for (size_t i = 0; i < N; ++i) {
            if (c[i] != a[i] + b[i])
                throw runtime_error("vector_add: Incorrect result at index " + to_string(i));
        }
        
        cout << "PASS: all " << N << " additions verified" << endl;
        
        //cout << "C[0] = " << buffers[2][0] << ", C[N-1] = " << buffers[2][N-1] << endl;
    } else if (functionName == "matmul_tiled") {
        const auto* a = static_cast<float*>(buffersRaw.at(0)->contents());
        const auto* c = static_cast<float*>(buffersRaw.at(2)->contents());
        
        // A * B should equal A
        for (size_t i = 0; i < N * N; i++) {
            if (c[i] != a[i]) {
                throw runtime_error("matmul_tiled: Incorrect result at row " + to_string(i /N) + ", column" + to_string(i % N));
            }
        }
        
        cout << "PASS: " << N << " * " << N << " identity-matrix multiplication verified" << endl;
    } else if (functionName == "parallel_reduction") {
        const auto* output = static_cast<float*>(buffersRaw.at(1)->contents());
        
        // Exact-check for all-ones layout
        // Ints through 2^24 are representable as float
        if (N > ((size_t{1}) << 24)) { throw runtime_error("parallel_reduction: Reduction verification expects N <= 2^24"); }
        
        const float expected = static_cast<float>(N);
        
        if (output[0] != expected) {
            throw runtime_error("parallel_reduction: Expected " + to_string(expected) + ", recieved " + to_string(output[0]));
        }
        
        cout << "PASS: sum of " << N << " ones = " << output[0] << endl;
    } else if (functionName == "adjust_brightness") {
        const auto* output = static_cast<uint8_t*>(buffersRaw.at(1)->contents());
        const size_t pixelCount = size_t(width) * height;
        
        // Input is {128, 128, 128, 255} with a factor of 0.5
        for (size_t i = 0; i < pixelCount; i++) {
            for (size_t channel = 0; channel < 3; channel++) {
                // Allow for one byte of rounding variation
                const int value = output[4 * i + channel];
                if (abs(value - 64) > 1) { throw runtime_error("adjust_brightness: Incorrect RGB value at pixel " + to_string(i)); }
            }
            
            if (output[4 * i + 3] != 255) { throw runtime_error("adjust_brightness: Alpha changed at pixel " + to_string(i)); }
        }
        
        cout << "PASS: " << pixelCount << " pixels verified, including alpha" << endl;
    } else {
        throw runtime_error("No verifier for kernel :" + functionName);
    }
}

// no longer the worlds unsafest function
void displayResults(const NS::SharedPtr<MTL::Device>& device,
                    const filesystem::path& path,
                    size_t logicalThreads,
                    NS::UInteger threads,
                    size_t groupCount,
                    const NS::SharedPtr<MTL::ComputePipelineState>& pipeline,
                    double gpuSeconds,
                    chrono::steady_clock::time_point end,
                    chrono::steady_clock::time_point start,
                    size_t N,
                    int width,
                    int height,
                    string functionName) {
    
    double elementsPerSecond = double(N) / gpuSeconds;
    double pixelsPerSecond = (double(width) * height) / gpuSeconds;
    
    cout << "GPU: " << device->name()->utf8String() << endl;
    cout << "Library: " << path << endl;
    
    cout << "-- Stats --" << endl;
    cout << "Logical threads launched: " << logicalThreads << endl;
    cout << "Threads per full threadgroup: " << threads << endl;
    cout << "Threadgroups: " << groupCount << endl;
    cout << "SIMD execution width: " << pipeline->threadExecutionWidth() << endl;
    
    cout << "-- Timing --" << endl;
    cout << "GPU command-buffer time: " << gpuSeconds * 1000.0 << "ms" << endl;
    cout << "Submit-and-wait time: " << chrono::duration<double, milli>(end - start).count() << "ms" << endl;
    
    if (functionName == "parallel_reduction") {
        cout << "(Throughput) Elements per second: " << elementsPerSecond << endl;
    } else if (functionName == "adjust_brightness") {
        cout << "(Throughput) Pixels per second: " << pixelsPerSecond << endl;
    }
    
}

static void runGPUTest(string functionName, size_t N) {
    // -- Initialization -- //
    // Initalizing Metal device
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    require(device.get(), "Failed to create Metal Device");

    // Locating executable file
    auto executable = NS::Bundle::mainBundle()->executablePath();
    require(executable, "Could not locate executable");

    // Checking to see if the proper `.metallib` file compiled
    auto path = filesystem::path(executable->utf8String()).parent_path() / "gpu_tests.metallib";
    NS::Error* error = nullptr;
    auto library = NS::TransferPtr(device->newLibrary(NS::String::string(path.c_str(), NS::UTF8StringEncoding), &error));
    require(library.get(), "Failed to load" + path.string(), error);

    // Checking to see if the chosen file has the given function
    auto function = NS::TransferPtr(library->newFunction(NS::String::string(functionName.c_str(), NS::UTF8StringEncoding)));
    require(function.get(), "Library has no function called " + functionName);

    // Preparing Metal device for computations
    error = nullptr;
    auto pipeline = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
    require(pipeline.get(), "Failed to create Compute Pipeline", error);

    // -- Initializing Buffers -- //
    size_t bytes = N * sizeof(float);
    vector<size_t> bufferSizes;


    // N is not used here - instead a 4096 x 4096 mock image is used
    uint32_t width = 32768;
    uint32_t height = 32768;
    float factor = 0.5f;

    // Varying buffer sizes
    if (functionName == "vector_add") {
        bufferSizes = {bytes, bytes, bytes};
    } else if (functionName == "matmul_tiled") {
        size_t matrixBytes = N * N * sizeof(float);
        bufferSizes = {matrixBytes, matrixBytes, matrixBytes};
    } else if (functionName == "parallel_reduction") {
        bufferSizes = {N * sizeof(float), sizeof(float)};
    } else if (functionName == "adjust_brightness") {
        size_t pixelCount = size_t(width) * height;
        bufferSizes = {pixelCount * 4, pixelCount * 4};
    }



    // this cannot be safe
    vector<NS::SharedPtr<MTL::Buffer>> buffersRaw(bufferSizes.size());
    vector<float*> buffers;

    // (Common across all tests) Instantiating N buffers with given sizes
    for (size_t i = 0; i < bufferSizes.size(); i++) {
        buffersRaw[i] = NS::TransferPtr(device->newBuffer(bufferSizes[i], MTL::ResourceStorageModeShared));
        require(buffersRaw[i].get(), "Failed to initialize buffer #" + to_string(i));
    }

    // Filling the given buffers with specific information; varies depending on test
    if (functionName == "vector_add") {
        auto* a = static_cast<float*>(buffersRaw[0]->contents());
        auto* b = static_cast<float*>(buffersRaw[1]->contents());
        auto* c = static_cast<float*>(buffersRaw[2]->contents());
        
        buffers = {a, b, c};
        
        // random gobbdly gook
        for (size_t i = 0; i < N; ++i) {
            buffers[0][i] = static_cast<float>(i % 1024);
            buffers[1][i] = static_cast<float>(i % 257);
            buffers[2][i] = -1.0f;
        }
    } else if (functionName == "matmul_tiled") {
        auto* a = static_cast<float*>(buffersRaw[0]->contents());
        auto* b = static_cast<float*>(buffersRaw[1]->contents());
        auto* c = static_cast<float*>(buffersRaw[2]->contents());
        
        buffers = {a, b, c};
        
        // identity matrix
        for (size_t row = 0; row < N; row++) {
            for (size_t col = 0; col < N; col++) {
                const size_t i = row * N + col;
                buffers[0][i] = static_cast<float>(i % 17);
                buffers[1][i] = row == col ? 1.0f : 0.0f;
                buffers[2][i] = -1.0f;
            }
        }
    } else if (functionName == "parallel_reduction") {
        auto* input = static_cast<float*>(buffersRaw[0]->contents());
        auto* output = static_cast<float*>(buffersRaw[1]->contents());
        
        buffers = {input, output};
        
        fill_n(input, N, 1.0f);
        *output = 0.0f;
    } else if (functionName == "adjust_brightness") {
        auto* input = static_cast<uint8_t*>(buffersRaw[0]->contents());
        auto* output = static_cast<uint8_t*>(buffersRaw[1]->contents());
        
        size_t pixelCount = size_t(width) * height;
        bufferSizes = {pixelCount * 4, pixelCount * 4};
        
        for (size_t i = 0; i < pixelCount; i++) {
            input[4 * i + 0] = 128;
            input[4 * i + 1] = 128;
            input[4 * i + 2] = 128;
            input[4 * i + 3] = 255;
        }
        
        fill_n(output, pixelCount * 4, uint8_t{0});
    }

    // Making threads
    auto queue = NS::TransferPtr(device->newCommandQueue());
    require(queue.get(), "Failed to create command queue");

    constexpr size_t warmupRuns = 5;
    constexpr size_t measuredRuns = 10000;
    
    vector<double> gpuTimes;
    gpuTimes.reserve(measuredRuns);
    
    // Statistics
    NS::UInteger threads = 0;
    size_t groupCount = 0;
    size_t logicalThreads = 0;
    
    for (size_t iteration = 0; iteration < warmupRuns + measuredRuns; iteration++) {
        // removing iteration pool to test
        auto iterationPool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        
        // Each reduction must start with an empty accumulator; previous iteration has finished by this point
        if (functionName == "parallel_reduction") {
            auto* output = static_cast<float*>(buffersRaw[1]->contents());
            *output = 0.0f;
        }
        
        
        // MTL Capturing Stuff
        /*
         auto* capture = MTL::CaptureManager::sharedCaptureManager();
         
         auto descriptor = NS::TransferPtr(MTL::CaptureDescriptor::alloc()->init());
         
         descriptor->setCaptureObject(queue.get());
         descriptor->setDestination(MTL::CaptureDestinationDeveloperTools);
         
         NS::Error* captureError = nullptr;
         
         if (!capture->startCapture(descriptor.get(), &captureError)) { require(nullptr, "Failed to start Metal capture", captureError); }
         */
        
        // Making thread buffer
        auto* commands = queue->commandBuffer();
        require(commands, "Failed to create command buffer");
        
        // Making encoder
        auto* encoder = commands->computeCommandEncoder();
        require(encoder, "Failed to create compute encoder");
        encoder->setComputePipelineState(pipeline.get());
        
        // Preparing the raw buffers
        for (size_t i = 0; i < buffersRaw.size(); i++) {
            encoder->setBuffer(buffersRaw[i].get(), 0, i);
        }
        
        const auto start = chrono::steady_clock::now();
        
        // Dispatching threads
        if (functionName == "vector_add") {
            threads = static_cast<int>(min<NS::UInteger>(256, pipeline->maxTotalThreadsPerThreadgroup()));
            groupCount = static_cast<int>((N + threads - 1) / threads);
            logicalThreads = static_cast<int>(N);
            
            encoder->dispatchThreads(MTL::Size(N, 1, 1), MTL::Size(threads, 1, 1));
        } else if (functionName == "matmul_tiled") {
            uint32_t dimension = static_cast<uint32_t>(N);
            encoder->setBytes(&dimension, sizeof(dimension), 3);
            
            encoder->setThreadgroupMemoryLength(16 * 16 * sizeof(float), 0);
            encoder->setThreadgroupMemoryLength(16 * 16 * sizeof(float), 1);
            
            size_t groupsPerAxis = (N + 15) / 16;
            
            threads = 256;
            groupCount = groupsPerAxis * groupsPerAxis;
            logicalThreads = groupCount * 256; // Includes padded edge threads.
            
            encoder->dispatchThreadgroups(MTL::Size(groupsPerAxis, groupsPerAxis, 1), MTL::Size(16, 16, 1));
        } else if (functionName == "parallel_reduction") {
            uint32_t count = static_cast<uint32_t>(N);
            encoder->setBytes(&count, sizeof(count), 2);
            
            const NS::UInteger simdWidth = pipeline->threadExecutionWidth();
            threads = 256;
            
            // Requires extra validation
            if (threads > pipeline->maxTotalThreadsPerThreadgroup() || threads % simdWidth != 0 || threads / simdWidth > simdWidth) {
                throw runtime_error("Unsupported reduction threadgroup size");
            }
            
            size_t partialCount = threads / simdWidth;
            size_t partialBytes = partialCount * sizeof(float);
            size_t alignedBytes = (partialBytes + 15) &~size_t(15);
            
            encoder->setThreadgroupMemoryLength(alignedBytes, 0);
            
            groupCount = (N + threads  - 1) / threads;
            logicalThreads = groupCount * threads;
            
            encoder->dispatchThreadgroups(MTL::Size(groupCount, 1, 1), MTL::Size(threads, 1, 1));
        } else if (functionName == "adjust_brightness") {
            simd_uint2 dims = {width, height};
            
            encoder->setBytes(&factor, sizeof(factor), 2);
            encoder->setBytes(&dims, sizeof(dims), 3);
            
            encoder->dispatchThreads(MTL::Size(width, height, 1), MTL::Size(8, 8, 1));
            
            threads = 64;
            groupCount = ((size_t(width) + 7) / 8) * ((size_t(height) + 7) / 8);
            logicalThreads = width * height;
        }
        
        encoder->endEncoding();
        commands->commit();
        commands->waitUntilCompleted();
        const auto end = chrono::steady_clock::now();
        
        //capture->stopCapture();
        
        
        
        const double gpuSeconds = commands->GPUEndTime() - commands->GPUStartTime();
        
        // Making sure the experiment didn't fail
        if (commands->status() != MTL::CommandBufferStatusCompleted) require(nullptr, "GPU execution failed", commands->error());
        
        if (gpuSeconds <= 0.0) { throw runtime_error("GPU timing was unavailable"); }

        // Execute warm-ups, but exclude them from the measurements.
        if (iteration >= warmupRuns) { gpuTimes.push_back(gpuSeconds); }
    }
    
    // Displaying results
    verifyResults(functionName, N, buffersRaw, width, height);
    //displayResults(device, path, logicalThreads, threads, groupCount, pipeline, gpuSeconds, end, start, N, width, height, functionName);
    
    sort(gpuTimes.begin(), gpuTimes.end());
    
    const size_t middle = gpuTimes.size() / 2;
    const double medianSeconds = gpuTimes.size() % 2 != 0 ? gpuTimes[middle] : (gpuTimes[middle - 1] + gpuTimes[middle]) / 2.0;

    cout << "Measured runs: " << gpuTimes.size() << endl;
    cout << "Median GPU time: " << medianSeconds * 1000.0 << " ms" << endl;
    cout << "Fastest GPU time: " << gpuTimes.front() * 1000.0 << " ms" << endl;
    cout << "Slowest GPU time: " << gpuTimes.back() * 1000.0 << " ms" << endl;

    if (functionName == "parallel_reduction") { cout << "Median throughput: " << double(N) / medianSeconds << " elements/second" << endl; }
    if (functionName == "adjust_brightness") { cout << "Median throughput: " << (double(width) * height) / medianSeconds << " pixels/second" << endl; }
}



int main() {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    try {
        
        // warmup gpu
        /*for (int i = 0; i < 50000; i++) {
            
            // first line added so gpu doesn't kill itself
            //auto iterationPool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            cout << i << endl;
            runGPUTest("vector_add", 1'000'000);
        } */
        //("matmul_tiled", 64);
        
        //runGPUTest("parallel_reduction", 16'777'216);
        
        cout << endl;
        cout << endl;
        
        runGPUTest("adjust_brightness", 1); // N unused; uses width/height.
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
