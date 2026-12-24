#include "testcase.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

namespace {
using Word = std::uint32_t;
constexpr int streams = 4;
constexpr int events = 3;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Resources {
    cudaStream_t stream[streams]{};
    cudaEvent_t event[events]{};
    Word* host = nullptr;
    Word* data = nullptr;

    void close() {
        if (data) check(cudaFree(data));
        data = nullptr;
        check(cudaFreeHost(host));
        host = nullptr;
        for (auto& e : event) {
            check(cudaEventDestroy(e));
            e = nullptr;
        }
        for (auto& s : stream) {
            check(cudaStreamDestroy(s));
            s = nullptr;
        }
    }

    ~Resources() {
        // Drain pending copies before releasing pinned memory on error.
        for (auto s : stream) if (s) cudaStreamSynchronize(s);
        if (data) cudaFree(data);
        if (host) cudaFreeHost(host);
        for (auto e : event) if (e) cudaEventDestroy(e);
        for (auto s : stream) if (s) cudaStreamDestroy(s);
    }
};

testcase::Result mismatch(std::size_t i, Word expected, Word actual) {
    return {false, "stream_work_multiple index " + std::to_string(i) +
                   " expected " + std::to_string(expected) +
                   " got " + std::to_string(actual)};
}

__global__ void update(Word* data, std::size_t n, Word tag) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] = data[i] * 33u + Word(i) + tag + 1u;
}
} // namespace

namespace testcase {
Result stream_work_multiple(const Config& config) {
    const auto n = config.size;
    if (!n || n > (1u << 26) || config.iterations < 1) return {false, "Invalid size or iterations"};
    const auto bytes = n * sizeof(Word);
    const unsigned blocks = (n + 255) / 256;
    Resources r;
    try {
        for (auto& s : r.stream) check(cudaStreamCreate(&s));
        for (auto& e : r.event) check(cudaEventCreate(&e));
        check(cudaMallocHost(&r.host, streams * bytes));
        check(cudaMalloc(&r.data, streams * bytes));

        // Independent lanes occupy disjoint slices. Stream 0 joins the other three.
        for (int lane = 0; lane < streams; ++lane) {
            auto s = r.stream[lane];
            auto offset = lane * n;
            check(cudaMemsetAsync(r.data + offset, 0, bytes, s));
            for (int k = 0; k < config.iterations; ++k) {
                update<<<blocks, 256, 0, s>>>(r.data + offset, n, config.seed + lane);
                check(cudaGetLastError());
            }
            check(cudaMemcpyAsync(r.host + offset, r.data + offset, bytes,
                                  cudaMemcpyDeviceToHost, s));
            if (lane > 0) check(cudaEventRecord(r.event[lane - 1], s));
        }
        for (auto e : r.event) check(cudaStreamWaitEvent(r.stream[0], e, 0));
        check(cudaStreamSynchronize(r.stream[0]));

        for (std::size_t i = 0; i < streams * n; ++i) {
            Word expected = 0;
            for (int k = 0; k < config.iterations; ++k) {
                expected = expected * 33u + Word(i % n) + config.seed + Word(i / n) + 1u;
            }
            if (r.host[i] != expected) return mismatch(i, expected, r.host[i]);
        }
        r.close();
    } catch (const std::exception& e) {
        return {false, e.what()};
    }
    return {true, "stream_work_multiple passed"};
}
} // namespace testcase

#ifdef ORION_STANDALONE
int main() {
    auto result = testcase::stream_work_multiple(testcase::Config{});
    std::puts(result.message.c_str());
    return result.passed ? 0 : 1;
}
#endif
