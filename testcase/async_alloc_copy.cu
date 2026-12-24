#include "testcase.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

namespace {
using Word = std::uint32_t;
constexpr int streams = 1;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Resources {
    cudaStream_t stream[streams]{};
    Word* host = nullptr;
    Word* data = nullptr;

    void close() {
        if (data) check(cudaFree(data));
        data = nullptr;
        check(cudaFreeHost(host));
        host = nullptr;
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
        for (auto s : stream) if (s) cudaStreamDestroy(s);
    }
};

testcase::Result mismatch(std::size_t i, Word expected, Word actual) {
    return {false, "async_alloc_copy index " + std::to_string(i) +
                   " expected " + std::to_string(expected) +
                   " got " + std::to_string(actual)};
}

__global__ void update(Word* data, std::size_t n, Word tag) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] = data[i] * 33u + Word(i) + tag + 1u;
}
} // namespace

namespace testcase {
Result async_alloc_copy(const Config& config) {
    const auto n = config.size;
    if (!n || n > (1u << 26) || config.iterations < 1) return {false, "Invalid size or iterations"};
    const auto bytes = n * sizeof(Word);
    const unsigned blocks = (n + 255) / 256;
    Resources r;
    try {
        for (auto& s : r.stream) check(cudaStreamCreate(&s));
        check(cudaMallocHost(&r.host, 2 * bytes));

        auto s = r.stream[0];
        for (std::size_t i = 0; i < n; ++i) r.host[n + i] = config.seed + 3u * Word(i);
        for (int k = 0; k < config.iterations; ++k) {
            check(cudaMallocAsync(&r.data, 2 * bytes, s));
            check(cudaMemcpyAsync(r.data, r.host + n, bytes, cudaMemcpyHostToDevice, s));
            check(cudaMemcpyAsync(r.data + n, r.data, bytes, cudaMemcpyDeviceToDevice, s));
            update<<<blocks, 256, 0, s>>>(r.data + n, n, Word(k));
            check(cudaGetLastError());
            check(cudaMemcpyAsync(r.host, r.data + n, bytes, cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            check(cudaFree(r.data));
            r.data = nullptr;
            for (std::size_t i = 0; i < n; ++i) {
                Word expected = config.seed + 3u * Word(i);
                expected = expected * 33u + Word(i) + Word(k) + 1u;
                if (r.host[i] != expected) return mismatch(i, expected, r.host[i]);
            }
        }
        r.close();
    } catch (const std::exception& e) {
        return {false, e.what()};
    }
    return {true, "async_alloc_copy passed"};
}
} // namespace testcase

#ifdef ORION_STANDALONE
int main() {
    auto result = testcase::async_alloc_copy(testcase::Config{});
    std::puts(result.message.c_str());
    return result.passed ? 0 : 1;
}
#endif
