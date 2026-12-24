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
    return {false, "async_memset_copy index " + std::to_string(i) +
                   " expected " + std::to_string(expected) +
                   " got " + std::to_string(actual)};
}
} // namespace

namespace testcase {
Result async_memset_copy(const Config& config) {
    const auto n = config.size;
    if (!n || n > (1u << 26) || config.iterations < 1) return {false, "Invalid size or iterations"};
    const auto bytes = n + 2;
    Resources r;
    try {
        for (auto& s : r.stream) check(cudaStreamCreate(&s));
        check(cudaMallocHost(&r.host, bytes));
        check(cudaMalloc(&r.data, bytes));

        auto s = r.stream[0];
        // Exercise byte offsets and non-word-sized fills with two guard bytes.
        auto dst = reinterpret_cast<unsigned char*>(r.data);
        auto out = reinterpret_cast<unsigned char*>(r.host);
        for (int k = 0; k < config.iterations; ++k) {
            unsigned char value = 1 + (config.seed + Word(k)) % 254;
            check(cudaMemsetAsync(dst, 0, n + 2, s));
            check(cudaMemsetAsync(dst + 1, value, n, s));
            check(cudaMemcpyAsync(out, dst, n + 2, cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            for (std::size_t i = 0; i < n + 2; ++i) {
                Word expected = (i == 0 || i == n + 1) ? 0 : value;
                if (out[i] != expected) return mismatch(i, expected, out[i]);
            }
        }
        r.close();
    } catch (const std::exception& e) {
        return {false, e.what()};
    }
    return {true, "async_memset_copy passed"};
}
} // namespace testcase

#ifdef ORION_STANDALONE
int main() {
    auto result = testcase::async_memset_copy(testcase::Config{});
    std::puts(result.message.c_str());
    return result.passed ? 0 : 1;
}
#endif
