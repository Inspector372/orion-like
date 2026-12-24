#include "testcase.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

namespace {
using Word = std::uint32_t;
constexpr int streams = 10;
constexpr int events = 1;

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
    return {false, "event_multiple_record index " + std::to_string(i) +
                   " expected " + std::to_string(expected) +
                   " got " + std::to_string(actual)};
}

__global__ void update(Word* data, std::size_t n, Word tag) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] = data[i] * 33u + Word(i) + tag + 1u;
}
} // namespace

namespace testcase {
Result event_multiple_record(const Config& config) {
    const auto n = config.size;
    if (!n || n > (1u << 26) || config.iterations < 1) return {false, "Invalid size or iterations"};
    const auto bytes = n * sizeof(Word);
    const unsigned blocks = (n + 255) / 256;
    Resources r;
    try {
        for (auto& s : r.stream) check(cudaStreamCreate(&s));
        for (auto& e : r.event) check(cudaEventCreate(&e));
        check(cudaMallocHost(&r.host, bytes));
        check(cudaMalloc(&r.data, bytes));

        check(cudaMemsetAsync(r.data, 0, bytes, r.stream[0]));
        // Each stage reads the previous result. Repeating the chain also orders
        // the last stage of one iteration before the first of the next.
        for (int k = 0; k < config.iterations; ++k) {
            for (int stage = 0; stage < streams; ++stage) {
                auto s = r.stream[stage];
                update<<<blocks, 256, 0, s>>>(r.data, n, config.seed + stage);
                check(cudaGetLastError());
                if (stage + 1 == streams && k + 1 == config.iterations) break;
                // Enqueue the wait before overwriting the same event at the next stage.
                auto e = r.event[0];
                check(cudaEventRecord(e, s));
                check(cudaStreamWaitEvent(r.stream[(stage + 1) % streams], e, 0));
            }
        }
        auto last = r.stream[streams - 1];
        check(cudaMemcpyAsync(r.host, r.data, bytes, cudaMemcpyDeviceToHost, last));
        check(cudaEventRecord(r.event[0], last));
        check(cudaEventSynchronize(r.event[0]));

        for (std::size_t i = 0; i < n; ++i) {
            Word expected = 0;
            for (int k = 0; k < config.iterations; ++k) {
                for (int stage = 0; stage < streams; ++stage)
                    expected = expected * 33u + Word(i) + config.seed + stage + 1u;
            }
            if (r.host[i] != expected) return mismatch(i, expected, r.host[i]);
        }
        r.close();
    } catch (const std::exception& e) {
        return {false, e.what()};
    }
    return {true, "event_multiple_record passed"};
}
} // namespace testcase

#ifdef ORION_STANDALONE
int main() {
    auto result = testcase::event_multiple_record(testcase::Config{});
    std::puts(result.message.c_str());
    return result.passed ? 0 : 1;
}
#endif
