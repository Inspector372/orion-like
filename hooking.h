#pragma once
#include <queue>
#include <functional>
#include <future>

struct launch_queue;
#define NO_WRAPPER 0

#define THREAD_NUM 9

enum record_type {
	RECORD_CULAUNCHKERNEL,
	RECORD_CULAUNCHKERNELEX,
	RECORD_STREAM_ENTRY,
    RECORD_OPERATION,
	RECORD_CUDAMEMSET,
	RECORD_CUDAMEMSETASYNC,
	RECORD_CUDAMEMCPY,
	RECORD_CUDAMEMCPYASYNC,
	RECORD_CUDAMALLOC,
	RECORD_CUDAMALLOCASYNC,
	RECORD_CUMEMALLOC,
	RECORD_CUMEMALLOCHOST,
	RECORD_CUMEMHOSTALLOC,
	RECORD_CUMEMFREE,
	RECORD_CUMEMFREEHOST,
	OTHERS
};

typedef struct record_cuLaunchKernel {
	CUfunction f;
	unsigned int gridDimX;
	unsigned int gridDimY;
	unsigned int gridDimZ; 
	unsigned int blockDimX;
	unsigned int blockDimY;
	unsigned int blockDimZ; 
	unsigned int sharedMemBytes;
	CUstream hStream;
	void** kernelParams;
	void** extra;

	uint32_t lidx;
	uint32_t hidx;
} record_cuLaunchKernel;

typedef struct record_cuLaunchKernelEx {
	CUlaunchConfig config;
	CUfunction f;
	void** kernelParams;
	void** extra;

	uint32_t lidx;
	uint32_t hidx;
} record_cuLaunchKernelEx;

struct driver_operation {
    std::function<CUresult(CUstream)> submit;
    CUresult result;
};

typedef struct record_cudaMemset {
	void* devPtr;
	int value;
	size_t count;
} record_cudaMemset;

typedef struct record_cudaMemsetAsync {
	void* devPtr;
	int value;
	size_t count;
	cudaStream_t stream;
} record_cudaMemsetAsync;

typedef struct record_cudaMemcpy {
	void* dst;
	const void* src;
	size_t count;
	cudaMemcpyKind kind;
} record_cudaMemcpy;

typedef struct record_cudaMemcpyAsync {
	void* dst;
	const void* src;
	size_t count;
	cudaMemcpyKind kind;
	cudaStream_t stream;
} record_cudaMemcpyAsync;

typedef struct record_cudaMalloc {
    void** devPtr;
    size_t size;
    cudaError_t* status;
} record_cudaMalloc;

typedef struct record_cudaMallocAsync {
    // The caller must keep the output location valid until the scheduler writes it.
    void** devPtr;
    size_t size;
    cudaStream_t stream;
} record_cudaMallocAsync;

typedef struct record_cuMemAlloc {
	CUdeviceptr* dptr;
	size_t bytesize;
	CUresult* status; // Caller stays in block() until the scheduler pops this record.
} record_cuMemAlloc;

typedef struct record_cuMemAllocHost {
	void** pp;
	size_t bytesize;
	CUresult* status; // Caller stays in block() until the scheduler pops this record.
} record_cuMemAllocHost;

typedef struct record_cuMemHostAlloc {
	void** pp;
	size_t bytesize;
	unsigned int flags;
	CUresult* status; // Caller stays in block() until the scheduler pops this record.
} record_cuMemHostAlloc;

typedef struct record_cuMemFree {
	CUdeviceptr dptr;
	CUresult* status; // Caller stays in block() until the scheduler pops this record.
} record_cuMemFree;

typedef struct record_cuMemFreeHost {
	void* p;
	CUresult* status; // Caller stays in block() until the scheduler pops this record.
} record_cuMemFreeHost;

union record_data {
    record_cudaMalloc r_cudaMalloc;
    record_cudaMallocAsync r_cudaMallocAsync;
	record_cuMemAlloc r_cuMemAlloc;
	record_cuMemAllocHost r_cuMemAllocHost;
	record_cuMemHostAlloc r_cuMemHostAlloc;
	record_cuMemFree r_cuMemFree;
	record_cuMemFreeHost r_cuMemFreeHost;
	record_cuLaunchKernel r_cuLaunchKernel;
	record_cuLaunchKernelEx r_cuLaunchKernelEx;
	launch_queue* stream_queue;
    driver_operation* operation;
	record_cudaMemset r_cudaMemset;
	record_cudaMemsetAsync r_cudaMemsetAsync;
	record_cudaMemcpy r_cudaMemcpy;
	record_cudaMemcpyAsync r_cudaMemcpyAsync;

	record_data() {}
	~record_data(){};
};

typedef struct queue_record {
	enum record_type type;
	union record_data data;
    CUstream requested_stream;
    std::promise<void>* done;
} queue_record;



// Slots are stable for the lifetime of the scheduler. Slot 0, 1 and 2
// are reserved for CUDA's default, legacy and per-thread stream handles.
struct launch_queue {
    CUstream inner_stream = nullptr;
    int owner = -1;
    bool closing = false;
    std::queue<queue_record> work_queue; // Protected by default_queue_mutex[owner].
};
