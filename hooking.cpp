/*
	hooking.cpp

	There are APIs which need to be hooked in device-level,
	and APIs which is okay to be hooked in runtime-level.
	* NO HOOK * Device Management: cuFlushGPUDirectRDMAWrites() is a blocking API, otherwise no hooking is needed.
	* NO HOOK * Context Management(Driver): The hooking itself is not a big deal, but launching in OS thread will struggle to give its error state, etc... to user thread.
											For now just leave it as no hooking.
	* DEVICE HOOK * Module Management(Driver): 	If a tenant loads a module, then the OS must be able to use it(because hooking is ultimately coming to OS).
											This might need hooking the whole API.
											Some module functions collide with cuLaunchKernel(). Inspect this and hook if needed.
	* NO HOOK * Library Management(Driver): Almost asme as module management part.
											One thing is there are some functions that feeds configuration to kernels,
											but need to think if OS should ignore such user-level configurations.
											For now just leave it as no hooking.
	* NO HOOK * Error Handling:				This will be implemented later with error queue for clients.
	* DEVICE HOOK * Memory Management:		Need to be hooked, and need to be distinguished.
											The top design is differtiantiate between 'pure-memory' operation and 'kernel-may-involved' operations.
											I want to make a separate work queue dealing with only memory operations because that is how CUDA works.
											As mentioned earlier, some operations like cudaMemset() or cudaMemcpy(..., DtoD) involves kernel launch, so they need to be treated like kernel launch.
	* DRIVER HOOK * Stream & Event Management: virtual streams, event records and waits.

	
	Cooperative Launch: 					LithOS mentioned that we need to turn off atomization for here.
                                            Will be implemented later.

	Graph Management:						Will be implemented later.

	
*/

#include <dlfcn.h>
#include <stdio.h>
#include <sys/types.h>
#include <syscall.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <queue>
#include <vector>
#include <pthread.h>
#include <assert.h>
#include <string.h>

#include "hooking.h"

/* Just error handling of c++ name mangling. */
typedef cudaError_t (*PFN_cudaLaunchKernel)(
    const void*, dim3, dim3, void**, size_t, cudaStream_t
);

using namespace std;

/* libcuda.so.1 handle */
void* cu_handle = NULL;

/* switch variable for no-hook launches(for initial launches) */
bool no_hook = true;

/* id of clients. */
pthread_t* thread_ids;

/* 
	Per-client operation FIFO. Explicit streams add dispatch tokens here.

*/
queue<queue_record>** default_queue;
pthread_mutex_t** default_queue_mutex;

/*
	function that loads the real instance of dlsym().
*/
static void* real_dlsym(void* handle, const char* symbol) {
    static void* (*lookup)(void*, const char*) =
        (void* (*)(void*, const char*))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    return lookup ? lookup(handle, symbol) : NULL;
}

/*
	variable for identifying if current launch is from cudaLaunchKernel(), or separate mechanism
*/
bool cudaLaunchKernel_launched[THREAD_NUM];

/*
    Context synchronization mutex.
*/
pthread_mutex_t* context_sync_mutex_thr;


int get_idx() {
	assert(thread_ids != NULL);
	pthread_t tid = pthread_self();
	// fprintf(stderr, "tid = %ld\n", tid);
	// pid_t tid = syscall(SYS_gettid);
	int idx = -1;
	for (int i = 0; i < THREAD_NUM; i++) {
		if (pthread_equal(tid, thread_ids[i])) {
			idx = i;
			break;
		}
	}
	assert(idx != -1);
	// fprintf(stderr, "idx = %d\n", idx);
	return idx;
}

void block(int idx, pthread_mutex_t** mutexes, queue<queue_record>** kqueues) {
	while (1) {
		pthread_mutex_lock(mutexes[idx]);
		volatile int sz = kqueues[idx]->size();
		pthread_mutex_unlock(mutexes[idx]);
		if (sz==0)
			break;
	}
}

/*
	** intercept part **

	Reference:
	curtSCHED: Architecture-Independent Real-Time GPU Scheduling via Statistical Deferrable Servers by Hao Zhang, Frank Muelle(https://github.com/zhanghao5/curtSCHED/blob/main/cusched.cpp)

	cuda resolves names dynamically using this path:
	1. dlsym() on cuGetProcAddress_v2
	2. cuGetProcAddress_v2 on cuGetProcAddress
	3. cuGetProcAddress on cuLaunchKernel(and a lot of other cuda driver functions)

	So what we do is:
	1. hooked dlsym() and return our own (hook)cuGetProcAddress_v2 address.
	2. cuGetProcAddress_v2() is invoked and we hook it.
	3. hooked cuGetProcAddress_v2() and return our own (hook)cuGetProcAddress address.
	4. cuGetProcAddress() is invoked and we hook it.
	5. hooked cuGetProcAddress() and return our own (hook)cuLaunchKernel address.
	6. further all cuLaunchKernel is hooked.

*/
// Resolve driver symbols without passing through our dlsym hook.
static void* memory_driver_symbol(const char* symbol) {
    static void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    return driver ? real_dlsym(driver, symbol) : NULL;
}

static int memory_client_idx() {
    // Startup, scheduler and unregistered threads must not self-enqueue.
    if (no_hook || !thread_ids || !default_queue || !default_queue_mutex) return -1;
    for (int i = 0; i < THREAD_NUM; ++i)
        if (pthread_equal(pthread_self(), thread_ids[i])) return i;
    return -1;
}

// A token in the owner's operation FIFO schedules one entry of its stream FIFO.
static const uintptr_t slot_count = 4096;
static launch_queue stream_slots[slot_count];
static CUevent event_slots[slot_count];
static pthread_mutex_t slots_mutex = PTHREAD_MUTEX_INITIALIZER;
static CUstream client_ptds[THREAD_NUM];

extern "C" void register_client_stream(int client, CUstream stream) {
    client_ptds[client] = stream;
}

struct stream_target {
    int owner;
    launch_queue* slot;
    CUstream stream;
};

// Caller holds slots_mutex until insertion into the operation FIFO.
static CUresult find_target(int client, CUstream stream, stream_target& target) {
    target = {client, nullptr, stream};
    uintptr_t id = (uintptr_t)stream;
    if (id <= 2 || id >= slot_count) return CUDA_SUCCESS;
    launch_queue& slot = stream_slots[id];
    if (slot.owner < 0 || slot.closing) return CUDA_ERROR_INVALID_HANDLE;
    target = {slot.owner, &slot, slot.inner_stream};
    return CUDA_SUCCESS;
}

// Caller holds the owner's operation FIFO mutex.
static void push_stream_record(const stream_target& target, const queue_record& record) {
    if (!target.slot) {
        default_queue[target.owner]->push(record);
        return;
    }
    target.slot->work_queue.push(record);
    record_data token;
    token.stream_queue = target.slot;
    default_queue[target.owner]->push({RECORD_STREAM_ENTRY, token});
}

// Keep borrowed arguments alive through driver submission, including cross-client use.
static CUresult submit_records(int client, CUstream stream, queue_record record,
                               unsigned count = 1, unsigned atom_size = 0, bool wait = true) {
    std::promise<void> done;
    if (stream == CU_STREAM_LEGACY) stream = nullptr;
    record.requested_stream = stream;
    pthread_mutex_lock(&slots_mutex);
    stream_target target;
    CUresult result = find_target(client, stream, target);
    if (result == CUDA_SUCCESS) {
        pthread_mutex_lock(default_queue_mutex[target.owner]);
        for (unsigned i = 0; i < count; ++i) {
            if (i + 1 == count && (wait || target.owner != client)) record.done = &done;
            push_stream_record(target, record);
            if (record.type == RECORD_CULAUNCHKERNEL) {
                record.data.r_cuLaunchKernel.lidx += atom_size;
                record.data.r_cuLaunchKernel.hidx += atom_size;
            } else if (record.type == RECORD_CULAUNCHKERNELEX) {
                record.data.r_cuLaunchKernelEx.lidx += atom_size;
                record.data.r_cuLaunchKernelEx.hidx += atom_size;
            }
        }
        pthread_mutex_unlock(default_queue_mutex[target.owner]);
    }
    pthread_mutex_unlock(&slots_mutex);
    if (result == CUDA_SUCCESS && (wait || target.owner != client))
        done.get_future().wait();
    return result;
}

static CUresult run_operation(int client, CUstream stream, std::function<CUresult(CUstream)> submit) {
    driver_operation op = {submit, CUDA_SUCCESS};
    record_data data;
    data.operation = &op;
    CUresult result = submit_records(client, stream, {RECORD_OPERATION, data});
    return result == CUDA_SUCCESS ? op.result : result;
}

extern "C" {

CUresult CUDAAPI cuMemAlloc(CUdeviceptr* dptr, size_t bytesize) {
    static CUresult (CUDAAPI *real_cuMemAlloc)(CUdeviceptr*, size_t) =
        (CUresult (CUDAAPI *)(CUdeviceptr*, size_t))memory_driver_symbol("cuMemAlloc_v2");
    if (real_cuMemAlloc == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuMemAlloc(dptr, bytesize);

    CUresult status = CUDA_SUCCESS;
    record_cuMemAlloc new_record = {dptr, bytesize, &status};
    union record_data new_record_data;
    new_record_data.r_cuMemAlloc = new_record;
    queue_record new_qrecord = {RECORD_CUMEMALLOC, new_record_data};

    pthread_mutex_lock(default_queue_mutex[idx]);
    default_queue[idx]->push(new_qrecord);
    pthread_mutex_unlock(default_queue_mutex[idx]);

    block(idx, default_queue_mutex, default_queue);
    return status;
}


CUresult CUDAAPI cuMemAllocHost(void** pp, size_t bytesize) {
    static CUresult (CUDAAPI *real_cuMemAllocHost)(void**, size_t) =
        (CUresult (CUDAAPI *)(void**, size_t))memory_driver_symbol("cuMemAllocHost_v2");
    if (real_cuMemAllocHost == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuMemAllocHost(pp, bytesize);

    CUresult status = CUDA_SUCCESS;
    record_cuMemAllocHost new_record = {pp, bytesize, &status};
    union record_data new_record_data;
    new_record_data.r_cuMemAllocHost = new_record;
    queue_record new_qrecord = {RECORD_CUMEMALLOCHOST, new_record_data};

    pthread_mutex_lock(default_queue_mutex[idx]);
    default_queue[idx]->push(new_qrecord);
    pthread_mutex_unlock(default_queue_mutex[idx]);

    block(idx, default_queue_mutex, default_queue);
    return status;
}


CUresult CUDAAPI cuMemHostAlloc(void** pp, size_t bytesize, unsigned int flags) {
    static CUresult (CUDAAPI *real_cuMemHostAlloc)(void**, size_t, unsigned int) =
        (CUresult (CUDAAPI *)(void**, size_t, unsigned int))memory_driver_symbol("cuMemHostAlloc");
    if (real_cuMemHostAlloc == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuMemHostAlloc(pp, bytesize, flags);

    CUresult status = CUDA_SUCCESS;
    record_cuMemHostAlloc new_record = {pp, bytesize, flags, &status};
    union record_data new_record_data;
    new_record_data.r_cuMemHostAlloc = new_record;
    queue_record new_qrecord = {RECORD_CUMEMHOSTALLOC, new_record_data};

    pthread_mutex_lock(default_queue_mutex[idx]);
    default_queue[idx]->push(new_qrecord);
    pthread_mutex_unlock(default_queue_mutex[idx]);

    block(idx, default_queue_mutex, default_queue);
    return status;
}


CUresult CUDAAPI cuMemFree(CUdeviceptr dptr) {
    static CUresult (CUDAAPI *real_cuMemFree)(CUdeviceptr) =
        (CUresult (CUDAAPI *)(CUdeviceptr))memory_driver_symbol("cuMemFree_v2");
    if (real_cuMemFree == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuMemFree(dptr);

    CUresult status = CUDA_SUCCESS;
    record_cuMemFree new_record = {dptr, &status};
    union record_data new_record_data;
    new_record_data.r_cuMemFree = new_record;
    queue_record new_qrecord = {RECORD_CUMEMFREE, new_record_data};

    pthread_mutex_lock(default_queue_mutex[idx]);
    default_queue[idx]->push(new_qrecord);
    pthread_mutex_unlock(default_queue_mutex[idx]);

    block(idx, default_queue_mutex, default_queue);
    return status;
}


CUresult CUDAAPI cuMemFreeHost(void* p) {
    static CUresult (CUDAAPI *real_cuMemFreeHost)(void*) =
        (CUresult (CUDAAPI *)(void*))memory_driver_symbol("cuMemFreeHost");
    if (real_cuMemFreeHost == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuMemFreeHost(p);

    CUresult status = CUDA_SUCCESS;
    record_cuMemFreeHost new_record = {p, &status};
    union record_data new_record_data;
    new_record_data.r_cuMemFreeHost = new_record;
    queue_record new_qrecord = {RECORD_CUMEMFREEHOST, new_record_data};

    pthread_mutex_lock(default_queue_mutex[idx]);
    default_queue[idx]->push(new_qrecord);
    pthread_mutex_unlock(default_queue_mutex[idx]);

    block(idx, default_queue_mutex, default_queue);
    return status;
}


cudaError_t cudaDeviceSynchronize(void) {
    static cudaError_t (*sync)() = (cudaError_t (*)())real_dlsym(RTLD_NEXT, "cudaDeviceSynchronize");
    int client = memory_client_idx();
    if (client >= 0) block(client, default_queue_mutex, default_queue);
    return sync ? sync() : cudaErrorInitializationError;
}

/*
	** Kernel-like APIs **
	Hook for cuLaunchKernel, ... etc
	They are mainly modifying GPU conternts in allocated memory.
	Kernel Queue will handle this.
*/

cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {

    int idx = memory_client_idx();
    static cudaError_t (CUDARTAPI *real_cudaLaunchKernel)(const void*, dim3, dim3, void**, size_t, cudaStream_t) =
            (cudaError_t (CUDARTAPI *)(const void*, dim3, dim3, void**, size_t, cudaStream_t))real_dlsym(RTLD_NEXT, "cudaLaunchKernel");
    if (!real_cudaLaunchKernel) return cudaErrorInitializationError;
    if (no_hook || idx < 0) {
        return real_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
    }
	// fprintf(stderr, "[cudaHook] caught call from %d!\n", idx);
	cudaLaunchKernel_launched[idx] = true;
    // pthread_mutex_lock(context_sync_mutex_thr);
	cudaError_t err = real_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
    // pthread_mutex_unlock(context_sync_mutex_thr);
	cudaLaunchKernel_launched[idx] = false;
	// fprintf(stderr, "[cudaHook] block-start from %d!\n", idx);
	block(idx, default_queue_mutex, default_queue);
	// fprintf(stderr, "[cudaHook] block-end from %d!\n", idx);
	
	return err;
}

CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, 
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ, 
                        unsigned int sharedMemBytes, CUstream hStream, void** kernelParams, void** extra) {

    static CUresult (CUDAAPI *real_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**) =
        (CUresult (CUDAAPI *)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**))memory_driver_symbol("cuLaunchKernel");
    if (real_cuLaunchKernel == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0 || no_hook) return real_cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra);

	fprintf(stderr, "[cuHook] caught call from %d!\n", idx);

	// inspect kernel size and setup atomization info.

	// Change: now we atomize it in block boundary always.
	// This is more logical.
	int total_grid_dim = gridDimX * gridDimY * gridDimZ;

	// atom_size is now defined as number of 'block'.
	// TODO: dynamically adjust atom_size.
	int atom_num = 8;
	int atom_size = (total_grid_dim % atom_num == 0) ? (total_grid_dim / atom_num) : (total_grid_dim / atom_num + 1);
	

	record_cuLaunchKernel new_record;
	
	assert(default_queue_mutex != NULL);
	assert(default_queue != NULL);

	new_record = {f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra, 0, (uint32_t)atom_size};
	union record_data new_record_data;
	new_record_data.r_cuLaunchKernel = new_record;
	queue_record new_qrecord = {RECORD_CULAUNCHKERNEL, new_record_data};

	return submit_records(idx, hStream, new_qrecord,
                          NO_WRAPPER ? 1 : atom_num, atom_size, !cudaLaunchKernel_launched[idx]);

}

static CUresult event_handle(CUevent event, CUevent& inner);

CUresult cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
    static CUresult (CUDAAPI *real_cuLaunchKernelEx)(const CUlaunchConfig*, CUfunction, void**, void**) =
        (CUresult (CUDAAPI *)(const CUlaunchConfig*, CUfunction, void**, void**))memory_driver_symbol("cuLaunchKernelEx");
    if (real_cuLaunchKernelEx == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0 || no_hook) return real_cuLaunchKernelEx(config, f, kernelParams, extra);

    if (!config || (config->numAttrs && !config->attrs)) return CUDA_ERROR_INVALID_VALUE;
    // Launch-completion and programmatic events belong to a single physical
    // launch. Submit once and translate event handles in a private config.
    for (unsigned i = 0; i < config->numAttrs; ++i) {
        CUlaunchAttributeID id = config->attrs[i].id;
        if (id != CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT &&
            id != CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT) continue;
        return run_operation(idx, config->hStream, [=](CUstream inner) {
            CUlaunchConfig copy = *config;
            std::vector<CUlaunchAttribute> attrs(config->attrs, config->attrs + config->numAttrs);
            for (auto& attr : attrs) {
                CUevent* event = nullptr;
                if (attr.id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT)
                    event = &attr.value.programmaticEvent.event;
                if (attr.id == CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT)
                    event = &attr.value.launchCompletionEvent.event;
                if (event) {
                    CUresult result = event_handle(*event, *event);
                    if (result != CUDA_SUCCESS) return result;
                }
            }
            copy.attrs = attrs.data();
            copy.hStream = inner;
            return real_cuLaunchKernelEx(&copy, f, kernelParams, extra);
        });
    }

	fprintf(stderr, "[cuExHook] caught call from %d!\n", idx);

	int total_grid_dim = config->gridDimX * config->gridDimY * config->gridDimZ;

	// TODO: dynamically adjust atom_size.
	int atom_num = 8;
	int atom_size = (total_grid_dim % atom_num == 0) ? (total_grid_dim / atom_num) : (total_grid_dim / atom_num + 1);
	
	record_cuLaunchKernelEx new_record;
	
	assert(default_queue_mutex != NULL);
	assert(default_queue != NULL);

	new_record = {*config, f, kernelParams, extra, 0, (uint32_t)atom_size};
	union record_data new_record_data;
	new_record_data.r_cuLaunchKernelEx = new_record;
	queue_record new_qrecord = {RECORD_CULAUNCHKERNELEX, new_record_data};


	return submit_records(idx, config->hStream, new_qrecord,
                          NO_WRAPPER ? 1 : atom_num, atom_size,
                          config->numAttrs || !cudaLaunchKernel_launched[idx]);

}

CUresult cuLaunchKernel_ptsz(CUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, 
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ, 
                        unsigned int sharedMemBytes, CUstream hStream, void** kernelParams, void** extra) {
	if (memory_client_idx() >= 0) return cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream ? hStream : CU_STREAM_PER_THREAD, kernelParams, extra);
	
    static CUresult (CUDAAPI *real_cuLaunchKernel_ptsz)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**) =
        (CUresult (CUDAAPI *)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**))memory_driver_symbol("cuLaunchKernel_ptsz");
    if (real_cuLaunchKernel_ptsz == NULL) return CUDA_ERROR_NOT_INITIALIZED;

	return real_cuLaunchKernel_ptsz(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra);

	
}

CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
	if (memory_client_idx() >= 0 && config) {
        CUlaunchConfig copy = *config;
        if (!copy.hStream) copy.hStream = CU_STREAM_PER_THREAD;
        return cuLaunchKernelEx(&copy, f, kernelParams, extra);
    }

    static CUresult (CUDAAPI *real_cuLaunchKernelEx_ptsz)(const CUlaunchConfig*, CUfunction, void**, void**) =
        (CUresult (CUDAAPI *)(const CUlaunchConfig*, CUfunction, void**, void**))memory_driver_symbol("cuLaunchKernelEx_ptsz");
    if (real_cuLaunchKernelEx_ptsz == NULL) return CUDA_ERROR_NOT_INITIALIZED;

	return real_cuLaunchKernelEx_ptsz(config, f, kernelParams, extra);

}

CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
	fprintf(stderr, "Warning: (non-implemented) cuGraphLaunch is captured!\n");

	static CUresult (CUDAAPI *real_cuGraphLaunch)(CUgraphExec, CUstream) =
        (CUresult (CUDAAPI *)(CUgraphExec, CUstream))memory_driver_symbol("cuGraphLaunch");
    if (real_cuGraphLaunch == NULL) return CUDA_ERROR_NOT_INITIALIZED;

	int client = memory_client_idx();
    if (client >= 0) return run_operation(client, hStream, [=](CUstream inner) {
        return real_cuGraphLaunch(hGraphExec, inner);
    });
    return real_cuGraphLaunch(hGraphExec, hStream);
	
}

CUresult cuLaunchCooperativeKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, 
                        		unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ, 
                        		unsigned int sharedMemBytes, CUstream hStream, void** kernelParams) {
	fprintf(stderr, "Warning: (non-implemented) cuLaunchCooperativeKernel is captured!\n");

    static CUresult (CUDAAPI *real_cuLaunchCooperativeKernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**) =
        (CUresult (CUDAAPI *)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**))memory_driver_symbol("cuLaunchCooperativeKernel");
    if (real_cuLaunchCooperativeKernel == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    
	int client = memory_client_idx();
    if (client >= 0) return run_operation(client, hStream, [=](CUstream inner) {
        return real_cuLaunchCooperativeKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, inner, kernelParams);
    });
    return real_cuLaunchCooperativeKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams);
}


/*
	Hook for cudaMemset, cudaMemsetAsync, ...
	cudaMemcpy DtoD, ...
	which internally calls a kernel silently.
	They *must* be launched with the scheduler, otherwise it will break libsmctrl logic!
	
*/
cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
    int idx = memory_client_idx();
    if (idx < 0) {
        static cudaError_t (CUDARTAPI *real_cudaMemset)(void*, int, size_t) =
            (cudaError_t (CUDARTAPI *)(void*, int, size_t))real_dlsym(RTLD_NEXT, "cudaMemset");
        if (!real_cudaMemset) return cudaErrorInitializationError;
        return real_cudaMemset(devPtr, value, count);
    }
	fprintf(stderr, "[cudaMemsetHook] hooked from %d!\n", idx);

	assert(default_queue_mutex != NULL);
	assert(default_queue != NULL);

	record_cudaMemset new_record;
	new_record = {devPtr, value, count};
	union record_data new_record_data;
	new_record_data.r_cudaMemset = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMSET, new_record_data};

	pthread_mutex_lock(default_queue_mutex[idx]);
	default_queue[idx]->push(new_qrecord);
	pthread_mutex_unlock(default_queue_mutex[idx]);
	
	fprintf(stderr, "[cudaMemsetHook] blocking from %d!\n", idx);
	block(idx, default_queue_mutex, default_queue);
	fprintf(stderr, "[cudaMemsetHook] unblocking from %d!\n", idx);

	return cudaSuccess;

}

cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) {
	int idx = memory_client_idx();
    if (idx < 0) {
        static cudaError_t (CUDARTAPI *real_cudaMemsetAsync)(void*, int, size_t, cudaStream_t) =
            (cudaError_t (CUDARTAPI *)(void*, int, size_t, cudaStream_t))real_dlsym(RTLD_NEXT, "cudaMemsetAsync");
        if (!real_cudaMemsetAsync) return cudaErrorInitializationError;
        return real_cudaMemsetAsync(devPtr, value, count, stream);
    }
	fprintf(stderr, "[cudaMemsetAsyncHook] hooked from %d!\n", idx);

	assert(default_queue_mutex != NULL);
	assert(default_queue != NULL);

	record_cudaMemsetAsync new_record;
	new_record = {devPtr, value, count, stream};
	union record_data new_record_data;
	new_record_data.r_cudaMemsetAsync = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMSETASYNC, new_record_data};

	CUresult result = submit_records(idx, stream, new_qrecord);
    return (cudaError_t)result;
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    int idx = memory_client_idx();
    if (idx < 0) {
        static cudaError_t (CUDARTAPI *real_cudaMemcpy)(void*, const void*, size_t, cudaMemcpyKind) =
            (cudaError_t (CUDARTAPI *)(void*, const void*, size_t, cudaMemcpyKind))real_dlsym(RTLD_NEXT, "cudaMemcpy");
        if (!real_cudaMemcpy) return cudaErrorInitializationError;
        return real_cudaMemcpy(dst, src, count, kind);
    }
	fprintf(stderr, "[cudaMemcpyHook] hooked from %d!\n", idx);

	assert(default_queue_mutex != NULL);
	assert(default_queue != NULL);

	record_cudaMemcpy new_record;
	new_record = {dst, src, count, kind};
	union record_data new_record_data;
	new_record_data.r_cudaMemcpy = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMCPY, new_record_data};

	pthread_mutex_lock(default_queue_mutex[idx]);
	default_queue[idx]->push(new_qrecord);
	pthread_mutex_unlock(default_queue_mutex[idx]);
	
	fprintf(stderr, "[cudaMemcpyHook] blocking from %d!\n", idx);
	block(idx, default_queue_mutex, default_queue);
	fprintf(stderr, "[cudaMemcpyHook] unblocking from %d!\n", idx);

	return cudaSuccess;

}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
    int idx = memory_client_idx();
    if (idx < 0) {
        static cudaError_t (CUDARTAPI *real_cudaMemcpyAsync)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) =
            (cudaError_t (CUDARTAPI *)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t))real_dlsym(RTLD_NEXT, "cudaMemcpyAsync");
        if (!real_cudaMemcpyAsync) return cudaErrorInitializationError;
        return real_cudaMemcpyAsync(dst, src, count, kind, stream);
    }
	fprintf(stderr, "[cudaMemcpyAsyncHook] hooked from %d!\n", idx);

	assert(default_queue_mutex != NULL);
	assert(default_queue != NULL);

	record_cudaMemcpyAsync new_record;
	new_record = {dst, src, count, kind, stream};
	union record_data new_record_data;
	new_record_data.r_cudaMemcpyAsync = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMCPYASYNC, new_record_data};

	CUresult result = submit_records(idx, stream, new_qrecord);
    return (cudaError_t)result;

}

cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size) {
    int idx = memory_client_idx();
    if (idx < 0) {
        static cudaError_t (CUDARTAPI *real_cudaMalloc)(void**, size_t) =
            (cudaError_t (CUDARTAPI *)(void**, size_t))dlsym(RTLD_NEXT, "cudaMalloc");
        if (!real_cudaMalloc) return cudaErrorInitializationError;
        return real_cudaMalloc(devPtr, size);
    }

    cudaError_t status = cudaErrorInitializationError;
    union record_data data;
    data.r_cudaMalloc = {devPtr, size, &status};
    queue_record record = {RECORD_CUDAMALLOC, data};

    pthread_mutex_lock(default_queue_mutex[idx]);
    default_queue[idx]->push(record);
    pthread_mutex_unlock(default_queue_mutex[idx]);

    // The caller needs both the pointer and the allocation status before returning.
    block(idx, default_queue_mutex, default_queue);
    return status;
}

cudaError_t CUDARTAPI cudaMallocAsync(void** devPtr, size_t size, cudaStream_t stream) {
    int idx = memory_client_idx();
    if (idx < 0) {
        static cudaError_t (CUDARTAPI *real_cudaMallocAsync)(void**, size_t, cudaStream_t) =
            (cudaError_t (CUDARTAPI *)(void**, size_t, cudaStream_t))dlsym(RTLD_NEXT, "cudaMallocAsync");
        if (!real_cudaMallocAsync) return cudaErrorInitializationError;
        return real_cudaMallocAsync(devPtr, size, stream);
    }

    union record_data data;
    data.r_cudaMallocAsync = {devPtr, size, stream};
    queue_record record = {RECORD_CUDAMALLOCASYNC, data};

    CUresult result = submit_records(idx, stream, record);
    return (cudaError_t)result;
}

/*
    Hook for APIs that need *context synchronization*.
    running of these API blocks every kernel launch, and they need to wait until all works are completed.
    it's never invoked before one cycle of kernel: kernel-metadata insert-metadata check is finished.
*/
CUresult cuLibraryGetModule(CUmodule* pMod, CUlibrary library) {
    static CUresult (CUDAAPI *real_cuLibraryGetModule)(CUmodule*, CUlibrary) =
        (CUresult (CUDAAPI *)(CUmodule*, CUlibrary))memory_driver_symbol("cuLibraryGetModule");
    if (real_cuLibraryGetModule == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (no_hook) return real_cuLibraryGetModule(pMod, library);

    // Wait until whole cuLaunchKernel -> metadata insert -> metadata check is finished.
    pthread_mutex_lock(context_sync_mutex_thr);
    CUresult result = real_cuLibraryGetModule(pMod, library);
    pthread_mutex_unlock(context_sync_mutex_thr);
    return result;
}

CUresult cuLibraryLoadData(CUlibrary* library, const void* code, CUjit_option* jitOptions, void** jitOptionsValues, unsigned int  numJitOptions, CUlibraryOption* libraryOptions, void** libraryOptionValues, unsigned int  numLibraryOptions) {
    static CUresult (CUDAAPI *real_cuLibraryLoadData)(CUlibrary*, const void*, CUjit_option*, void**, unsigned int, CUlibraryOption*, void**, unsigned int) =
        (CUresult (CUDAAPI *)(CUlibrary*, const void*, CUjit_option*, void**, unsigned int, CUlibraryOption*, void**, unsigned int))memory_driver_symbol("cuLibraryLoadData");
    if (real_cuLibraryLoadData == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (no_hook) return real_cuLibraryLoadData(library, code, jitOptions, jitOptionsValues, numJitOptions, libraryOptions, libraryOptionValues, numLibraryOptions);
    
    // Wait until whole cuLaunchKernel -> metadata insert -> metadata check is finished.
    pthread_mutex_lock(context_sync_mutex_thr);
    CUresult result = real_cuLibraryLoadData(library, code, jitOptions, jitOptionsValues, numJitOptions, libraryOptions, libraryOptionValues, numLibraryOptions);
    pthread_mutex_unlock(context_sync_mutex_thr);
    return result;
}

CUresult cuLibraryUnload(CUlibrary library) {
    static CUresult (CUDAAPI *real_cuLibraryUnload)(CUlibrary) =
        (CUresult (CUDAAPI *)(CUlibrary))memory_driver_symbol("cuLibraryUnload");
    if (real_cuLibraryUnload == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (no_hook) return real_cuLibraryUnload(library);

    pthread_mutex_lock(context_sync_mutex_thr);
    CUresult result = real_cuLibraryUnload(library);
    pthread_mutex_unlock(context_sync_mutex_thr);
    return result;
}

/*
    Stream operation APIs.
    Each cuStreamCreate() always makes a queue and associated stream.
    Job submitted to the queue is going to the associated stream.

    Graph APIs(cuStreamBeginCapture, ...) are not included here.
*/
/*

Deferred Stream Operation APIs. Later.

CUresult cuStreamAddCallback (CUstream hStream, CUstreamCallback callback, void* userData, unsigned int flags)
CUresult cuStreamAttachMemAsync (CUstream hStream, CUdeviceptr dptr, size_t length, unsigned int flags)
CUresult cuStreamCopyAttributes ( CUstream dst, CUstream src )
CUresult cuStreamGetAttribute ( CUstream hStream, CUstreamAttrID attr, CUstreamAttrValue* value_out )
cuStreamGetCtx ( CUstream hStream, CUcontext* pctx )
cuStreamGetCtx_v2 ( CUstream hStream, CUcontext* pCtx, CUgreenCtx* pGreenCtx )
cuStreamGetDevice ( CUstream hStream, CUdevice* device )
cuStreamGetFlags ( CUstream hStream, unsigned int* flags )
cuStreamGetId ( CUstream hStream, unsigned long long* streamId )
cuStreamGetPriority ( CUstream hStream, int* priority )
CUresult cuStreamSetAttribute ( CUstream hStream, CUstreamAttrID attr, const CUstreamAttrValue* value )

*/

/*
    Essential stream APIs. Creation returns a slot after the scheduler creates
    the inner stream. Query includes pending host work. Synchronization waits
    for submission before waiting on the real stream from the client thread.
*/
// Creation and destruction run on the scheduler. CUDA owns GPU-side retirement.
static CUresult create_stream(CUstream* out, unsigned flags, int priority, bool prioritized) {
    static CUresult (CUDAAPI *create)(CUstream*, unsigned) =
        (CUresult (CUDAAPI *)(CUstream*, unsigned))memory_driver_symbol("cuStreamCreate");
    static CUresult (CUDAAPI *create_priority)(CUstream*, unsigned, int) =
        (CUresult (CUDAAPI *)(CUstream*, unsigned, int))memory_driver_symbol("cuStreamCreateWithPriority");
    int client = memory_client_idx();
    if (prioritized ? !create_priority : !create) return CUDA_ERROR_NOT_INITIALIZED;
    if (client < 0) return prioritized ? create_priority(out, flags, priority) : create(out, flags);
    if (!out) return CUDA_ERROR_INVALID_VALUE;
    return run_operation(client, nullptr, [=](CUstream) {
        uintptr_t id = 3;
        // Only the scheduler allocates or releases slots.
        while (id < slot_count && stream_slots[id].owner >= 0) ++id;
        if (id == slot_count) return CUDA_ERROR_OUT_OF_MEMORY;
        CUstream inner;
        CUresult result = prioritized ? create_priority(&inner, flags, priority) : create(&inner, flags);
        if (result == CUDA_SUCCESS) {
            pthread_mutex_lock(&slots_mutex);
            stream_slots[id].inner_stream = inner;
            stream_slots[id].owner = client;
            stream_slots[id].closing = false;
            *out = (CUstream)id;
            pthread_mutex_unlock(&slots_mutex);
        }
        return result;
    });
}

CUresult CUDAAPI cuStreamCreate(CUstream* out, unsigned flags) {
    return create_stream(out, flags, 0, false);
}

CUresult CUDAAPI cuStreamCreateWithPriority(CUstream* out, unsigned flags, int priority) {
    return create_stream(out, flags, priority, true);
}

static CUresult handle_cuStreamDestroy(CUstream stream, bool old_abi) {
    static CUresult (CUDAAPI *modern)(CUstream) =
        (CUresult (CUDAAPI *)(CUstream))memory_driver_symbol("cuStreamDestroy_v2");
    static CUresult (CUDAAPI *legacy)(CUstream) =
        (CUresult (CUDAAPI *)(CUstream))memory_driver_symbol("cuStreamDestroy");
    auto destroy = old_abi ? legacy : modern;
    uintptr_t id = (uintptr_t)stream;
    int client = memory_client_idx();
    if (!destroy) return CUDA_ERROR_NOT_INITIALIZED;
    if (client < 0 || id < 3 || id >= slot_count) return destroy(stream);

    // Close admissions and append the destroy after all previously accepted work.
    pthread_mutex_lock(&slots_mutex);
    stream_target target;
    CUresult result = find_target(client, stream, target);
    if (result != CUDA_SUCCESS) {
        pthread_mutex_unlock(&slots_mutex);
        return result;
    }
    target.slot->closing = true;
    driver_operation op = {[=](CUstream) {
        CUresult status = destroy(target.stream);
        pthread_mutex_lock(&slots_mutex);
        if (status == CUDA_SUCCESS) {
            target.slot->inner_stream = nullptr;
            target.slot->owner = -1;
        }
        target.slot->closing = false;
        pthread_mutex_unlock(&slots_mutex);
        return status;
    }, CUDA_SUCCESS};
    record_data data;
    data.operation = &op;
    pthread_mutex_lock(default_queue_mutex[target.owner]);
    std::promise<void> done;
    default_queue[target.owner]->push({RECORD_OPERATION, data, nullptr, &done});
    pthread_mutex_unlock(default_queue_mutex[target.owner]);
    pthread_mutex_unlock(&slots_mutex);
    done.get_future().wait();
    return op.result;
}

CUresult CUDAAPI cuStreamDestroy(CUstream stream) {
    return handle_cuStreamDestroy(stream, false);
}

CUresult CUDAAPI cuStreamDestroy_legacy(CUstream) asm("cuStreamDestroy");
CUresult CUDAAPI cuStreamDestroy_legacy(CUstream stream) {
    return handle_cuStreamDestroy(stream, true);
}


/*
    Event management APIs.

*/
/*
Deferred Event APIs. Later.

CUresult cuEventElapsedTime ( float* pMilliseconds, CUevent hStart, CUevent hEnd )
CUresult cuEventElapsedTime_v2 ( float* pMilliseconds, CUevent hStart, CUevent hEnd )
*/

/*
    Essential event APIs. A record or wait returns after driver submission.
    CUDA therefore retains the captured generation across later re-records.
*/ 

static const uintptr_t first_event = slot_count;
static CUresult event_handle(CUevent event, CUevent& inner) {
    uintptr_t id = (uintptr_t)event;
    if (id < first_event || id >= first_event + slot_count) {
        inner = event;
        return CUDA_SUCCESS;
    }
    pthread_mutex_lock(&slots_mutex);
    inner = event_slots[id - first_event];
    pthread_mutex_unlock(&slots_mutex);
    return inner ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuEventCreate(CUevent* out, unsigned flags) {
    static CUresult (CUDAAPI *create)(CUevent*, unsigned) =
        (CUresult (CUDAAPI *)(CUevent*, unsigned))memory_driver_symbol("cuEventCreate");
    int client = memory_client_idx();
    if (!create) return CUDA_ERROR_NOT_INITIALIZED;
    if (client < 0) return create(out, flags);
    if (!out) return CUDA_ERROR_INVALID_VALUE;
    return run_operation(client, nullptr, [=](CUstream) {
        uintptr_t id = 0;
        while (id < slot_count && event_slots[id]) ++id;
        if (id == slot_count) return CUDA_ERROR_OUT_OF_MEMORY;
        CUevent inner;
        CUresult result = create(&inner, flags);
        if (result == CUDA_SUCCESS) {
            pthread_mutex_lock(&slots_mutex);
            event_slots[id] = inner;
            *out = (CUevent)(first_event + id);
            pthread_mutex_unlock(&slots_mutex);
        }
        return result;
    });
}

static CUresult handle_cuEventDestroy(CUevent event, bool old_abi) {
    static CUresult (CUDAAPI *modern)(CUevent) =
        (CUresult (CUDAAPI *)(CUevent))memory_driver_symbol("cuEventDestroy_v2");
    static CUresult (CUDAAPI *legacy)(CUevent) =
        (CUresult (CUDAAPI *)(CUevent))memory_driver_symbol("cuEventDestroy");
    auto destroy = old_abi ? legacy : modern;
    int client = memory_client_idx();
    if (!destroy) return CUDA_ERROR_NOT_INITIALIZED;
    if (client < 0) return destroy(event);
    return run_operation(client, nullptr, [=](CUstream) {
        CUevent inner;
        CUresult status = event_handle(event, inner);
        if (status != CUDA_SUCCESS) return status;
        status = destroy(inner);
        if (status == CUDA_SUCCESS && inner != event) {
            pthread_mutex_lock(&slots_mutex);
            event_slots[(uintptr_t)event - first_event] = nullptr;
            pthread_mutex_unlock(&slots_mutex);
        }
        return status;
    });
}

CUresult CUDAAPI cuEventDestroy(CUevent event) {
    return handle_cuEventDestroy(event, false);
}

CUresult CUDAAPI cuEventDestroy_legacy(CUevent) asm("cuEventDestroy");
CUresult CUDAAPI cuEventDestroy_legacy(CUevent event) {
    return handle_cuEventDestroy(event, true);
}


static CUresult handle_cuStreamQuery(CUstream stream, bool per_thread) {
    static CUresult (CUDAAPI *legacy)(CUstream) =
        (CUresult (CUDAAPI *)(CUstream))memory_driver_symbol("cuStreamQuery");
    static CUresult (CUDAAPI *ptsz)(CUstream) =
        (CUresult (CUDAAPI *)(CUstream))memory_driver_symbol("cuStreamQuery_ptsz");
    auto call = per_thread ? ptsz : legacy;
    if (!call) return CUDA_ERROR_NOT_INITIALIZED;
    int client = memory_client_idx();
    if (client < 0) return call(stream);
    if (per_thread && !stream) stream = CU_STREAM_PER_THREAD;
    if (stream == CU_STREAM_LEGACY) stream = nullptr;
    pthread_mutex_lock(&slots_mutex);
    stream_target target;
    CUresult status = find_target(client, stream, target);
    bool pending = false;
    if (status == CUDA_SUCCESS) {
        pthread_mutex_lock(default_queue_mutex[target.owner]);
        if (target.slot) pending = !target.slot->work_queue.empty();
        else {
            auto queued = *default_queue[target.owner];
            while (!queued.empty() && !pending) {
                const auto& record = queued.front();
                pending = record.type != RECORD_STREAM_ENTRY && record.requested_stream == stream;
                queued.pop();
            }
        }
        pthread_mutex_unlock(default_queue_mutex[target.owner]);
    }
    pthread_mutex_unlock(&slots_mutex);
    if (status != CUDA_SUCCESS) return status;
    if (pending) return CUDA_ERROR_NOT_READY;
    return call(stream == CU_STREAM_PER_THREAD ? client_ptds[client] : target.stream);
}

CUresult CUDAAPI cuStreamQuery(CUstream stream) {
    return handle_cuStreamQuery(stream, false);
}

CUresult CUDAAPI cuStreamQuery_ptsz(CUstream stream) {
    return handle_cuStreamQuery(stream, true);
}

static CUresult handle_cuStreamSynchronize(CUstream stream, bool per_thread) {
    static CUresult (CUDAAPI *legacy)(CUstream) =
        (CUresult (CUDAAPI *)(CUstream))memory_driver_symbol("cuStreamSynchronize");
    static CUresult (CUDAAPI *ptsz)(CUstream) =
        (CUresult (CUDAAPI *)(CUstream))memory_driver_symbol("cuStreamSynchronize_ptsz");
    auto call = per_thread ? ptsz : legacy;
    if (!call) return CUDA_ERROR_NOT_INITIALIZED;
    int client = memory_client_idx();
    if (client < 0) return call(stream);
    if (per_thread && !stream) stream = CU_STREAM_PER_THREAD;
    CUstream inner;
    CUresult status = run_operation(client, stream, [&](CUstream submitted) {
        inner = submitted;
        return CUDA_SUCCESS;
    });
    return status == CUDA_SUCCESS ? call(inner) : status;
}

CUresult CUDAAPI cuStreamSynchronize(CUstream stream) {
    return handle_cuStreamSynchronize(stream, false);
}

CUresult CUDAAPI cuStreamSynchronize_ptsz(CUstream stream) {
    return handle_cuStreamSynchronize(stream, true);
}

static CUresult handle_cuStreamWaitEvent(CUstream stream, CUevent event, unsigned flags, bool per_thread) {
    static CUresult (CUDAAPI *legacy)(CUstream, CUevent, unsigned) =
        (CUresult (CUDAAPI *)(CUstream, CUevent, unsigned))memory_driver_symbol("cuStreamWaitEvent");
    static CUresult (CUDAAPI *ptsz)(CUstream, CUevent, unsigned) =
        (CUresult (CUDAAPI *)(CUstream, CUevent, unsigned))memory_driver_symbol("cuStreamWaitEvent_ptsz");
    auto call = per_thread ? ptsz : legacy;
    if (!call) return CUDA_ERROR_NOT_INITIALIZED;
    int client = memory_client_idx();
    if (client < 0) return call(stream, event, flags);
    if (per_thread && !stream) stream = CU_STREAM_PER_THREAD;
    return run_operation(client, stream, [=](CUstream submitted) {
        CUevent inner;
        CUresult status = event_handle(event, inner);
        return status == CUDA_SUCCESS ? call(submitted, inner, flags) : status;
    });
}

CUresult CUDAAPI cuStreamWaitEvent(CUstream stream, CUevent event, unsigned flags) {
    return handle_cuStreamWaitEvent(stream, event, flags, false);
}

CUresult CUDAAPI cuStreamWaitEvent_ptsz(CUstream stream, CUevent event, unsigned flags) {
    return handle_cuStreamWaitEvent(stream, event, flags, true);
}

static CUresult handle_cuEventRecord(CUevent event, CUstream stream, bool per_thread) {
    static CUresult (CUDAAPI *legacy)(CUevent, CUstream) =
        (CUresult (CUDAAPI *)(CUevent, CUstream))memory_driver_symbol("cuEventRecord");
    static CUresult (CUDAAPI *ptsz)(CUevent, CUstream) =
        (CUresult (CUDAAPI *)(CUevent, CUstream))memory_driver_symbol("cuEventRecord_ptsz");
    auto call = per_thread ? ptsz : legacy;
    if (!call) return CUDA_ERROR_NOT_INITIALIZED;
    int client = memory_client_idx();
    if (client < 0) return call(event, stream);
    if (per_thread && !stream) stream = CU_STREAM_PER_THREAD;
    return run_operation(client, stream, [=](CUstream submitted) {
        CUevent inner;
        CUresult status = event_handle(event, inner);
        return status == CUDA_SUCCESS ? call(inner, submitted) : status;
    });
}

CUresult CUDAAPI cuEventRecord(CUevent event, CUstream stream) {
    return handle_cuEventRecord(event, stream, false);
}

CUresult CUDAAPI cuEventRecord_ptsz(CUevent event, CUstream stream) {
    return handle_cuEventRecord(event, stream, true);
}

static CUresult handle_cuEventRecordWithFlags(CUevent event, CUstream stream, unsigned flags, bool per_thread) {
    static CUresult (CUDAAPI *legacy)(CUevent, CUstream, unsigned) =
        (CUresult (CUDAAPI *)(CUevent, CUstream, unsigned))memory_driver_symbol("cuEventRecordWithFlags");
    static CUresult (CUDAAPI *ptsz)(CUevent, CUstream, unsigned) =
        (CUresult (CUDAAPI *)(CUevent, CUstream, unsigned))memory_driver_symbol("cuEventRecordWithFlags_ptsz");
    auto call = per_thread ? ptsz : legacy;
    if (!call) return CUDA_ERROR_NOT_INITIALIZED;
    int client = memory_client_idx();
    if (client < 0) return call(event, stream, flags);
    if (per_thread && !stream) stream = CU_STREAM_PER_THREAD;
    return run_operation(client, stream, [=](CUstream submitted) {
        CUevent inner;
        CUresult status = event_handle(event, inner);
        return status == CUDA_SUCCESS ? call(inner, submitted, flags) : status;
    });
}

CUresult CUDAAPI cuEventRecordWithFlags(CUevent event, CUstream stream, unsigned flags) {
    return handle_cuEventRecordWithFlags(event, stream, flags, false);
}

CUresult CUDAAPI cuEventRecordWithFlags_ptsz(CUevent event, CUstream stream, unsigned flags) {
    return handle_cuEventRecordWithFlags(event, stream, flags, true);
}

CUresult CUDAAPI cuEventQuery(CUevent event) {
    static CUresult (CUDAAPI *call)(CUevent) =
        (CUresult (CUDAAPI *)(CUevent))memory_driver_symbol("cuEventQuery");
    if (!call) return CUDA_ERROR_NOT_INITIALIZED;
    int client = memory_client_idx();
    if (client < 0) return call(event);
    CUevent inner;
    CUresult result = event_handle(event, inner);
    return result == CUDA_SUCCESS ? call(inner) : result;
}

CUresult CUDAAPI cuEventSynchronize(CUevent event) {
    static CUresult (CUDAAPI *call)(CUevent) =
        (CUresult (CUDAAPI *)(CUevent))memory_driver_symbol("cuEventSynchronize");
    if (!call) return CUDA_ERROR_NOT_INITIALIZED;
    int client = memory_client_idx();
    if (client < 0) return call(event);
    CUevent inner;
    CUresult result = event_handle(event, inner);
    return result == CUDA_SUCCESS ? call(inner) : result;
}

/*
	cuGetProcAddress is ACTUALLY where we redirect driver APIs.
	for convenience(and maybe existing just name mangling way of linking), we set the exact same name for driver API hooks,
	but this is where the hook actaully proceed.
*/

CUresult CUDAAPI my_cuGetProcAddress(const char*, void**, int, cuuint64_t);
CUresult CUDAAPI my_cuGetProcAddress_v2(const char*, void**, int, cuuint64_t,
                                        CUdriverProcAddressQueryResult*);

enum LookupPath { ProcV1 = 1, ProcV2 = 2, Dlsym = 4 };

struct HookEntry {
    const char* query_name;
    const char* export_name;
    void* hook;
    unsigned paths;
};

static const unsigned both_proc = ProcV1 | ProcV2;
static const unsigned all_paths = both_proc | Dlsym;

// CUDA can resolve one query name to different exported ABIs or stream variants.
static const HookEntry driver_hooks[] = {
    {"cuStreamCreate", "cuStreamCreate", (void*)cuStreamCreate, all_paths},
    {"cuStreamCreateWithPriority", "cuStreamCreateWithPriority", (void*)cuStreamCreateWithPriority, all_paths},
    {"cuStreamDestroy", "cuStreamDestroy", (void*)cuStreamDestroy_legacy, all_paths},
    {"cuStreamDestroy", "cuStreamDestroy_v2", (void*)cuStreamDestroy_v2, all_paths},
    {"cuStreamQuery", "cuStreamQuery", (void*)cuStreamQuery, all_paths},
    {"cuStreamQuery", "cuStreamQuery_ptsz", (void*)cuStreamQuery_ptsz, all_paths},
    {"cuStreamSynchronize", "cuStreamSynchronize", (void*)cuStreamSynchronize, all_paths},
    {"cuStreamSynchronize", "cuStreamSynchronize_ptsz", (void*)cuStreamSynchronize_ptsz, all_paths},
    {"cuStreamWaitEvent", "cuStreamWaitEvent", (void*)cuStreamWaitEvent, all_paths},
    {"cuStreamWaitEvent", "cuStreamWaitEvent_ptsz", (void*)cuStreamWaitEvent_ptsz, all_paths},
    {"cuEventCreate", "cuEventCreate", (void*)cuEventCreate, all_paths},
    {"cuEventDestroy", "cuEventDestroy", (void*)cuEventDestroy_legacy, all_paths},
    {"cuEventDestroy", "cuEventDestroy_v2", (void*)cuEventDestroy_v2, all_paths},
    {"cuEventQuery", "cuEventQuery", (void*)cuEventQuery, all_paths},
    {"cuEventRecord", "cuEventRecord", (void*)cuEventRecord, all_paths},
    {"cuEventRecord", "cuEventRecord_ptsz", (void*)cuEventRecord_ptsz, all_paths},
    {"cuEventRecordWithFlags", "cuEventRecordWithFlags", (void*)cuEventRecordWithFlags, all_paths},
    {"cuEventRecordWithFlags", "cuEventRecordWithFlags_ptsz", (void*)cuEventRecordWithFlags_ptsz, all_paths},
    {"cuEventSynchronize", "cuEventSynchronize", (void*)cuEventSynchronize, all_paths},
    {"cuMemAlloc", "cuMemAlloc_v2", (void*)cuMemAlloc, all_paths},
    {"cuMemAllocHost", "cuMemAllocHost_v2", (void*)cuMemAllocHost, all_paths},
    {"cuMemHostAlloc", "cuMemHostAlloc", (void*)cuMemHostAlloc, all_paths},
    {"cuMemFree", "cuMemFree_v2", (void*)cuMemFree, all_paths},
    {"cuMemFreeHost", "cuMemFreeHost", (void*)cuMemFreeHost, all_paths},
    {"cuLibraryLoadData", "cuLibraryLoadData", (void*)cuLibraryLoadData, both_proc},
    {"cuLibraryGetModule", "cuLibraryGetModule", (void*)cuLibraryGetModule, both_proc},
    {"cuLibraryUnload", "cuLibraryUnload", (void*)cuLibraryUnload, all_paths},
    {"cuLaunchKernel", "cuLaunchKernel", (void*)cuLaunchKernel, all_paths},
    {"cuLaunchKernel", "cuLaunchKernel_ptsz", (void*)cuLaunchKernel_ptsz, all_paths},
    {"cuLaunchKernelEx", "cuLaunchKernelEx", (void*)cuLaunchKernelEx, all_paths},
    {"cuLaunchKernelEx", "cuLaunchKernelEx_ptsz", (void*)cuLaunchKernelEx_ptsz, all_paths},
    {"cuGraphLaunch", "cuGraphLaunch", (void*)cuGraphLaunch, ProcV1},
    {"cuLaunchCooperativeKernel", "cuLaunchCooperativeKernel", (void*)cuLaunchCooperativeKernel, ProcV1},
    {"cuGetProcAddress", "cuGetProcAddress", (void*)my_cuGetProcAddress, ProcV2 | Dlsym},
    {"cuGetProcAddress", "cuGetProcAddress_v2", (void*)my_cuGetProcAddress_v2, ProcV2 | Dlsym},
};

static void* select_driver_hook(LookupPath path, const char* symbol, void* resolved) {
    if (!resolved || !symbol) return resolved;
    for (const HookEntry& entry : driver_hooks) {
        if (!(entry.paths & path)) continue;
        if (strcmp(symbol, entry.export_name) != 0 &&
            (path == Dlsym || strcmp(symbol, entry.query_name) != 0)) continue;
        if (resolved == memory_driver_symbol(entry.export_name)) {
            fprintf(stderr, "[HOOK] %s -> %s hook\n", symbol, entry.export_name);
            return entry.hook;
        }
    }
    return resolved;
}

CUresult CUDAAPI my_cuGetProcAddress(const char* symbol, void** pfn, int version, cuuint64_t flags) {
    static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t) =
        (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t))memory_driver_symbol("cuGetProcAddress");
    if (!resolve) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult result = resolve(symbol, pfn, version, flags);
    if (result == CUDA_SUCCESS && pfn) *pfn = select_driver_hook(ProcV1, symbol, *pfn);
    return result;
}

CUresult CUDAAPI my_cuGetProcAddress_v2(const char* symbol, void** pfn, int version, cuuint64_t flags,
                                        CUdriverProcAddressQueryResult* symbolStatus) {
    static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*) =
        (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*))
            memory_driver_symbol("cuGetProcAddress_v2");
    if (!resolve) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult result = resolve(symbol, pfn, version, flags, symbolStatus);
    if (result == CUDA_SUCCESS && pfn) *pfn = select_driver_hook(ProcV2, symbol, *pfn);
    return result;
}

void* dlsym(void* handle, const char* symbol) {
    void* resolved = real_dlsym(handle, symbol);
    // cudaLaunchKernel belongs to libcudart, outside the driver table.
    if (resolved && strcmp(symbol, "cudaLaunchKernel") == 0) {
        void* runtime = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
        if (runtime) {
            bool matches = resolved == real_dlsym(runtime, symbol);
            dlclose(runtime);
            if (matches) return (void*)(PFN_cudaLaunchKernel)&::cudaLaunchKernel;
        }
    }
    return select_driver_hook(Dlsym, symbol, resolved);
}

}
