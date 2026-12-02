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
	* NO HOOK * Stream & Event Management: 	Currently, we ignore the stream and put everything to our stream,
											However, when events and syncrhonizations are involved, we need to hook events.
											Will be implemented later after all basic operations are done.
	
	Cooperative Launch: 					Later.

	Graph Management:						Later.

	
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
#include <pthread.h>
#include <assert.h>
#include <string.h>

#include "hooking.h"

/* Just error handling of c++ name mangling. */
typedef cudaError_t (*PFN_cudaLaunchKernel)(
    const void*, dim3, dim3, void**, size_t, cudaStream_t
);

using namespace std;

/* switch variable for no-hook launches(for initial launches) */
bool no_hook = true;

pthread_t* thread_ids;

/* 
	Work queue, which corresponds to the 'stream'.
    Each time the client creates a stream, a work queue is newly created.
    Non-stream operations go to the default queue.
*/
queue<queue_record>** work_queue;
pthread_mutex_t** work_queue_mutex;


/*
	Real instances of cuda APIs.
*/
cudaError_t (*real_cudaMemset)(void* devPtr, int value, size_t count) = NULL;
cudaError_t (*real_cudaMemsetAsync)(void* devPtr, int value, size_t count, cudaStream_t stream) = NULL;
cudaError_t (*real_cudaMemcpy)(void* dst, const void* src, size_t count, cudaMemcpyKind kind) = NULL;
cudaError_t (*real_cudaMemcpyAsync)(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) = NULL;

cudaError_t (*real_cudaLaunchKernel)(const void*, dim3, dim3, void**, size_t, cudaStream_t) = NULL;
CUresult (*real_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**) = NULL;
CUresult (*real_cuLaunchKernelEx)(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) = NULL;
CUresult (*real_cuLaunchKernel_ptsz)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**) = NULL;
CUresult (*real_cuLaunchKernelEx_ptsz)(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) = NULL;
CUresult (*real_cuGraphLaunch)(CUgraphExec hGraphExec, CUstream hStream) = NULL;
CUresult (*real_cuLaunchCooperativeKernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**) = NULL;

/*
	Main cuda address resolving API.
*/
typedef CUresult (*cuGetProcAddress_t)(const char*, void**, int, unsigned int, void*);
cuGetProcAddress_t real_cuGetProcAddress = NULL;
cuGetProcAddress_t real_cuGetProcAddress_v2 = NULL;


/*
    APIs that need *context synchronization*.
    running of these API blocks every kernel launch, and they need to wait until all works are completed.
    it's never invoked before one cycle of kernel: kernel-metadata insert-metadata check is finished.
*/
CUresult (*real_cuLibraryGetModule)(CUmodule*, CUlibrary) = NULL;
CUresult (*real_cuLibraryLoadData)(CUlibrary*, const void*, CUjit_option*, void**, unsigned int, CUlibraryOption*, void**, unsigned int) = NULL;
CUresult (*real_cuLibraryUnload)(CUlibrary) = NULL;

/*
	Real instance of dlsym().
*/
void* (*real_dlsym)(void*, const char*) = NULL;
void* cu_handle = NULL;


/*
	variable for identifying if current launch is from cudaLaunchKernel(), or separate mechanism
*/
bool cudaLaunchKernel_launched[THREAD_NUM];

/*
    variable of wrapper_handle to be used here...?
*/
CUfunction wrapper_handle_hook;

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
    static void* (*loader)(void*, const char*) =
        (void* (*)(void*, const char*))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    static void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    return loader && driver ? loader(driver, symbol) : NULL;
}

static int memory_client_idx() {
    // Startup, scheduler and unregistered threads must not self-enqueue.
    if (no_hook || !thread_ids || !work_queue || !work_queue_mutex) return -1;
    for (int i = 0; i < THREAD_NUM; ++i)
        if (pthread_equal(pthread_self(), thread_ids[i])) return i;
    return -1;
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

    pthread_mutex_lock(work_queue_mutex[idx]);
    work_queue[idx]->push(new_qrecord);
    pthread_mutex_unlock(work_queue_mutex[idx]);

    block(idx, work_queue_mutex, work_queue);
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

    pthread_mutex_lock(work_queue_mutex[idx]);
    work_queue[idx]->push(new_qrecord);
    pthread_mutex_unlock(work_queue_mutex[idx]);

    block(idx, work_queue_mutex, work_queue);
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

    pthread_mutex_lock(work_queue_mutex[idx]);
    work_queue[idx]->push(new_qrecord);
    pthread_mutex_unlock(work_queue_mutex[idx]);

    block(idx, work_queue_mutex, work_queue);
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

    pthread_mutex_lock(work_queue_mutex[idx]);
    work_queue[idx]->push(new_qrecord);
    pthread_mutex_unlock(work_queue_mutex[idx]);

    block(idx, work_queue_mutex, work_queue);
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

    pthread_mutex_lock(work_queue_mutex[idx]);
    work_queue[idx]->push(new_qrecord);
    pthread_mutex_unlock(work_queue_mutex[idx]);

    block(idx, work_queue_mutex, work_queue);
    return status;
}


/*
	*exact* behavior of cudaDeviceSynchronize() need to be inspected.

	For now, it creates a cudaevent, attaches in work_queue.
	and wait until it gets scheduled and eventually finished.
*/
cudaError_t cudaDeviceSynchronize(void) {
	
	cudaEvent_t event;
	cudaEventCreate(&event);
	int idx = get_idx();

	record_cudaEvent new_record;
	new_record = {event};
	union record_data new_record_data;
	new_record_data.r_cudaEvent = new_record;
	queue_record new_qrecord = {RECORD_CUDAEVENT, new_record_data};

	pthread_mutex_lock(work_queue_mutex[idx]);
	work_queue[idx]->push(new_qrecord);
	pthread_mutex_unlock(work_queue_mutex[idx]);
	
	block(idx, work_queue_mutex, work_queue);
	cudaEventSynchronize(event);

	cudaEventDestroy(event);
	return cudaSuccess;
}

/*
	** Kernel-like APIs **
	Hook for cuLaunchKernel, ... etc
	They are mainly modifying GPU conternts in allocated memory.
	Kernel Queue will handle this.
*/

cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {
	if (real_cudaLaunchKernel == NULL) {
        real_cudaLaunchKernel = (cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t))real_dlsym(RTLD_NEXT, "cudaLaunchKernel");
        if(real_cudaLaunchKernel == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cudaLaunchKernel == NULL\n");
        }
    }
	if(no_hook) {
		return real_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
	}
	int idx = memory_client_idx();
    if(idx == -1) {
        return real_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
    }
	// fprintf(stderr, "[cudaHook] caught call from %d!\n", idx);
	cudaLaunchKernel_launched[idx] = true;
    // pthread_mutex_lock(context_sync_mutex_thr);
	cudaError_t err = real_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
    // pthread_mutex_unlock(context_sync_mutex_thr);
	cudaLaunchKernel_launched[idx] = false;
	// fprintf(stderr, "[cudaHook] block-start from %d!\n", idx);
	block(idx, work_queue_mutex, work_queue);
	// fprintf(stderr, "[cudaHook] block-end from %d!\n", idx);
	
	return err;
}

CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, 
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ, 
                        unsigned int sharedMemBytes, CUstream hStream, void** kernelParams, void** extra) {
    if (real_cuLaunchKernel == NULL) {
        if(cu_handle == NULL) cu_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        real_cuLaunchKernel = (CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**))real_dlsym(cu_handle, "cuLaunchKernel");
        if(real_cuLaunchKernel == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cuLaunchKernel == NULL\n");
        }
        if(real_cuLaunchKernel == cuLaunchKernel) {
            fprintf(stderr, "FATAL ERROR: real_cuLaunchKernel == cuLaunchKernel\n");
        }
    }

	if(no_hook) {
		// immediately run the kernel.
		fprintf(stderr, "[cuHook] no-hook launch of %p\n", f);
		return real_cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra);
	}

	int idx = memory_client_idx();
    if(idx == -1) {
        // fprintf(stderr, "Warning: launch from non-client, maybe scheduler?\n");
        return real_cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra);
    }
	fprintf(stderr, "[cuHook] caught call from %d!\n", idx);

	// inspect kernel size and setup atomization info.

	// Change: now we atomize it in block boundary always.
	// This is more logical.
	int total_grid_dim = gridDimX * gridDimY * gridDimZ;

	// atom_size is now defined as number of 'block'.
	// TODO: dynamically adjust atom_size.
	int atom_num = 8;
	int atom_size = (total_grid_dim % atom_num == 0) ? (total_grid_dim / atom_num) : (total_grid_dim / atom_num + 1);
	

	CUresult err = CUDA_SUCCESS;
	record_cuLaunchKernel new_record;
	
	assert(work_queue_mutex != NULL);
	assert(work_queue != NULL);

	new_record = {f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra, 0, atom_size};
	union record_data new_record_data;
	new_record_data.r_cuLaunchKernel = new_record;
	queue_record new_qrecord = {RECORD_CULAUNCHKERNEL, new_record_data};

	pthread_mutex_lock(work_queue_mutex[idx]);
	// Atomization.
	for(int i=0; i<atom_num; i++) {
        if(NO_WRAPPER == 1) {
            work_queue[idx]->push(new_qrecord);
            break;
        }
		work_queue[idx]->push(new_qrecord);
		new_qrecord.data.r_cuLaunchKernel.lidx += atom_size;
		new_qrecord.data.r_cuLaunchKernel.hidx += atom_size;
	}
	

	pthread_mutex_unlock(work_queue_mutex[idx]);
	
	if(!cudaLaunchKernel_launched[idx]) {
		fprintf(stderr, "[cuHook] block-start from %d!\n", idx);
		block(idx, work_queue_mutex, work_queue);
		fprintf(stderr, "[cuHook] block-end from %d!\n", idx);
	}

    return err;

}

CUresult cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
	if (real_cuLaunchKernelEx == NULL) {
        if(cu_handle == NULL) cu_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        real_cuLaunchKernelEx = (CUresult (*)(const CUlaunchConfig*, CUfunction, void**, void**))real_dlsym(cu_handle, "cuLaunchKernelEx");
        if(real_cuLaunchKernelEx == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cuLaunchKernelEx == NULL\n");
        }
        if(real_cuLaunchKernelEx == cuLaunchKernelEx) {
            fprintf(stderr, "FATAL ERROR: real_cuLaunchKernelEx == cuLaunchKernelEx\n");
        }
    }
    int idx = memory_client_idx();
    if(idx == -1) {
        // fprintf(stderr, "Warning: launch from non-client, maybe scheduler?\n");
        return real_cuLaunchKernelEx(config, f, kernelParams, extra);
    }
	fprintf(stderr, "[cuExHook] caught call from %d!\n", idx);

	int total_grid_dim = config->gridDimX * config->gridDimY * config->gridDimZ;

	// TODO: dynamically adjust atom_size.
	int atom_num = 8;
	int atom_size = (total_grid_dim % atom_num == 0) ? (total_grid_dim / atom_num) : (total_grid_dim / atom_num + 1);
	
    // TODO: check lifetime of attrs.
    CUlaunchConfig new_config = {
        config->gridDimX,
        config->gridDimY,
        config->gridDimZ,
        config->blockDimX,
        config->blockDimY,
        config->blockDimZ,
        config->sharedMemBytes,
        config->hStream,
        config->attrs,
        config->numAttrs,
    };
	CUresult err = CUDA_SUCCESS;
	record_cuLaunchKernelEx new_record;
	
	assert(work_queue_mutex != NULL);
	assert(work_queue != NULL);

	new_record = {new_config, f, kernelParams, extra, 0, atom_size};
	union record_data new_record_data;
	new_record_data.r_cuLaunchKernelEx = new_record;
	queue_record new_qrecord = {RECORD_CULAUNCHKERNELEX, new_record_data};


	pthread_mutex_lock(work_queue_mutex[idx]);
	// Atomization.
	for(int i=0; i<atom_num; i++) {
        if(NO_WRAPPER == 1) {
            work_queue[idx]->push(new_qrecord);
            break;
        }
		work_queue[idx]->push(new_qrecord);
		new_qrecord.data.r_cuLaunchKernelEx.lidx += atom_size;
		new_qrecord.data.r_cuLaunchKernelEx.hidx += atom_size;
	}
	

	pthread_mutex_unlock(work_queue_mutex[idx]);
	
	if(!cudaLaunchKernel_launched[idx]) {
		fprintf(stderr, "[cuExHook] block-start from %d!\n", idx);
		block(idx, work_queue_mutex, work_queue);
		fprintf(stderr, "[cuExHook] block-end from %d!\n", idx);
	}

    return err;

	
}

CUresult cuLaunchKernel_ptsz(CUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, 
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ, 
                        unsigned int sharedMemBytes, CUstream hStream, void** kernelParams, void** extra) {
	fprintf(stderr, "Warning: (non-implemented) cuLaunchKernel_ptsz is captured!\n");
	if (real_cuLaunchKernel_ptsz == NULL) {
        if(cu_handle == NULL) cu_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        real_cuLaunchKernel_ptsz = (CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**))real_dlsym(cu_handle, "cuLaunchKernel_ptsz");
        if(real_cuLaunchKernel_ptsz == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cuLaunchKernel_ptsz == NULL\n");
        }
        if(real_cuLaunchKernel_ptsz == cuLaunchKernel_ptsz) {
            fprintf(stderr, "FATAL ERROR: real_cuLaunchKernel_ptsz == cuLaunchKernel_ptsz\n");
        }
    }
	return real_cuLaunchKernel_ptsz(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra);

	
}

CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
	fprintf(stderr, "Warning: (non-implemented) cuLaunchKernelEx_ptsz is captured!\n");
	if (real_cuLaunchKernelEx_ptsz == NULL) {
        if(cu_handle == NULL) cu_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        real_cuLaunchKernelEx_ptsz = (CUresult (*)(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra))real_dlsym(cu_handle, "cuLaunchKernelEx_ptsz");
        if(real_cuLaunchKernelEx_ptsz == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cuLaunchKernelEx_ptsz == NULL\n");
        }
        if(real_cuLaunchKernelEx_ptsz == cuLaunchKernelEx_ptsz) {
            fprintf(stderr, "FATAL ERROR: real_cuLaunchKernelEx_ptsz == cuLaunchKernelEx_ptsz\n");
        }
    }
	return real_cuLaunchKernelEx_ptsz(config, f, kernelParams, extra);

}

CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
	fprintf(stderr, "Warning: (non-implemented) cuGraphLaunch is captured!\n");
	if (real_cuGraphLaunch == NULL) {
        if(cu_handle == NULL) cu_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        real_cuGraphLaunch = (CUresult (*)(CUgraphExec, CUstream))real_dlsym(cu_handle, "cuGraphLaunch");
        if(real_cuGraphLaunch == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cuGraphLaunch == NULL\n");
        }
        if(real_cuGraphLaunch == cuGraphLaunch) {
            fprintf(stderr, "FATAL ERROR: real_cuGraphLaunch == cuGraphLaunch\n");
        }
    }
	return real_cuGraphLaunch(hGraphExec, hStream);
	
}

CUresult cuLaunchCooperativeKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, 
                        		unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ, 
                        		unsigned int sharedMemBytes, CUstream hStream, void** kernelParams) {
	fprintf(stderr, "Warning: (non-implemented) cuLaunchCooperativeKernel is captured!\n");
	if (real_cuLaunchCooperativeKernel == NULL) {
        if(cu_handle == NULL) cu_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        real_cuLaunchCooperativeKernel = (CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**))real_dlsym(cu_handle, "cuLaunchCooperativeKernel");
        if(real_cuLaunchCooperativeKernel == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cuLaunchCooperativeKernel == NULL\n");
        }
        if(real_cuLaunchCooperativeKernel == cuLaunchCooperativeKernel) {
            fprintf(stderr, "FATAL ERROR: real_cuLaunchCooperativeKernel == cuLaunchCooperativeKernel\n");
        }
    }
	return real_cuLaunchCooperativeKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams);
}


/*
	Hook for cudaMemset, cudaMemsetAsync, ...
	cudaMemcpy DtoD, ...
	which internally calls a kernel silently.
	They *must* be launched with the scheduler, otherwise it will break libsmctrl logic!
	
*/
cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
	if (real_cudaMemset == NULL) {
        real_cudaMemset = (cudaError_t (*)(void*, int, size_t))real_dlsym(RTLD_NEXT, "cudaMemset");
        if(real_cudaMemset == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cudaMemset == NULL\n");
        }
    }
	int idx = get_idx();
	fprintf(stderr, "[cudaMemsetHook] hooked from %d!\n", idx);

	assert(work_queue_mutex != NULL);
	assert(work_queue != NULL);

	record_cudaMemset new_record;
	new_record = {devPtr, value, count};
	union record_data new_record_data;
	new_record_data.r_cudaMemset = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMSET, new_record_data};

	pthread_mutex_lock(work_queue_mutex[idx]);
	work_queue[idx]->push(new_qrecord);
	pthread_mutex_unlock(work_queue_mutex[idx]);
	
	fprintf(stderr, "[cudaMemsetHook] blocking from %d!\n", idx);
	block(idx, work_queue_mutex, work_queue);
	fprintf(stderr, "[cudaMemsetHook] unblocking from %d!\n", idx);

	return cudaSuccess;

}

cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) {
	if (real_cudaMemsetAsync == NULL) {
        real_cudaMemsetAsync = (cudaError_t (*)(void*, int, size_t, cudaStream_t))real_dlsym(RTLD_NEXT, "cudaMemsetAsync");
        if(real_cudaMemsetAsync == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cudaMemsetAsync == NULL\n");
        }
    }
	int idx = get_idx();
	fprintf(stderr, "[cudaMemsetAsyncHook] hooked from %d!\n", idx);

	assert(work_queue_mutex != NULL);
	assert(work_queue != NULL);

	record_cudaMemsetAsync new_record;
	new_record = {devPtr, value, count, stream};
	union record_data new_record_data;
	new_record_data.r_cudaMemsetAsync = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMSETASYNC, new_record_data};

	pthread_mutex_lock(work_queue_mutex[idx]);
	work_queue[idx]->push(new_qrecord);
	pthread_mutex_unlock(work_queue_mutex[idx]);
	
	// Async is not blocking 'at user level', so no block here.
	// but it's certainly blocking 'at OS level'.

	return cudaSuccess;
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
	if (real_cudaMemcpy == NULL) {
        real_cudaMemcpy = (cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind))real_dlsym(RTLD_NEXT, "cudaMemcpy");
        if(real_cudaMemcpy == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cudaMemcpy == NULL\n");
        }
    }
	int idx = get_idx();
	fprintf(stderr, "[cudaMemcpyHook] hooked from %d!\n", idx);

	assert(work_queue_mutex != NULL);
	assert(work_queue != NULL);

	record_cudaMemcpy new_record;
	new_record = {dst, src, count, kind};
	union record_data new_record_data;
	new_record_data.r_cudaMemcpy = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMCPY, new_record_data};

	pthread_mutex_lock(work_queue_mutex[idx]);
	work_queue[idx]->push(new_qrecord);
	pthread_mutex_unlock(work_queue_mutex[idx]);
	
	fprintf(stderr, "[cudaMemcpyHook] blocking from %d!\n", idx);
	block(idx, work_queue_mutex, work_queue);
	fprintf(stderr, "[cudaMemcpyHook] unblocking from %d!\n", idx);

	return cudaSuccess;

}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
	if (real_cudaMemcpyAsync == NULL) {
        real_cudaMemcpyAsync = (cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t))real_dlsym(RTLD_NEXT, "cudaMemcpyAsync");
        if(real_cudaMemcpyAsync == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cudaMemcpyAsync == NULL\n");
        }
    }
	int idx = get_idx();
	fprintf(stderr, "[cudaMemcpyAsyncHook] hooked from %d!\n", idx);

	assert(work_queue_mutex != NULL);
	assert(work_queue != NULL);

	record_cudaMemcpyAsync new_record;
	new_record = {dst, src, count, kind, stream};
	union record_data new_record_data;
	new_record_data.r_cudaMemcpyAsync = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMCPYASYNC, new_record_data};

	pthread_mutex_lock(work_queue_mutex[idx]);
	work_queue[idx]->push(new_qrecord);
	pthread_mutex_unlock(work_queue_mutex[idx]);
	
    fprintf(stderr, "[cudaMemcpyAsyncHook] blocking from %d!\n", idx);
	block(idx, work_queue_mutex, work_queue);
	fprintf(stderr, "[cudaMemcpyAsyncHook] unblocking from %d!\n", idx);

	return cudaSuccess;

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

    pthread_mutex_lock(work_queue_mutex[idx]);
    work_queue[idx]->push(record);
    pthread_mutex_unlock(work_queue_mutex[idx]);

    // The caller needs both the pointer and the allocation status before returning.
    block(idx, work_queue_mutex, work_queue);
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

    pthread_mutex_lock(work_queue_mutex[idx]);
    work_queue[idx]->push(record);
    pthread_mutex_unlock(work_queue_mutex[idx]);

    block(idx, work_queue_mutex, work_queue);
    return cudaSuccess;
}

/*
    Hooks for APIs that need context synchronizations.
*/
CUresult cuLibraryGetModule(CUmodule* pMod, CUlibrary library) {
    if(real_cuLibraryGetModule == NULL) {
        real_cuLibraryGetModule = (CUresult (*)(CUmodule*, CUlibrary))real_dlsym(RTLD_NEXT, "cuLibraryGetModule");
        if(real_cuLibraryGetModule == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cuLibraryGetModule == NULL\n");
        }
    }
    if(no_hook) {
        return real_cuLibraryGetModule(pMod, library);
    }
    // Wait until whole cuLaunchKernel -> metadata insert -> metadata check is finished.
    pthread_mutex_lock(context_sync_mutex_thr);
    CUresult result = real_cuLibraryGetModule(pMod, library);
    pthread_mutex_unlock(context_sync_mutex_thr);
    return result;
}

CUresult cuLibraryLoadData(CUlibrary* library, const void* code, CUjit_option* jitOptions, void** jitOptionsValues, unsigned int  numJitOptions, CUlibraryOption* libraryOptions, void** libraryOptionValues, unsigned int  numLibraryOptions) {
    if(real_cuLibraryLoadData == NULL) {
        real_cuLibraryLoadData = (CUresult (*)(CUlibrary*, const void*, CUjit_option*, void**, unsigned int, CUlibraryOption*, void**, unsigned int))real_dlsym(RTLD_NEXT, "cuLibraryLoadData");
        if(real_cuLibraryLoadData == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cuLibraryLoadData == NULL\n");
        }
    }
    if(no_hook) {
        return real_cuLibraryLoadData(library, code, jitOptions, jitOptionsValues, numJitOptions, libraryOptions, libraryOptionValues, numLibraryOptions);
    }
    // Wait until whole cuLaunchKernel -> metadata insert -> metadata check is finished.
    pthread_mutex_lock(context_sync_mutex_thr);
    CUresult result = real_cuLibraryLoadData(library, code, jitOptions, jitOptionsValues, numJitOptions, libraryOptions, libraryOptionValues, numLibraryOptions);
    pthread_mutex_unlock(context_sync_mutex_thr);
    return result;
}

CUresult cuLibraryUnload(CUlibrary library) {
    if(real_cuLibraryUnload == NULL) {
        real_cuLibraryUnload = (CUresult (*)(CUlibrary))real_dlsym(RTLD_NEXT, "cuLibraryUnload");
        if(real_cuLibraryUnload == NULL) {
            fprintf(stderr, "FATAL ERROR: real_cuLibraryUnload == NULL\n");
        }
    }
    if(no_hook) {
        return real_cuLibraryUnload(library);
    }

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
CUresult cuStreamCreate(CUstream* phStream, unsigned int Flags) {

}

CUresult cuStreamCreateWithPriority(CUstream* phStream, unsigned int flags, int priority) {

}

CUresult cuStreamDestroy(CUstream hStream) {

}

CUresult cuStreamQuery(CUstream hStream) {

}

CUresult cuStreamSynchronize(CUstream hStream) {

}

CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {


}
*/

/*
    Event management APIs.

*/
/*
CUresult cuEventElapsedTime ( float* pMilliseconds, CUevent hStart, CUevent hEnd )
CUresult cuEventElapsedTime_v2 ( float* pMilliseconds, CUevent hStart, CUevent hEnd )
*/

/*
CUresult cuEventCreate(CUevent* phEvent, unsigned int  Flags) {

}

CUresult cuEventDestroy(CUevent hEvent) {

}

CUresult cuEventQuery(CUevent hEvent) {

}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {

}

CUresult cuEventRecordWithFlags(CUevent hEvent, CUstream hStream, unsigned int  flags) {


}

CUresult cuEventSynchronize(CUevent hEvent) {


}
*/

/*
	cuGetProcAddress is ACTUALLY where we redirect driver APIs.
	for convenience(and maybe existing just name mangling way of linking), we set the exact same name for driver API hooks,
	but this is where the hook actaully proceed.
*/

CUresult my_cuGetProcAddress(const char* symbol, void** pfn, int cudaVersion, unsigned int flags, void* symbolStatus) {

    if (symbol && (strcmp(symbol, "cuMemAlloc") == 0 || strcmp(symbol, "cuMemAlloc_v2") == 0)) {
        // Let the driver validate the lookup and select its ABI first.
        static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t) =
            (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t))
                memory_driver_symbol("cuGetProcAddress");
        if (resolve == NULL) return CUDA_ERROR_NOT_INITIALIZED;
        CUresult status = resolve(symbol, pfn, cudaVersion, flags);
        if (status == CUDA_SUCCESS && pfn && *pfn &&
            *pfn == memory_driver_symbol("cuMemAlloc_v2"))
            *pfn = (void*)cuMemAlloc;
        return status;
    }

    if (symbol && (strcmp(symbol, "cuMemAllocHost") == 0 || strcmp(symbol, "cuMemAllocHost_v2") == 0)) {
        // Let the driver validate the lookup and select its ABI first.
        static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t) =
            (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t))
                memory_driver_symbol("cuGetProcAddress");
        if (resolve == NULL) return CUDA_ERROR_NOT_INITIALIZED;
        CUresult status = resolve(symbol, pfn, cudaVersion, flags);
        if (status == CUDA_SUCCESS && pfn && *pfn &&
            *pfn == memory_driver_symbol("cuMemAllocHost_v2"))
            *pfn = (void*)cuMemAllocHost;
        return status;
    }

    if (symbol && (strcmp(symbol, "cuMemHostAlloc") == 0)) {
        // Let the driver validate the lookup and select its ABI first.
        static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t) =
            (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t))
                memory_driver_symbol("cuGetProcAddress");
        if (resolve == NULL) return CUDA_ERROR_NOT_INITIALIZED;
        CUresult status = resolve(symbol, pfn, cudaVersion, flags);
        if (status == CUDA_SUCCESS && pfn && *pfn &&
            *pfn == memory_driver_symbol("cuMemHostAlloc"))
            *pfn = (void*)cuMemHostAlloc;
        return status;
    }

    if (symbol && (strcmp(symbol, "cuMemFree") == 0 || strcmp(symbol, "cuMemFree_v2") == 0)) {
        // Let the driver validate the lookup and select its ABI first.
        static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t) =
            (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t))
                memory_driver_symbol("cuGetProcAddress");
        if (resolve == NULL) return CUDA_ERROR_NOT_INITIALIZED;
        CUresult status = resolve(symbol, pfn, cudaVersion, flags);
        if (status == CUDA_SUCCESS && pfn && *pfn &&
            *pfn == memory_driver_symbol("cuMemFree_v2"))
            *pfn = (void*)cuMemFree;
        return status;
    }

    if (symbol && (strcmp(symbol, "cuMemFreeHost") == 0)) {
        // Let the driver validate the lookup and select its ABI first.
        static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t) =
            (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t))
                memory_driver_symbol("cuGetProcAddress");
        if (resolve == NULL) return CUDA_ERROR_NOT_INITIALIZED;
        CUresult status = resolve(symbol, pfn, cudaVersion, flags);
        if (status == CUDA_SUCCESS && pfn && *pfn &&
            *pfn == memory_driver_symbol("cuMemFreeHost"))
            *pfn = (void*)cuMemFreeHost;
        return status;
    }
    // fprintf(stderr, "[HOOK v1] Inside cuGetProcAddress looking for: %s\n", symbol);

    if (symbol && strcmp(symbol, "cuLibraryLoadData") == 0) {
        fprintf(stderr, "[HOOK v2] Hijacking cuLibraryLoadData pointer assignment!\n");
        *pfn = (void*)cuLibraryLoadData;
        return CUDA_SUCCESS;
    }

    if (symbol && strcmp(symbol, "cuLibraryGetModule") == 0) {
        fprintf(stderr, "[HOOK v2] Hijacking cuLibraryGetModule pointer assignment!\n");
        *pfn = (void*)cuLibraryGetModule;
        return CUDA_SUCCESS;
    }

    if (symbol && strcmp(symbol, "cuLibraryUnload") == 0) {
        fprintf(stderr, "[HOOK v2] Hijacking cuLibraryUnload pointer assignment!\n");
        *pfn = (void*)cuLibraryUnload;
        return CUDA_SUCCESS;
    }

    if (symbol && strcmp(symbol, "cuLaunchKernel") == 0) {
        fprintf(stderr, "[HOOK v1] Hijacking cuLaunchKernel pointer assignment!\n");
        *pfn = (void*)cuLaunchKernel;
        return CUDA_SUCCESS;
    }

	if (symbol && strcmp(symbol, "cuLaunchKernelEx") == 0) {
        fprintf(stderr, "[HOOK v1] Hijacking cuLaunchKernelEx pointer assignment!\n");
        *pfn = (void*)cuLaunchKernelEx;
        return CUDA_SUCCESS;
    }

	if (symbol && strcmp(symbol, "cuGraphLaunch") == 0) {
        fprintf(stderr, "[HOOK v1] Hijacking cuGraphLaunch pointer assignment!\n");
        *pfn = (void*)cuGraphLaunch;
        return CUDA_SUCCESS;
    }

	if (symbol && strcmp(symbol, "cuLaunchKernel_ptsz") == 0) {
        fprintf(stderr, "[HOOK v1] Hijacking cuLaunchKernel_ptsz pointer assignment!\n");
        *pfn = (void*)cuLaunchKernel_ptsz;
        return CUDA_SUCCESS;
    }

	if (symbol && strcmp(symbol, "cuLaunchKernelEx_ptsz") == 0) {
        fprintf(stderr, "[HOOK v1] Hijacking cuLaunchKernelEx_ptsz pointer assignment!\n");
        *pfn = (void*)cuLaunchKernelEx_ptsz;
        return CUDA_SUCCESS;
    }

	if (symbol && strcmp(symbol, "cuLaunchCooperativeKernel") == 0) {
        fprintf(stderr, "[HOOK v1] Hijacking cuLaunchCooperativeKernel pointer assignment!\n");
        *pfn = (void*)cuLaunchCooperativeKernel;
        return CUDA_SUCCESS;
    }

    // Call the real cuGetProcAddress if it's anything else
    if (real_cuGetProcAddress == NULL) {
        if(cu_handle == NULL) cu_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        real_cuGetProcAddress = (cuGetProcAddress_t)dlvsym(RTLD_NEXT, "cuGetProcAddress", "RTLD_NEXT"); 
        if(!real_cuGetProcAddress) {
             real_cuGetProcAddress = (cuGetProcAddress_t)real_dlsym(cu_handle, "cuGetProcAddress");
        }
    }
    return real_cuGetProcAddress(symbol, pfn, cudaVersion, flags, symbolStatus);
}

CUresult my_cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion, unsigned int flags, void* symbolStatus) {

    if (symbol && (strcmp(symbol, "cuMemAlloc") == 0 || strcmp(symbol, "cuMemAlloc_v2") == 0)) {
        // Let the driver validate the lookup and select its ABI first.
        static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*) =
            (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*))
                memory_driver_symbol("cuGetProcAddress_v2");
        if (resolve == NULL) return CUDA_ERROR_NOT_INITIALIZED;
        CUresult status = resolve(symbol, pfn, cudaVersion, flags, (CUdriverProcAddressQueryResult*)symbolStatus);
        if (status == CUDA_SUCCESS && pfn && *pfn &&
            *pfn == memory_driver_symbol("cuMemAlloc_v2"))
            *pfn = (void*)cuMemAlloc;
        return status;
    }

    if (symbol && (strcmp(symbol, "cuMemAllocHost") == 0 || strcmp(symbol, "cuMemAllocHost_v2") == 0)) {
        // Let the driver validate the lookup and select its ABI first.
        static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*) =
            (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*))
                memory_driver_symbol("cuGetProcAddress_v2");
        if (resolve == NULL) return CUDA_ERROR_NOT_INITIALIZED;
        CUresult status = resolve(symbol, pfn, cudaVersion, flags, (CUdriverProcAddressQueryResult*)symbolStatus);
        if (status == CUDA_SUCCESS && pfn && *pfn &&
            *pfn == memory_driver_symbol("cuMemAllocHost_v2"))
            *pfn = (void*)cuMemAllocHost;
        return status;
    }

    if (symbol && (strcmp(symbol, "cuMemHostAlloc") == 0)) {
        // Let the driver validate the lookup and select its ABI first.
        static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*) =
            (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*))
                memory_driver_symbol("cuGetProcAddress_v2");
        if (resolve == NULL) return CUDA_ERROR_NOT_INITIALIZED;
        CUresult status = resolve(symbol, pfn, cudaVersion, flags, (CUdriverProcAddressQueryResult*)symbolStatus);
        if (status == CUDA_SUCCESS && pfn && *pfn &&
            *pfn == memory_driver_symbol("cuMemHostAlloc"))
            *pfn = (void*)cuMemHostAlloc;
        return status;
    }

    if (symbol && (strcmp(symbol, "cuMemFree") == 0 || strcmp(symbol, "cuMemFree_v2") == 0)) {
        // Let the driver validate the lookup and select its ABI first.
        static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*) =
            (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*))
                memory_driver_symbol("cuGetProcAddress_v2");
        if (resolve == NULL) return CUDA_ERROR_NOT_INITIALIZED;
        CUresult status = resolve(symbol, pfn, cudaVersion, flags, (CUdriverProcAddressQueryResult*)symbolStatus);
        if (status == CUDA_SUCCESS && pfn && *pfn &&
            *pfn == memory_driver_symbol("cuMemFree_v2"))
            *pfn = (void*)cuMemFree;
        return status;
    }

    if (symbol && (strcmp(symbol, "cuMemFreeHost") == 0)) {
        // Let the driver validate the lookup and select its ABI first.
        static CUresult (CUDAAPI *resolve)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*) =
            (CUresult (CUDAAPI *)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*))
                memory_driver_symbol("cuGetProcAddress_v2");
        if (resolve == NULL) return CUDA_ERROR_NOT_INITIALIZED;
        CUresult status = resolve(symbol, pfn, cudaVersion, flags, (CUdriverProcAddressQueryResult*)symbolStatus);
        if (status == CUDA_SUCCESS && pfn && *pfn &&
            *pfn == memory_driver_symbol("cuMemFreeHost"))
            *pfn = (void*)cuMemFreeHost;
        return status;
    }
    // fprintf(stderr, "[HOOK v2] Inside cuGetProcAddress_v2 looking for: %s\n", symbol);

    if (symbol && strcmp(symbol, "cuLibraryLoadData") == 0) {
        fprintf(stderr, "[HOOK v2] Hijacking cuLibraryLoadData pointer assignment!\n");
        *pfn = (void*)cuLibraryLoadData;
        return CUDA_SUCCESS;
    }

    if (symbol && strcmp(symbol, "cuLibraryGetModule") == 0) {
        fprintf(stderr, "[HOOK v2] Hijacking cuLibraryGetModule pointer assignment!\n");
        *pfn = (void*)cuLibraryGetModule;
        return CUDA_SUCCESS;
    }

    if (symbol && strcmp(symbol, "cuLibraryUnload") == 0) {
        fprintf(stderr, "[HOOK v2] Hijacking cuLibraryUnload pointer assignment!\n");
        *pfn = (void*)cuLibraryUnload;
        return CUDA_SUCCESS;
    }

    if (symbol && strcmp(symbol, "cuLaunchKernel") == 0) {
        fprintf(stderr, "[HOOK v2] Hijacking cuLaunchKernel pointer assignment!\n");
        *pfn = (void*)cuLaunchKernel;
        return CUDA_SUCCESS;
    }

    if (symbol && strcmp(symbol, "cuGetProcAddress") == 0) {
        fprintf(stderr, "[HOOK v2] Hijacking cuGetProcAddress pointer assignment!\n");
        *pfn = (void*)my_cuGetProcAddress;
        return CUDA_SUCCESS;
    }

    // Call the real cuGetProcAddress if it's anything else
    if (real_cuGetProcAddress_v2 == NULL) {
        if(cu_handle == NULL) {
            cu_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
            if(cu_handle == NULL) {
                // fprintf(stderr, "[HOOK v2] WARNING: cu_handle == NULL\n");
            }
        }
        real_cuGetProcAddress_v2 = (cuGetProcAddress_t)dlvsym(RTLD_NEXT, "cuGetProcAddress_v2", "RTLD_NEXT"); 
        if(!real_cuGetProcAddress_v2) {
             real_cuGetProcAddress_v2 = (cuGetProcAddress_t)real_dlsym(cu_handle, "cuGetProcAddress_v2");
        }
        if(real_cuGetProcAddress_v2 == NULL) {
            // fprintf(stderr, "[HOOK v2] WARNING: real_cuGetProcAddress_v2 == NULL\n");
        }
    }
    return real_cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, symbolStatus);
}

void* dlsym(void* handle, const char* symbol) {
    // fprintf(stderr, "[HOOK dlsym] dlsym intercepted call for %s.\n", symbol);
    // Bootstrap the real dlsym using dlvsym to avoid recursion
    if (real_dlsym == NULL) {
        real_dlsym = (void* (*)(void*, const char*))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
        if (real_dlsym == NULL) {
            real_dlsym = (void* (*)(void*, const char*))dlopen("libdl.so.2", RTLD_NOW); 
        }
    }


    if (symbol && strcmp(symbol, "cuMemAlloc_v2") == 0) {
        void* resolved = real_dlsym(handle, symbol);
        if (resolved && resolved == memory_driver_symbol("cuMemAlloc_v2"))
            return (void*)cuMemAlloc;
        return resolved;
    }

    if (symbol && strcmp(symbol, "cuMemAllocHost_v2") == 0) {
        void* resolved = real_dlsym(handle, symbol);
        if (resolved && resolved == memory_driver_symbol("cuMemAllocHost_v2"))
            return (void*)cuMemAllocHost;
        return resolved;
    }

    if (symbol && strcmp(symbol, "cuMemHostAlloc") == 0) {
        void* resolved = real_dlsym(handle, symbol);
        if (resolved && resolved == memory_driver_symbol("cuMemHostAlloc"))
            return (void*)cuMemHostAlloc;
        return resolved;
    }

    if (symbol && strcmp(symbol, "cuMemFree_v2") == 0) {
        void* resolved = real_dlsym(handle, symbol);
        if (resolved && resolved == memory_driver_symbol("cuMemFree_v2"))
            return (void*)cuMemFree;
        return resolved;
    }

    if (symbol && strcmp(symbol, "cuMemFreeHost") == 0) {
        void* resolved = real_dlsym(handle, symbol);
        if (resolved && resolved == memory_driver_symbol("cuMemFreeHost"))
            return (void*)cuMemFreeHost;
        return resolved;
    }

    // CRUCIAL: Intercept libcudart trying to look up cuGetProcAddress
    if (symbol && (strcmp(symbol, "cuGetProcAddress") == 0)) {
        fprintf(stderr, "[HOOK dlsym] dlsym intercepted call for %s! Returning our hook.\n", symbol);
        
        // Save the real function pointer from the requested handle before we fake the return
        real_cuGetProcAddress = (cuGetProcAddress_t)real_dlsym(handle, symbol);
        
        return (void*)my_cuGetProcAddress;
    }

    if (symbol && (strcmp(symbol, "cuGetProcAddress_v2") == 0)) {
        fprintf(stderr, "[HOOK dlsym] dlsym intercepted call for %s! Returning our hook.\n", symbol);
        
        // Save the real function pointer from the requested handle before we fake the return
        real_cuGetProcAddress_v2 = (cuGetProcAddress_t)real_dlsym(handle, symbol);
        
        return (void*)my_cuGetProcAddress_v2;
    }

	/* 
		cuLaunchKernel-style dlsym() is needed because cublas finds cuLaunchKernel() using dlsym().
	*/
	if (symbol && (strcmp(symbol, "cuLaunchKernel") == 0)) {
        fprintf(stderr, "[HOOK dlsym] dlsym intercepted call for %s! Returning our hook.\n", symbol);
        return (void*)cuLaunchKernel;
    }
	if (symbol && (strcmp(symbol, "cudaLaunchKernel") == 0)) {
        fprintf(stderr, "[HOOK dlsym] dlsym intercepted call for %s! Returning our hook.\n", symbol);
		PFN_cudaLaunchKernel target_func = &::cudaLaunchKernel; 
        return (void*)target_func;
    }

    /*
        cuDNN resolves cuLibraryUnload through dlsym()??
    */
    if (symbol && (strcmp(symbol, "cuLibraryUnload") == 0)) {
        fprintf(stderr, "[HOOK dlsym] dlsym intercepted call for %s! Returning our hook.\n", symbol);
        return (void*)cuLibraryUnload;
    }

    return real_dlsym(handle, symbol);
}

}
