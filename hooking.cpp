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
#include <list>
#include <map>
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
    Pointers for operation queue.
    real instance is defined at threading.cpp.
*/
operation_queue_t** operation_queue;

/*
    Pointers for default launch queue.
    real instance is defined at threading.cpp.
*/
launch_queue_t** default_queue;

/*
    Pointers for (supplementary) launch queue and its mutex.
    real instance is defined at threading.cpp.
*/
list<launch_queue_t*>** launch_queue;
extern "C" __attribute__((visibility("default"))) void* get_launch_queue_ptr() {
    return (void*)(&launch_queue);
}
pthread_mutex_t** launch_queue_mutex;

/*
	Pointers for event management tables and its mutexes.
    real instance is defined at threading.cpp.
*/
map<CUevent, event_status_t>* event_status_table;
extern "C" __attribute__((visibility("default"))) void* get_event_status_table_ptr() {
    return (void*)(&event_status_table);
}
map<CUevent, event_instance_t*>* event_instance_table;
extern "C" __attribute__((visibility("default"))) void* get_event_instance_table_ptr() {
    return (void*)(&event_instance_table);
}
pthread_mutex_t* event_status_table_mutex;
pthread_mutex_t* event_instance_table_mutex;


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

/*
    Need to be modified later.
*/
void block(int idx, pthread_mutex_t** mutexes, queue<queue_record>** kqueues) {
	while (1) {
		pthread_mutex_lock(mutexes[idx]);
		volatile int sz = kqueues[idx]->size();
		pthread_mutex_unlock(mutexes[idx]);
		if (sz==0)
			break;
	}
}

void block_on_queue(launch_queue_t* queue) {
    while (1) {
        pthread_mutex_lock(&queue->work_queue_mutex);
        volatile int sz = queue->work_queue.size();
		pthread_mutex_unlock(&queue->work_queue_mutex);
		if (sz==0)
			break;
    }
}

void block_on_operation(operation_queue_t* queue) {
    while (1) {
        pthread_mutex_lock(&queue->work_queue_mutex);
        volatile int sz = queue->work_queue.size();
		pthread_mutex_unlock(&queue->work_queue_mutex);
		if (sz==0)
			break;
    }
}

bool is_default_stream(cudaStream_t stream) {
    return stream == (cudaStream_t)nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread;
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
    if (no_hook || !thread_ids || !default_queue) return -1;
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

    pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
    default_queue[idx]->work_queue.push(new_qrecord);
    pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);

    block_on_queue(default_queue[idx]);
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

    pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
    default_queue[idx]->work_queue.push(new_qrecord);
    pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);

    block_on_queue(default_queue[idx]);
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

    pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
    default_queue[idx]->work_queue.push(new_qrecord);
    pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);

    block_on_queue(default_queue[idx]);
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

    pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
    default_queue[idx]->work_queue.push(new_qrecord);
    pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);

    block_on_queue(default_queue[idx]);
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

    pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
    default_queue[idx]->work_queue.push(new_qrecord);
    pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);

    block_on_queue(default_queue[idx]);
    return status;
}


/*
    ** Blocks until the device has completed all preceding requested tasks. **
	This is device-level API, but it's enough to wait for all works that 'client' requested.
    
    = Issuing cuEventRecord() on all of its streams, and cuEventSynchronize() on everything.
*/
cudaError_t cudaDeviceSynchronize(void) {

    int idx = memory_client_idx();
    if (idx < 0) {
        static cudaError_t (CUDARTAPI *real_cudaDeviceSynchronize)(void) =
            (cudaError_t (CUDARTAPI *)(void))real_dlsym(RTLD_NEXT, "cudaDeviceSynchronize");
        if (!real_cudaDeviceSynchronize) return cudaErrorInitializationError;
        return real_cudaDeviceSynchronize();
    }

    vector<CUevent> event_vec;
    vector<CUstream> stream_vec;

    // Search hStream of all open streams of this client, and call cuEventRecord() on them.
    pthread_mutex_lock(launch_queue_mutex[idx]);
    for(launch_queue_t* elem : *launch_queue[idx]) {
		pthread_mutex_lock(&elem->work_queue_mutex);
        stream_vec.push_back(elem->pseudo_stream_num);
	    pthread_mutex_unlock(&elem->work_queue_mutex);
    }
    pthread_mutex_unlock(launch_queue_mutex[idx]);

    for(size_t i = 0; i < stream_vec.size(); i++) {
        CUevent event;
        cuEventCreate(&event, CU_EVENT_DEFAULT);
        event_vec.push_back(event);
        cuEventRecord(event, stream_vec[i]);
    }

    CUevent event;
    cuEventCreate(&event, CU_EVENT_DEFAULT);
    event_vec.push_back(event);
    cuEventRecord(event, (CUstream)nullptr);

    // Call cuEventSynchronize() for all events.
    for(size_t i = 0; i < event_vec.size(); i++) {
        cuEventSynchronize(event_vec[i]);
    }
    
    // TODO: all synchronous APIs not only wait for default queue to drain,
    //       but they wait for actual process of stream inside default queue,
    //       Which need to be implemented like this. update them.
    
    // TODO: add default stream(0) behavior to every event/stream APIs.

    return cudaSuccess;
    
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

    if(stream == 0) block_on_queue(default_queue[idx]);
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

    launch_queue_t* target_queue = NULL;
    CUresult result = CUDA_ERROR_INVALID_HANDLE;
    // Handle if hStream != 0.
    if(!is_default_stream(hStream)) {
        pthread_mutex_lock(launch_queue_mutex[idx]);
        for(launch_queue_t* elem : *launch_queue[idx]) {
		    pthread_mutex_lock(&elem->work_queue_mutex);
		    if(elem->pseudo_stream_num == hStream) {
                target_queue = elem;
		    	pthread_mutex_unlock(&elem->work_queue_mutex);
		    	break;
		    }
		    pthread_mutex_unlock(&elem->work_queue_mutex);
        }
        pthread_mutex_unlock(launch_queue_mutex[idx]);

        if(target_queue == NULL) {
            return CUDA_ERROR_INVALID_HANDLE;
        }
	}
	
    result = CUDA_SUCCESS;

	// inspect kernel size and setup atomization info.

	// Change: now we atomize it in block boundary always.
	// This is more logical.
	int total_grid_dim = gridDimX * gridDimY * gridDimZ;

	// atom_size is now defined as number of 'block'.
	// TODO: dynamically adjust atom_size.
	int atom_num = 8;
	int atom_size = (total_grid_dim % atom_num == 0) ? (total_grid_dim / atom_num) : (total_grid_dim / atom_num + 1);
	
	record_cuLaunchKernel new_record;
	
	assert(default_queue != NULL);
    if(is_default_stream(hStream)) {
        target_queue = default_queue[idx];
    }

	new_record = {f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra, 0, atom_size};
	union record_data new_record_data;
	new_record_data.r_cuLaunchKernel = new_record;
	queue_record new_qrecord = {RECORD_CULAUNCHKERNEL, new_record_data};

	pthread_mutex_lock(&target_queue->work_queue_mutex);
	// Atomization.
	for(int i=0; i<atom_num; i++) {
        if(NO_WRAPPER == 1) {
            target_queue->work_queue.push(new_qrecord);
            break;
        }
		target_queue->work_queue.push(new_qrecord);
		new_qrecord.data.r_cuLaunchKernel.lidx += atom_size;
		new_qrecord.data.r_cuLaunchKernel.hidx += atom_size;
	}

	pthread_mutex_unlock(&target_queue->work_queue_mutex);
	
	if(!cudaLaunchKernel_launched[idx] && is_default_stream(hStream)) {
		fprintf(stderr, "[cuHook] block-start from %d!\n", idx);
		block_on_queue(default_queue[idx]);
		fprintf(stderr, "[cuHook] block-end from %d!\n", idx);
	}

    return result;

}

CUresult cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
    static CUresult (CUDAAPI *real_cuLaunchKernelEx)(const CUlaunchConfig*, CUfunction, void**, void**) =
        (CUresult (CUDAAPI *)(const CUlaunchConfig*, CUfunction, void**, void**))memory_driver_symbol("cuLaunchKernelEx");
    if (real_cuLaunchKernelEx == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0 || no_hook) return real_cuLaunchKernelEx(config, f, kernelParams, extra);

	fprintf(stderr, "[cuExHook] caught call from %d!\n", idx);

    launch_queue_t* target_queue = NULL;
    CUresult result = CUDA_ERROR_INVALID_HANDLE;
    // Handle if hStream != 0.
    if(!is_default_stream(config->hStream)) {
        pthread_mutex_lock(launch_queue_mutex[idx]);
        for(launch_queue_t* elem : *launch_queue[idx]) {
		    pthread_mutex_lock(&elem->work_queue_mutex);
		    if(elem->pseudo_stream_num == config->hStream) {
                target_queue = elem;
		    	pthread_mutex_unlock(&elem->work_queue_mutex);
		    	break;
		    }
		    pthread_mutex_unlock(&elem->work_queue_mutex);
        }
        pthread_mutex_unlock(launch_queue_mutex[idx]);

        if(target_queue == NULL) {
            return CUDA_ERROR_INVALID_HANDLE;
        }
	}
	
    result = CUDA_SUCCESS;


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
	record_cuLaunchKernelEx new_record;
	
	assert(default_queue != NULL);
    if(is_default_stream(config->hStream)) {
        target_queue = default_queue[idx];
    }

	new_record = {new_config, f, kernelParams, extra, 0, atom_size};
	union record_data new_record_data;
	new_record_data.r_cuLaunchKernelEx = new_record;
	queue_record new_qrecord = {RECORD_CULAUNCHKERNELEX, new_record_data};


	pthread_mutex_lock(&target_queue->work_queue_mutex);
	// Atomization.
	for(int i=0; i<atom_num; i++) {
        if(NO_WRAPPER == 1) {
            target_queue->work_queue.push(new_qrecord);
            break;
        }
		target_queue->work_queue.push(new_qrecord);
		new_qrecord.data.r_cuLaunchKernelEx.lidx += atom_size;
		new_qrecord.data.r_cuLaunchKernelEx.hidx += atom_size;
	}
	

	pthread_mutex_unlock(&target_queue->work_queue_mutex);
	
	if(!cudaLaunchKernel_launched[idx] && is_default_stream(config->hStream)) {
		fprintf(stderr, "[cuExHook] block-start from %d!\n", idx);
		block_on_queue(default_queue[idx]);
		fprintf(stderr, "[cuExHook] block-end from %d!\n", idx);
	}

    return result;
	
}

CUresult cuLaunchKernel_ptsz(CUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, 
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ, 
                        unsigned int sharedMemBytes, CUstream hStream, void** kernelParams, void** extra) {
	fprintf(stderr, "Warning: (non-implemented) cuLaunchKernel_ptsz is captured!\n");
	
    static CUresult (CUDAAPI *real_cuLaunchKernel_ptsz)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**) =
        (CUresult (CUDAAPI *)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**))memory_driver_symbol("cuLaunchKernel_ptsz");
    if (real_cuLaunchKernel_ptsz == NULL) return CUDA_ERROR_NOT_INITIALIZED;

	return real_cuLaunchKernel_ptsz(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra);

	
}

CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
	fprintf(stderr, "Warning: (non-implemented) cuLaunchKernelEx_ptsz is captured!\n");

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

	return real_cuGraphLaunch(hGraphExec, hStream);
	
}

CUresult cuLaunchCooperativeKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, 
                        		unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ, 
                        		unsigned int sharedMemBytes, CUstream hStream, void** kernelParams) {
	fprintf(stderr, "Warning: (non-implemented) cuLaunchCooperativeKernel is captured!\n");

    static CUresult (CUDAAPI *real_cuLaunchCooperativeKernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**) =
        (CUresult (CUDAAPI *)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**))memory_driver_symbol("cuLaunchCooperativeKernel");
    if (real_cuLaunchCooperativeKernel == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    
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

	assert(default_queue != NULL);

	record_cudaMemset new_record;
	new_record = {devPtr, value, count};
	union record_data new_record_data;
	new_record_data.r_cudaMemset = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMSET, new_record_data};

    pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
    default_queue[idx]->work_queue.push(new_qrecord);
    pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);

    block_on_queue(default_queue[idx]);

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

    launch_queue_t* target_queue = NULL;
    if(!is_default_stream(stream)) {
        pthread_mutex_lock(launch_queue_mutex[idx]);
        for(launch_queue_t* elem : *launch_queue[idx]) {
		    pthread_mutex_lock(&elem->work_queue_mutex);
		    if(elem->pseudo_stream_num == stream) {
                target_queue = elem;
		    	pthread_mutex_unlock(&elem->work_queue_mutex);
		    	break;
		    }
		    pthread_mutex_unlock(&elem->work_queue_mutex);
        }
        pthread_mutex_unlock(launch_queue_mutex[idx]);

        if(target_queue == NULL) {
            return cudaErrorInvalidResourceHandle;
        }
	}

	assert(default_queue != NULL);
    if(is_default_stream(stream)) {
        target_queue = default_queue[idx];
    }

	record_cudaMemset new_record;
	new_record = {devPtr, value, count};
	union record_data new_record_data;
	new_record_data.r_cudaMemset = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMSET, new_record_data};

	pthread_mutex_lock(&target_queue->work_queue_mutex);
    target_queue->work_queue.push(new_qrecord);
    pthread_mutex_unlock(&target_queue->work_queue_mutex);
	
	// Async is not blocking 'at user level', so no block here.
	// but it's certainly blocking 'at OS level'.

	return cudaSuccess;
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

	assert(default_queue != NULL);

	record_cudaMemcpy new_record;
	new_record = {dst, src, count, kind};
	union record_data new_record_data;
	new_record_data.r_cudaMemcpy = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMCPY, new_record_data};

	pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
    default_queue[idx]->work_queue.push(new_qrecord);
    pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);

    block_on_queue(default_queue[idx]);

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

    launch_queue_t* target_queue = NULL;
    // Handle if hStream != 0.
    if(!is_default_stream(stream)) {
        pthread_mutex_lock(launch_queue_mutex[idx]);
        for(launch_queue_t* elem : *launch_queue[idx]) {
		    pthread_mutex_lock(&elem->work_queue_mutex);
		    if(elem->pseudo_stream_num == stream) {
                target_queue = elem;
		    	pthread_mutex_unlock(&elem->work_queue_mutex);
		    	break;
		    }
		    pthread_mutex_unlock(&elem->work_queue_mutex);
        }
        pthread_mutex_unlock(launch_queue_mutex[idx]);

        if(target_queue == NULL) {
            return cudaErrorInvalidResourceHandle;
        }
	}

	assert(default_queue != NULL);
    if(is_default_stream(stream)) {
        target_queue = default_queue[idx];
    }

	record_cudaMemcpy new_record;
	new_record = {dst, src, count, kind};
	union record_data new_record_data;
	new_record_data.r_cudaMemcpy = new_record;
	queue_record new_qrecord = {RECORD_CUDAMEMCPY, new_record_data};

	pthread_mutex_lock(&target_queue->work_queue_mutex);
    target_queue->work_queue.push(new_qrecord);
    pthread_mutex_unlock(&target_queue->work_queue_mutex);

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

    pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
    default_queue[idx]->work_queue.push(record);
    pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);

    block_on_queue(default_queue[idx]);
    // The caller needs both the pointer and the allocation status before returning.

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

    launch_queue_t* target_queue = NULL;
    if(!is_default_stream(stream)) {
        pthread_mutex_lock(launch_queue_mutex[idx]);
        for(launch_queue_t* elem : *launch_queue[idx]) {
		    pthread_mutex_lock(&elem->work_queue_mutex);
		    if(elem->pseudo_stream_num == stream) {
                target_queue = elem;
		    	pthread_mutex_unlock(&elem->work_queue_mutex);
		    	break;
		    }
		    pthread_mutex_unlock(&elem->work_queue_mutex);
        }
        pthread_mutex_unlock(launch_queue_mutex[idx]);

        if(target_queue == NULL) {
            return cudaErrorInvalidResourceHandle;
        }
	}

	assert(default_queue != NULL);
    if(is_default_stream(stream)) {
        target_queue = default_queue[idx];
    }

    union record_data data;
    data.r_cudaMalloc = {devPtr, size};
    queue_record record = {RECORD_CUDAMALLOC, data};

    pthread_mutex_lock(&target_queue->work_queue_mutex);
    target_queue->work_queue.push(record);
    pthread_mutex_unlock(&target_queue->work_queue_mutex);

    return cudaSuccess;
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
    Essential Stream APIs that need to be implemented.

    To reduce discrepancy between actual cuda API and hooked API,
    and minimize overhead of putting another layer of virtualization using other record of cuEvent,
    we use 'operation queue' to transfer information.
    scheduler feeds the launch queue entry into the inner_stream only.

    CAVEAT: all direct calls for 'real' functions of cuda API at client side
            must be moved to the scheduler side eventually, using operation queue.
            This is postponed, but need to be done if client and scheduler is on different context.

    cuStreamCreate(phStream, Flags):
        1. in its operation queue, enqueue OP_STREAM_CREATE{client_idx, Flags, *stream_num}.
        2. block until operation queue is empty.
        {
            scheduler:
            1. push back a new entry in launch_queue[client_idx].
            2. call real_cuStreamCreate(..., Flags) to create inner_stream.
            3. picks pseudo_stream_num = inner_stream;
            4. set *stream_num = pseudo_stream_num.
        }
        3. set *phStream = *stream_num and return.

    cuStreamDestroy(hStream):
        1. in its operation queue, enqueue OP_STREAM_DESTROY{client_idx, hStream}.
        2. block until operation queue is empty.
        {
            scheduler:
            1. find the entry that entry.inner_stream == hStream in launch_queue[client_idx].
            2. set entry.destroy = true, and further stream operations reject stream operations with this on.
            
            reaper in scheduler:
            3. if its queue is empty, call real_cuStreamDestroy(entry.inner_stream).
        }
        3. return.

    cudaMemcpyAsync(..., stream) + equivalent Async APIs:
        1. search launch_queue[client_idx] and check if current_entry.pseudo_stream_num == stream.
        2. if search hit, enqueue CUDAMEMCPYASYNC there.
           if miss, cudaErrorInvalidResourceHandle is returned.
        3. other semantics are same as cudaMemcpy().

    cuStreamQuery(hStream):
        1. search launch_queue[client_idx] and check if current_entry.pseudo_stream_num == hStream.
        2. if miss, CUDA_ERROR_INVALID_HANDLE is returned.
        3. check if current_entry is empty. if it's not, CUDA_ERROR_NOT_READY is returned.
        4. call real_cuStreamQuery() on current_entry.inner_stream. return the value.
    
    cuStreamSynchronize(hStream):
        1. search launch_queue[client_idx] and check if current_entry.pseudo_stream_num == hStream.
        2. if miss, CUDA_ERROR_INVALID_HANDLE is returned.
        3. check if current_entry is empty. if it's not, wait.
        4. call real_cuStreamSynchronize() on current_entry.inner_stream. return the value.

    cuEventCreate(phEvent, Flags):
        * it does not create an actual event *
        1. in its operation queue, enqueue OP_EVENT_CREATE{Flags, *event_num}
        2. block until operation queue is empty.
        {
            scheduler:
            1. picks a random number pseudo_event_num.
            2. push [pseudo_event_num -> event_status] in event_status_table
            3. set *event_num = pseudo_stream_num.
        }
        3. set *phEvent = *event_num and return.

    cuEventDestroy(hEvent):
        1. in its operation queue, enqueue OP_EVENT_DESTROY{hEvent}
        2. block until operation queue is empty.
        {
            scheduler:
            1. delete [pseudo_event_num -> _] in event_status_table 
        }
        3. return.

    cuEventRecord(hEvent, hStream):
        1. search launch_queue[client_idx] and check if current_entry.pseudo_stream_num == hStream.
        2. if search hit, allocate a new event_instance with count = 0, done = false,
           and enqueue CUEVENTRECORD{hEvent, event_instance} there.
           if miss, CUDA_ERROR_INVALID_HANDLE is returned.
        3. if there is [hEvent -> prev_event_instance] in event_instance_table,
           prev_event_instance is destroyed when prev_event_instance.count = 0 and done = true.
        4. insert [hEvent -> event_instance] in event_instance_table, replacing values before.

        {
            scheduler:
            When it encounters CUEVENTRECORD{hEvent, event_instance} at entry,
            1. call real_cuEventCreate(*inner_event, event_status_table[hEvent])
            2. event_instance.inner_event = inner_event. 
            3. call real_cuEventRecord(inner_event, entry.inner_stream)
            4. event_instance.done = true
            5. if event_instance_table[hEvent] != event_instance
                  && event_instance.done == true
                  && event_instance.count == 0, destroy it.
        }

    cuEventSynchronize(hEvent):
        1. search event_instance = event_instance_table[hEvent].
        2. if event_instance_table contains [hEvent -> event_instance], then increase event_instance.count by 1.
           Start blocking, until event_instance.done = true.
        3. if event_instance.done = true, then decrease event_instance.count by 1.
        4. if event_instance.done == true && event_instance.count == 0 && event_instance_table[hEvent] != event_instance, destroy it.
        5. call real_cuEventSynchronize(event_instance.inner_event).

    cuStreamWaitEvent(hStream, hEvent, Flags):
        ** Makes all future work submitted to hStream wait for all work captured in hEvent.
        1. search launch_queue[client_idx] and check if current_entry.pseudo_stream_num == hStream.
        2. if search hit, find event_instance = event_instance_table[hEvent].
           and enqueue CUSTREAMWAITEVENT{event_instance}.
           increase event_instance.count by 1.
           if miss, CUDA_ERROR_INVALID_HANDLE is returned.
        3. return.

        {
            scheduler:
            When it encounters CUSTREAMWAITEVENT{event_instance} at entry,
            * future works at 'entry' stream must wait for works submitted before 'event_instance' *
            1. skip the stream if event_instance.done == false.
            2. corresponding CUEVENTRECORD{hEvent, event_instance} records inner_event.
            3. if event_instance.done == true,
               call cuStreamWaitEvent(entry.inner_stream, event_instance.inner_event, event_instance.Flags).
               decrease event_instance.count by 1.
            4. if event_instance.done == true && event_instance.count == 0 && event_instance_table[hEvent] != event_instance, destroy it.
        }
        


    ** Anomaly of event overloading by only one inner event:
        1. cuEventRecord(E, S1) is called.
        1.5 Event dependent operation E is bind to remaining works of S1
        2. cuEventRecord(E, S2) is called.
        2.5 Event dependent operation E is bind to remaining works of S2
        3. Q2 of S2 meets CUEVENTRECORD{_, E} and calls real_cuEventRecord(E, S2.inner).
        4. Then Q1 of S1 meets CUEVENTRECORD{_, E} and calls real_cuEventRecord(E, S1.inner).
        5. Later cuEventSynchronize(E) is executed like cuEventRecord(E of S1), which is incorrect.
        
        This observation makes a need for separate event creation per every cuEventRecord() call.
*/

CUresult cuStreamCreate(CUstream* phStream, unsigned int Flags) {
    static CUresult (CUDAAPI *real_cuStreamCreate)(CUstream*, unsigned int) =
        (CUresult (CUDAAPI *)(CUstream*, unsigned int))memory_driver_symbol("cuStreamCreate");
    if (real_cuStreamCreate == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuStreamCreate(phStream, Flags);

    CUstream stream_num;
    operation_stream_create o_create = {idx, Flags, &stream_num};
    operation_data o_data;
    o_data.o_stream_create = o_create;
    operation op = {OP_STREAM_CREATE, o_data};

    pthread_mutex_lock(&operation_queue[idx]->work_queue_mutex);
    operation_queue[idx]->work_queue.push(op);
    pthread_mutex_unlock(&operation_queue[idx]->work_queue_mutex);

    block_on_operation(operation_queue[idx]);
    *phStream = stream_num;

    return CUDA_SUCCESS;
}

CUresult cuStreamCreateWithPriority(CUstream* phStream, unsigned int flags, int priority) {
    // we completely ignore priority for now, and it just has same structure with cuStreamCreate.
    return cuStreamCreate(phStream, flags);
}

CUresult cuStreamDestroy(CUstream hStream) {
    static CUresult (CUDAAPI *real_cuStreamDestroy)(CUstream) =
        (CUresult (CUDAAPI *)(CUstream))memory_driver_symbol("cuStreamDestroy");
    if (real_cuStreamDestroy == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuStreamDestroy(hStream);

    operation_stream_destroy o_destroy = {idx, hStream};
    operation_data o_data;
    o_data.o_stream_destroy = o_destroy;
    operation op = {OP_STREAM_DESTROY, o_data};

    pthread_mutex_lock(&operation_queue[idx]->work_queue_mutex);
    operation_queue[idx]->work_queue.push(op);
    pthread_mutex_unlock(&operation_queue[idx]->work_queue_mutex);

    block_on_operation(operation_queue[idx]);

    return CUDA_SUCCESS;
}

CUresult cuStreamQuery(CUstream hStream) {
    static CUresult (CUDAAPI *real_cuStreamQuery)(CUstream) =
        (CUresult (CUDAAPI *)(CUstream))memory_driver_symbol("cuStreamQuery");
    if (real_cuStreamQuery == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuStreamQuery(hStream);

    CUresult result = CUDA_ERROR_INVALID_HANDLE;

    if(is_default_stream(hStream)) {
        pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
        if(default_queue[idx]->work_queue.empty()) {
            result = real_cuStreamQuery(default_queue[idx]->inner_stream);
        } else {
            result = CUDA_ERROR_NOT_READY;
        }
        pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);

        return result;
    }

    pthread_mutex_lock(launch_queue_mutex[idx]);
	for(launch_queue_t* elem : *launch_queue[idx]) {
		pthread_mutex_lock(&elem->work_queue_mutex);
		if(elem->pseudo_stream_num == hStream) {
            if(elem->work_queue.empty()) {
                result = real_cuStreamQuery(elem->inner_stream);
            } else {
                result = CUDA_ERROR_NOT_READY;
            }
			pthread_mutex_unlock(&elem->work_queue_mutex);
			break;
		}
		pthread_mutex_unlock(&elem->work_queue_mutex);
	}

	pthread_mutex_unlock(launch_queue_mutex[idx]);

    return result;
}

CUresult cuStreamSynchronize(CUstream hStream) {
    static CUresult (CUDAAPI *real_cuStreamSynchronize)(CUstream) =
        (CUresult (CUDAAPI *)(CUstream))memory_driver_symbol("cuStreamSynchronize");
    if (real_cuStreamSynchronize == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuStreamSynchronize(hStream);

    CUresult result = CUDA_ERROR_INVALID_HANDLE;

    SEARCH_AGAIN:

    if(is_default_stream(hStream)) {
        pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
        if(default_queue[idx]->work_queue.empty()) {
            result = real_cuStreamSynchronize(default_queue[idx]->inner_stream);
        } else {
            pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);
            goto SEARCH_AGAIN;
        }
        pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);

        return result;
    }

    pthread_mutex_lock(launch_queue_mutex[idx]);
	for(launch_queue_t* elem : *launch_queue[idx]) {
		pthread_mutex_lock(&elem->work_queue_mutex);
		if(elem->pseudo_stream_num == hStream) {
            if(elem->work_queue.empty()) {
                result = real_cuStreamSynchronize(elem->inner_stream);
            } else {
                pthread_mutex_unlock(&elem->work_queue_mutex);
                pthread_mutex_unlock(launch_queue_mutex[idx]);
                goto SEARCH_AGAIN;
            }
			pthread_mutex_unlock(&elem->work_queue_mutex);
			break;
		}
		pthread_mutex_unlock(&elem->work_queue_mutex);
    }
	pthread_mutex_unlock(launch_queue_mutex[idx]);

    return result;
}

CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
    static CUresult (CUDAAPI *real_cuStreamWaitEvent)(CUstream, CUevent, unsigned int) =
        (CUresult (CUDAAPI *)(CUstream, CUevent, unsigned int))memory_driver_symbol("cuStreamWaitEvent");
    if (real_cuStreamWaitEvent == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuStreamWaitEvent(hStream, hEvent, Flags);

    CUresult result = CUDA_ERROR_INVALID_HANDLE;

    pthread_mutex_lock(event_instance_table_mutex);
    auto it = (*event_instance_table).find(hEvent);
    if(it == (*event_instance_table).end()) {
        pthread_mutex_unlock(event_instance_table_mutex);
        return CUDA_ERROR_INVALID_HANDLE;
    }
    event_instance_t* instance = it->second;

    pthread_mutex_lock(&instance->mutex);
    instance->count += 1;
    pthread_mutex_unlock(&instance->mutex);
    pthread_mutex_unlock(event_instance_table_mutex);

    if(is_default_stream(hStream)) {
        pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
        record_cuStreamWaitEvent event_record = {hEvent, Flags, instance};
        record_data data;
        data.r_cuStreamWaitEvent = event_record;
        queue_record record = {RECORD_CUSTREAMWAITEVENT, data};
        
        default_queue[idx]->work_queue.push(record);
        
        result = CUDA_SUCCESS;
        pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);
        return result;
    }

    pthread_mutex_lock(launch_queue_mutex[idx]);
	for(launch_queue_t* elem : *launch_queue[idx]) {
		pthread_mutex_lock(&elem->work_queue_mutex);
		if(elem->pseudo_stream_num == hStream) {
            
            record_cuStreamWaitEvent event_record = {hEvent, Flags, instance};
            record_data data;
            data.r_cuStreamWaitEvent = event_record;
            queue_record record = {RECORD_CUSTREAMWAITEVENT, data};

            elem->work_queue.push(record);
            
			pthread_mutex_unlock(&elem->work_queue_mutex);
            result = CUDA_SUCCESS;
			break;
		}
		pthread_mutex_unlock(&elem->work_queue_mutex);
	}
	pthread_mutex_unlock(launch_queue_mutex[idx]);

    if(result != CUDA_SUCCESS) {
        pthread_mutex_lock(&instance->mutex);
        instance->count -= 1;
        pthread_mutex_unlock(&instance->mutex);
    }

    return result;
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
    Essential Event APIs that need to be implemented.
*/ 

CUresult cuEventCreate(CUevent* phEvent, unsigned int Flags) {
    static CUresult (CUDAAPI *real_cuEventCreate)(CUevent*, unsigned int) =
        (CUresult (CUDAAPI *)(CUevent*, unsigned int))memory_driver_symbol("cuEventCreate");
    if (real_cuEventCreate == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuEventCreate(phEvent, Flags);

    CUevent event_num;
    operation_event_create o_create = {Flags, &event_num};
    operation_data o_data;
    o_data.o_event_create = o_create;
    operation op = {OP_EVENT_CREATE, o_data};

    pthread_mutex_lock(&operation_queue[idx]->work_queue_mutex);
    operation_queue[idx]->work_queue.push(op);
    pthread_mutex_unlock(&operation_queue[idx]->work_queue_mutex);

    block_on_operation(operation_queue[idx]);
    *phEvent = event_num;

    return CUDA_SUCCESS;
}

CUresult cuEventDestroy(CUevent hEvent) {
    static CUresult (CUDAAPI *real_cuEventDestroy)(CUevent) =
        (CUresult (CUDAAPI *)(CUevent))memory_driver_symbol("cuEventDestroy");
    if (real_cuEventDestroy == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuEventDestroy(hEvent);

    operation_event_destroy o_destroy = {hEvent};
    operation_data o_data;
    o_data.o_event_destroy = o_destroy;
    operation op = {OP_EVENT_DESTROY, o_data};

    pthread_mutex_lock(&operation_queue[idx]->work_queue_mutex);
    operation_queue[idx]->work_queue.push(op);
    pthread_mutex_unlock(&operation_queue[idx]->work_queue_mutex);

    block_on_operation(operation_queue[idx]);

    return CUDA_SUCCESS;
}

CUresult cuEventQuery(CUevent hEvent) {
    static CUresult (CUDAAPI *real_cuEventQuery)(CUevent) =
        (CUresult (CUDAAPI *)(CUevent))memory_driver_symbol("cuEventQuery");
    if (real_cuEventQuery == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuEventQuery(hEvent);

    CUresult result = CUDA_ERROR_INVALID_HANDLE;

    pthread_mutex_lock(event_instance_table_mutex);
    auto it = (*event_instance_table).find(hEvent);
    if(it != (*event_instance_table).end()) {
        event_instance_t* instance = it->second;
        pthread_mutex_lock(&instance->mutex);
        if(instance->done) {
            result = real_cuEventQuery(instance->inner_event);
        } else {
            result = CUDA_ERROR_NOT_READY;
        }
        pthread_mutex_unlock(&instance->mutex);
    }
    pthread_mutex_unlock(event_instance_table_mutex);

    return result;

}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    static CUresult (CUDAAPI *real_cuEventRecord)(CUevent, CUstream) =
        (CUresult (CUDAAPI *)(CUevent, CUstream))memory_driver_symbol("cuEventRecord");
    if (real_cuEventRecord == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuEventRecord(hEvent, hStream);

    CUresult result = CUDA_ERROR_INVALID_HANDLE;
    // TODO: reject if hEvent is not in event_status_table!!!!!
    event_instance_t* new_instance = NULL;

    if(is_default_stream(hStream)) {
        pthread_mutex_lock(&default_queue[idx]->work_queue_mutex);
        new_instance = (event_instance_t*)malloc(sizeof(event_instance_t));
        new_instance->count = 0;
        new_instance->done = false;
        pthread_mutex_init(&new_instance->mutex, NULL);

        record_cuEventRecord event_record = {hEvent, new_instance};
        record_data data;
        data.r_cuEventRecord = event_record;
        queue_record record = {RECORD_CUEVENTRECORD, data};

        default_queue[idx]->work_queue.push(record);
        result = CUDA_SUCCESS;

        pthread_mutex_unlock(&default_queue[idx]->work_queue_mutex);
        goto FREE_INSTANCE_AND_LEAVE;
    }

    pthread_mutex_lock(launch_queue_mutex[idx]);
	for(launch_queue_t* elem : *launch_queue[idx]) {
		pthread_mutex_lock(&elem->work_queue_mutex);
		if(elem->pseudo_stream_num == hStream) {
            new_instance = (event_instance_t*)malloc(sizeof(event_instance_t));
            new_instance->count = 0;
            new_instance->done = false;
            pthread_mutex_init(&new_instance->mutex, NULL);

            record_cuEventRecord event_record = {hEvent, new_instance};
            record_data data;
            data.r_cuEventRecord = event_record;
            queue_record record = {RECORD_CUEVENTRECORD, data};

            elem->work_queue.push(record);
            
			pthread_mutex_unlock(&elem->work_queue_mutex);
            result = CUDA_SUCCESS;
			break;
		}
		pthread_mutex_unlock(&elem->work_queue_mutex);
	}
	pthread_mutex_unlock(launch_queue_mutex[idx]);

    FREE_INSTANCE_AND_LEAVE:
    
    if(new_instance != NULL) {
        event_instance_t* prev_instance = NULL;

        pthread_mutex_lock(event_instance_table_mutex);
        auto it = (*event_instance_table).find(hEvent);
        if(it != (*event_instance_table).end()) {
            prev_instance = it->second;
        }
        if(prev_instance != NULL) {
            pthread_mutex_lock(&prev_instance->mutex);
            if(prev_instance->done && prev_instance->count == 0) {
                pthread_mutex_unlock(&prev_instance->mutex);
                // TODO: I assume this is safe, but can there be a race?
                // Let's skip this for now.
                // TODO: cuEventDestroy() need to be called.
                
                free(prev_instance);
            } else {
                pthread_mutex_unlock(&prev_instance->mutex);
            }
        }
        (*event_instance_table).insert_or_assign(hEvent, new_instance);
        pthread_mutex_unlock(event_instance_table_mutex);
    }

    return result;
}

CUresult cuEventRecordWithFlags(CUevent hEvent, CUstream hStream, unsigned int flags) {
// flags is only used for cuGraph extension, so we can ignore it for now.
// the implementation is same as cuEventRecord.
    return cuEventRecord(hEvent, hStream);
}

CUresult cuEventSynchronize(CUevent hEvent) {
    static CUresult (CUDAAPI *real_cuEventSynchronize)(CUevent) =
        (CUresult (CUDAAPI *)(CUevent))memory_driver_symbol("cuEventSynchronize");
    if (real_cuEventSynchronize == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    int idx = memory_client_idx();
    if (idx < 0) return real_cuEventSynchronize(hEvent);

    pthread_mutex_lock(event_instance_table_mutex);
    auto it = (*event_instance_table).find(hEvent);
    if(it == (*event_instance_table).end()) {
        pthread_mutex_unlock(event_instance_table_mutex);
        return CUDA_ERROR_INVALID_HANDLE;
    }
    event_instance_t* instance = it->second;
    pthread_mutex_lock(&instance->mutex);
    if(!instance->done) instance->count += 1;
    pthread_mutex_unlock(&instance->mutex);
    pthread_mutex_unlock(event_instance_table_mutex);

    for(;;) {
        pthread_mutex_lock(&instance->mutex);
        if(instance->done) {
            instance->count -= 1;
            pthread_mutex_unlock(&instance->mutex);
            break;
        }
        pthread_mutex_unlock(&instance->mutex);
    }

    real_cuEventSynchronize(instance->inner_event);
    
    pthread_mutex_lock(event_instance_table_mutex);
    pthread_mutex_lock(&instance->mutex);
    auto it_ = (*event_instance_table).find(hEvent); 
    if(instance->count == 0 && it_->second != instance) {
        // TODO: destroy the inner event.
        pthread_mutex_unlock(&instance->mutex);
		free(instance);
    } else {
        pthread_mutex_unlock(&instance->mutex);
    }
    pthread_mutex_unlock(event_instance_table_mutex);

    return CUDA_SUCCESS;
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
    {"cuMemAlloc", "cuMemAlloc_v2", (void*)cuMemAlloc, all_paths},
    {"cuMemAllocHost", "cuMemAllocHost_v2", (void*)cuMemAllocHost, all_paths},
    {"cuMemHostAlloc", "cuMemHostAlloc", (void*)cuMemHostAlloc, all_paths},
    {"cuMemFree", "cuMemFree_v2", (void*)cuMemFree, all_paths},
    {"cuMemFreeHost", "cuMemFreeHost", (void*)cuMemFreeHost, all_paths},
    {"cuLibraryLoadData", "cuLibraryLoadData", (void*)cuLibraryLoadData, both_proc},
    {"cuLibraryGetModule", "cuLibraryGetModule", (void*)cuLibraryGetModule, both_proc},
    {"cuLibraryUnload", "cuLibraryUnload", (void*)cuLibraryUnload, all_paths},
    {"cuLaunchKernel", "cuLaunchKernel", (void*)cuLaunchKernel, all_paths},
    {"cuLaunchKernel", "cuLaunchKernel_ptsz", (void*)cuLaunchKernel_ptsz, both_proc},
    {"cuLaunchKernelEx", "cuLaunchKernelEx", (void*)cuLaunchKernelEx, ProcV1},
    {"cuLaunchKernelEx", "cuLaunchKernelEx_ptsz", (void*)cuLaunchKernelEx_ptsz, ProcV1},
    {"cuGraphLaunch", "cuGraphLaunch", (void*)cuGraphLaunch, ProcV1},
    {"cuLaunchCooperativeKernel", "cuLaunchCooperativeKernel", (void*)cuLaunchCooperativeKernel, ProcV1},
    {"cuGetProcAddress", "cuGetProcAddress", (void*)my_cuGetProcAddress, ProcV2 | Dlsym},
    {"cuGetProcAddress", "cuGetProcAddress_v2", (void*)my_cuGetProcAddress_v2, ProcV2 | Dlsym},

    {"cuStreamCreate", "cuStreamCreate", (void*)cuStreamCreate, all_paths},
    {"cuStreamDestroy", "cuStreamDestroy", (void*)cuStreamDestroy, all_paths},
    {"cuStreamQuery", "cuStreamQuery", (void*)cuStreamQuery, all_paths},
    {"cuStreamSynchronize", "cuStreamSynchronize", (void*)cuStreamSynchronize, all_paths},
    {"cuEventCreate", "cuEventCreate", (void*)cuEventCreate, all_paths},
    {"cuEventDestroy", "cuEventDestroy", (void*)cuEventDestroy, all_paths},
    {"cuEventRecord", "cuEventRecord", (void*)cuEventRecord, all_paths},
    {"cuEventSynchronize", "cuEventSynchronize", (void*)cuEventSynchronize, all_paths},
    {"cuEventQuery", "cuEventQuery", (void*)cuEventQuery, all_paths},
    {"cuStreamWaitEvent", "cuStreamWaitEvent", (void*)cuStreamWaitEvent, all_paths},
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
