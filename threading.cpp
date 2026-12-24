/*
	threading.cpp

	Spawns scheduler(OS) and client(tanent) threads.
	main branch of the code.
*/

#include <stdio.h>
#include <dlfcn.h>
#include <pthread.h>
#include <iostream>
#include <queue>
#include <list>
#include <map>
#include <cstring>
#include <time.h>
#include <assert.h>
#include <atomic>
#include <cstdlib>
#include <exception>
#include "testcase/testcase.h"

#include <cuda_runtime.h>
#include <cuda.h>

#include "hooking.h"
#include "wrapper.h"
#include "libsmctrl.h"

using namespace std;

/*
	Variables used for checking testcases.
*/
struct arg_t {
    testcase::Selection selection;
    testcase::Result result;
};
std::atomic<int> clients_done{0};

/*
	Actual instances for cuda APIs. we use "actual_" in front of threading.cpp,
	while "real_" is used in hooking.cpp.
*/
cudaError_t (*actual_cudaDeviceSynchronize)(void) = nullptr;
cudaError_t (*actual_cudaMemset)(void*, int, size_t) = nullptr;
cudaError_t (*actual_cudaMemsetAsync)(void*, int, size_t, cudaStream_t) = nullptr;
cudaError_t (*actual_cudaMalloc)(void**, size_t) = nullptr;
cudaError_t (*actual_cudaMallocAsync)(void**, size_t, cudaStream_t) = nullptr;
cudaError_t (*actual_cudaMemcpy)(void*, const void*, size_t, cudaMemcpyKind) = nullptr;
cudaError_t (*actual_cudaMemcpyAsync)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) = nullptr;

CUresult (*actual_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**);
CUresult (*actual_cuLaunchKernelEx)(const CUlaunchConfig*, CUfunction, void**, void**);
CUresult (*actual_cuFuncGetParamInfo)(CUfunction, size_t, size_t*, size_t*);

CUresult (*actual_cuMemAlloc)(CUdeviceptr*, size_t);
CUresult (*actual_cuMemAllocHost)(void**, size_t);
CUresult (*actual_cuMemHostAlloc)(void**, size_t, unsigned int);
CUresult (*actual_cuMemFree)(CUdeviceptr);
CUresult (*actual_cuMemFreeHost)(void*);

CUresult (*actual_cuStreamCreate)(CUstream*, unsigned int);
CUresult (*actual_cuStreamCreateWithPriority)(CUstream*, unsigned int, int);
CUresult (*actual_cuStreamDestroy)(CUstream);
CUresult (*actual_cuEventCreate)(CUevent*, unsigned int);
CUresult (*actual_cuEventRecord)(CUevent, CUstream);
CUresult (*actual_cuStreamWaitEvent)(CUstream, CUevent, unsigned int);

/*
	hooking.cpp.
*/
void* klib;


/*
	Operation queue.
	'Signal' between the scheduler and client.
	This should not be incorportated to default_queue, we don't want that.
*/
operation_queue_t** operation_queue;

/*
	Default launch Queue.
*/
launch_queue_t** default_queue;

/*
	(Supplementary) launch Queue,
	and its mutex(not the mutex for work_queue inside launch queue!)
*/
list<launch_queue_t*>** launch_queue;
pthread_mutex_t** launch_queue_mutex;

/*	
	Clients wait until registration and scheduler setup are complete.
*/
pthread_mutex_t start_mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t start_cond = PTHREAD_COND_INITIALIZER;
bool ready = false;

/*
	Tables for event management and its mutexes.
*/
map<CUevent, event_status_t>* event_status_table;
map<CUevent, event_instance_t*>* event_instance_table;
pthread_mutex_t* event_status_table_mutex;
pthread_mutex_t* event_instance_table_mutex;


/*
	No hook switch. no_hook at hooking.cpp.
*/
bool* no_hook_thr;

/*
	Stream for metadata passing / launch blocking APIs.
*/
cudaStream_t metadata_pass_stream;

/*
	Main's initialized CUDA context, shared by scheduler streams and metadata.
*/
typedef struct scheduler_arg {
	CUcontext context;
} scheduler_arg;

/*
	Mutex for context synchronization.
*/
pthread_mutex_t* context_sync_mutex;

/*
	Integer for pseudo events.
*/
static unsigned int event_count = 1;

void hash_insert(uint64_t key, AtomMetaData value) {
	if(key == 0) {
		fprintf(stderr, "hash_insert: trying to insert a null key. returning.\n");
	}
	/* Problem: This can be INSIDE default_queue_mutex critical section, which will cause deadlock */
	table_insert(key, value);
}

void hash_delete(uint64_t key) {
	if(key == 0) {
		fprintf(stderr, "hash_delete: trying to delete a null key. returning.\n");
	}
	table_delete(key);
}

// The harness owns startup and completion; workloads contain ordinary CUDA code.
void* thread_wrapper(void* arg) {
    auto* args = static_cast<arg_t*>(arg);
    pthread_mutex_lock(&start_mutex);
    while (!ready) pthread_cond_wait(&start_cond, &start_mutex);
    pthread_mutex_unlock(&start_mutex);
    try {
        args->result = args->selection.entry->run(args->selection.config);
    } catch (const std::exception& e) {
        args->result = {false, e.what()};
    } catch (...) {
        args->result = {false, "Unknown workload exception"};
    }
    ++clients_done;
    return nullptr;
}

/*
	imported from Orion.
	When handling libcuda(not libcudart), RTLD_DEFAULT didnt work,
	so we open it directly and load it into handle.
*/
void register_functions() {
	
	void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);

    // for kernel
	void* (*actual_dlsym)(void*, const char*) = (void* (*)(void*, const char*))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");;
	*(void **)(&actual_cuLaunchKernel) = actual_dlsym(handle, "cuLaunchKernel");
	assert(actual_cuLaunchKernel != NULL);
	actual_cuLaunchKernel_wrapper = actual_cuLaunchKernel;

	*(void **)(&actual_cuLaunchKernelEx) = actual_dlsym(handle, "cuLaunchKernelEx");
	assert(actual_cuLaunchKernelEx != NULL);

	*(void **)(&actual_cuFuncGetParamInfo) = actual_dlsym(handle, "cuFuncGetParamInfo");
	assert(actual_cuFuncGetParamInfo != NULL);

	// for wrapper, initial wrapper run.
	*(void**)(&actual_cudaDeviceSynchronize) = dlsym(RTLD_NEXT, "cudaDeviceSynchronize");
    assert(actual_cudaDeviceSynchronize != nullptr);

	*(void**)(&actual_cudaMemset) = dlsym(RTLD_NEXT, "cudaMemset");
    assert(actual_cudaMemset != nullptr);

	*(void**)(&actual_cudaMemsetAsync) = dlsym(RTLD_NEXT, "cudaMemsetAsync");
    assert(actual_cudaMemsetAsync != nullptr);

    *(void**)(&actual_cudaMalloc) = dlsym(RTLD_NEXT, "cudaMalloc");
    assert(actual_cudaMalloc);

	*(void**)(&actual_cudaMallocAsync) = dlsym(RTLD_NEXT, "cudaMallocAsync");
    assert(actual_cudaMallocAsync);

	*(void**)(&actual_cudaMemcpy) = dlsym(RTLD_NEXT, "cudaMemcpy");
    assert(actual_cudaMemcpy != nullptr);

	*(void**)(&actual_cudaMemcpyAsync) = dlsym(RTLD_NEXT, "cudaMemcpyAsync");
    assert(actual_cudaMemcpyAsync != nullptr);

	*(void **)(&actual_cuMemAlloc) = actual_dlsym(handle, "cuMemAlloc_v2");
	assert(actual_cuMemAlloc != NULL);

	*(void **)(&actual_cuMemAllocHost) = actual_dlsym(handle, "cuMemAllocHost_v2");
	assert(actual_cuMemAllocHost != NULL);

	*(void **)(&actual_cuMemHostAlloc) = actual_dlsym(handle, "cuMemHostAlloc");
	 assert(actual_cuMemHostAlloc != NULL);

	*(void **)(&actual_cuMemFree) = actual_dlsym(handle, "cuMemFree_v2");
	assert(actual_cuMemFree != NULL);

	*(void **)(&actual_cuMemFreeHost) = actual_dlsym(handle, "cuMemFreeHost");
	assert(actual_cuMemFreeHost != NULL);

	*(void **)(&actual_cuStreamCreate) = actual_dlsym(handle, "cuStreamCreate");
	assert(actual_cuStreamCreate != NULL);

	*(void **)(&actual_cuStreamCreateWithPriority) = actual_dlsym(handle, "cuStreamCreateWithPriority");
	assert(actual_cuStreamCreateWithPriority != NULL);

	*(void **)(&actual_cuStreamDestroy) = actual_dlsym(handle, "cuStreamDestroy");
	assert(actual_cuStreamDestroy != NULL);

	*(void **)(&actual_cuEventCreate) = actual_dlsym(handle, "cuEventCreate");
	assert(actual_cuEventCreate != NULL);

	*(void **)(&actual_cuEventRecord) = actual_dlsym(handle, "cuEventRecord");
	assert(actual_cuEventRecord != NULL);

	*(void **)(&actual_cuStreamWaitEvent) = actual_dlsym(handle, "cuStreamWaitEvent");
	assert(actual_cuStreamWaitEvent != NULL);
    
    // assign hash_insert_callback of libsmctrl.
	assign_hash_insert((void*)hash_insert);

}

/*
	Initializes varibles, and set up dynamic links for hooking.cpp.
*/

void variables_setup() {
	klib = dlopen("./hooking.so", RTLD_NOW | RTLD_GLOBAL);

	// 1. operation queue/default queue/launch queue for each thread.
	operation_queue_t*** operation_queue_ptr = (operation_queue_t***)dlsym(klib, "operation_queue");
	*operation_queue_ptr = (operation_queue_t**)malloc(THREAD_NUM * sizeof(operation_queue_t*));
	operation_queue = *operation_queue_ptr;
	for (int i = 0; i < THREAD_NUM; i++) {
		operation_queue[i] = new operation_queue_t();
		pthread_mutex_init(&(operation_queue[i]->work_queue_mutex), NULL);
	}

	launch_queue_t*** default_queue_ptr = (launch_queue_t***)dlsym(klib, "default_queue");
	*default_queue_ptr = (launch_queue_t**)malloc(THREAD_NUM * sizeof(launch_queue_t*));
	default_queue = *default_queue_ptr;
	for (int i = 0; i < THREAD_NUM; i++) {
		default_queue[i] = new launch_queue_t();
		pthread_mutex_init(&(default_queue[i]->work_queue_mutex), NULL);
		default_queue[i]->destroy = false;
	}

	void* (*get_launch_queue_ptr)(void) = (void* (*)(void))dlsym(klib, "get_launch_queue_ptr");
	list<launch_queue_t*>*** launch_queue_ptr = (list<launch_queue_t*>***)get_launch_queue_ptr();
	*launch_queue_ptr = (list<launch_queue_t*>**)malloc(THREAD_NUM * sizeof(list<launch_queue_t*>*));
	launch_queue = *launch_queue_ptr;
	for (int i = 0; i < THREAD_NUM; i++) {
		launch_queue[i] = new list<launch_queue_t*>();
	}

	pthread_mutex_t*** launch_queue_mutex_ptr = (pthread_mutex_t***)dlsym(klib, "launch_queue_mutex");
	*launch_queue_mutex_ptr = (pthread_mutex_t**)malloc(THREAD_NUM * sizeof(pthread_mutex_t*));
	launch_queue_mutex = *launch_queue_mutex_ptr;
	for (int i = 0; i < THREAD_NUM; i++) {
		launch_queue_mutex[i] = (pthread_mutex_t*)malloc(sizeof(pthread_mutex_t));
		pthread_mutex_init(launch_queue_mutex[i], NULL);
	}

	// 2. no-hook switch.
	no_hook_thr = (bool*)dlsym(klib, "no_hook");

	// 3. Setup metadata table.
	setup_metadata();

	// 4. mutex for context synchronization.
	context_sync_mutex = (pthread_mutex_t*)malloc(sizeof(pthread_mutex_t));
	pthread_mutex_init(context_sync_mutex, NULL);
	pthread_mutex_t** context_sync_mutex_ptr = (pthread_mutex_t**)dlsym(klib, "context_sync_mutex_thr");
	*context_sync_mutex_ptr = context_sync_mutex;

	// 5. Setup event tables and mutexes.
	void* (*get_event_status_table_ptr)(void) = (void* (*)(void))dlsym(klib, "get_event_status_table_ptr");
	map<CUevent, event_status_t>** event_status_table_ptr = (map<CUevent, event_status_t>**)get_event_status_table_ptr();
	*event_status_table_ptr = new map<CUevent, event_status_t>();
	event_status_table = *event_status_table_ptr;

	void* (*get_event_instance_table_ptr)(void) = (void* (*)(void))dlsym(klib, "get_event_instance_table_ptr");
	map<CUevent, event_instance_t*>** event_instance_table_ptr = (map<CUevent, event_instance_t*>**)get_event_instance_table_ptr();
	*event_instance_table_ptr = new map<CUevent, event_instance_t*>();
	event_instance_table = *event_instance_table_ptr;

	pthread_mutex_t** event_status_table_mutex_ptr = (pthread_mutex_t**)dlsym(klib, "event_status_table_mutex");
	*event_status_table_mutex_ptr = (pthread_mutex_t*)malloc(sizeof(pthread_mutex_t));
	event_status_table_mutex = *event_status_table_mutex_ptr;
	pthread_mutex_init(event_status_table_mutex, NULL);

	pthread_mutex_t** event_instance_table_mutex_ptr = (pthread_mutex_t**)dlsym(klib, "event_instance_table_mutex");
	*event_instance_table_mutex_ptr = (pthread_mutex_t*)malloc(sizeof(pthread_mutex_t));
	event_instance_table_mutex = *event_instance_table_mutex_ptr;
	pthread_mutex_init(event_instance_table_mutex, NULL);

}

/*
	create default streams for each threads.
	the last thread gets the highest priority, although new launch queue creation ignores it;
	and no OS-side scheduler priority is reflected on (Since scheduler is round-robin).
	
*/
void create_default_streams() {
	int* lp = (int*)malloc(sizeof(int));
	int* hp = (int*)malloc(sizeof(int));

	cudaDeviceGetStreamPriorityRange(lp, hp);

	for(int i = 0; i < THREAD_NUM - 1; i++) {
		cudaStreamCreateWithPriority(&default_queue[i]->inner_stream, cudaStreamNonBlocking, *lp);
	}
	cudaStreamCreateWithPriority(&default_queue[THREAD_NUM - 1]->inner_stream, cudaStreamNonBlocking, *hp - 1);
	cudaStreamCreateWithPriority(&metadata_pass_stream, cudaStreamNonBlocking, *hp);

	free(lp);
	free(hp);

}

/*
	call initial_wrapper_run() and initial_nothing_run() to assign
	wrapper256() (and more later!), do_nothing to variables at libsmctrl.c.

	+ call assign_hash_insert() to assign hash insert function to libsmctrl.
*/
void assign_launch() {
	if(NO_WRAPPER != 1) {
		libsmctrl_false_launch_callback();
		callback_mode = 0;
		initial_wrapper_run();
		callback_mode = 2;
		initial_kernels_run();
		callback_mode = 1;
	}
	*no_hook_thr = false;
}



/*
	for now, the scheduler runs in round-robin fashion.
	no priority, just running.
*/
void* scheduler(void* scarg) {
    scheduler_arg* args = (scheduler_arg*)scarg;
    CUresult context_status = cuCtxSetCurrent(args->context);
    if (context_status != CUDA_SUCCESS) {
        fprintf(stderr, "Cannot bind scheduler CUDA context: %d\n", (int)context_status);
        std::exit(EXIT_FAILURE);
    }

	int turn = 0;
    pthread_mutex_lock(&start_mutex);
    ready = true;
    pthread_cond_broadcast(&start_cond);
    pthread_mutex_unlock(&start_mutex);
    fprintf(stderr, "scheduler init...\n");

    while (true) {
		// We assume that clients finish all of their submitted job before returning.
		// TODO: track the client who is done,
		// 		 and reap the resources used by them.
        if (clients_done.load() == THREAD_NUM) {
            return nullptr;
        }

		/*
			Process of release queues.
			reap every possible event in the release queue, and call hash_delete.
			TODO: make this lightweight.
		*/
		if(NO_WRAPPER != 1) {
			for(int i = 0; i < RELEASE_QUEUE_LENGTH; i++) {
			if(release_queue[i].key != 0) {
				if(cudaEventQuery(release_queue[i].event) == cudaSuccess) {
					if(!release_queue[i].reaped) hash_delete(release_queue[i].key);
					cudaEventDestroy(release_queue[i].event);
					release_queue[i].key = 0;
            		release_queue[i].event = 0;
            		release_queue[i].reaped = false;
					
				}
			}
			
			}

		}

		/*
			Process of stream(and event?) reapers.
			rotate around all launch queue and reap the stream with empty queue and destroy = true.
		*/
		for(int i = 0; i < THREAD_NUM; i++) {
			pthread_mutex_lock(launch_queue_mutex[i]);
			for(auto it = (*launch_queue[i]).begin(); it != (*launch_queue[i]).end(); ) {
				pthread_mutex_lock(&((*it)->work_queue_mutex));
				if((*it)->work_queue.empty() && (*it)->destroy) {
					actual_cuStreamDestroy((*it)->inner_stream);
					delete *it;
					it = (*launch_queue[i]).erase(it);
				} else {
					pthread_mutex_unlock(&((*it)->work_queue_mutex));
					it++;
				}
			}
			pthread_mutex_unlock(launch_queue_mutex[i]);
		}

		/*
			Process of operation queues.
		*/
		for(int i = 0; i < THREAD_NUM; i++) {
			pthread_mutex_lock(&operation_queue[i]->work_queue_mutex);
			if(!operation_queue[i]->work_queue.empty()) {
				operation orecord = (operation_queue[i]->work_queue).front();
				pthread_mutex_unlock(&operation_queue[i]->work_queue_mutex);

				switch(orecord.type) {

					case OP_STREAM_CREATE: {
						operation_stream_create o_create = orecord.data.o_stream_create; 
						
						launch_queue_t* new_launch_queue = new launch_queue_t();
						pthread_mutex_init(&new_launch_queue->work_queue_mutex, NULL);
						actual_cuStreamCreate(&new_launch_queue->inner_stream, o_create.Flags);
						new_launch_queue->pseudo_stream_num = new_launch_queue->inner_stream;
						new_launch_queue->destroy = false;

						pthread_mutex_lock(launch_queue_mutex[o_create.client_idx]);
						launch_queue[o_create.client_idx]->push_back(new_launch_queue);
						pthread_mutex_unlock(launch_queue_mutex[o_create.client_idx]);

						*o_create.stream_num = new_launch_queue->pseudo_stream_num;
					}
					break;

					case OP_STREAM_DESTROY: {
						operation_stream_destroy o_destroy = orecord.data.o_stream_destroy; 

						launch_queue_t* target_queue = NULL;
						pthread_mutex_lock(launch_queue_mutex[o_destroy.client_idx]);
						for(launch_queue_t* elem : *launch_queue[o_destroy.client_idx]) {
							pthread_mutex_lock(&elem->work_queue_mutex);
								if(elem->pseudo_stream_num == o_destroy.hStream) {
								target_queue = elem;
								pthread_mutex_unlock(&elem->work_queue_mutex);
								break;
							}
							pthread_mutex_unlock(&elem->work_queue_mutex);
						}
						pthread_mutex_unlock(launch_queue_mutex[o_destroy.client_idx]);

						// TODO: may need to pass state if such stream does not exist!
						if(target_queue != NULL) {
							pthread_mutex_lock(&target_queue->work_queue_mutex);
							target_queue->destroy = true;
							pthread_mutex_unlock(&target_queue->work_queue_mutex);
						}

					}
					break;

					case OP_EVENT_CREATE: {
						operation_event_create o_create = orecord.data.o_event_create; 

						CUevent pseudo_event_num = (CUevent)event_count++;
						event_status_t status = {o_create.Flags};

						pthread_mutex_lock(event_status_table_mutex);
						(*event_status_table).insert({pseudo_event_num, status});
						pthread_mutex_unlock(event_status_table_mutex);

						*o_create.event_num = pseudo_event_num;
					}
					break;

					case OP_EVENT_DESTROY: {
						operation_event_destroy o_destroy = orecord.data.o_event_destroy; 

						pthread_mutex_lock(event_status_table_mutex);
						(*event_status_table).erase(o_destroy.hEvent);
						pthread_mutex_unlock(event_status_table_mutex);
					}
					break;

					case OP_OTHERS:
					default:
					fprintf(stderr, "Error: unknown operation record type\n");
                    std::exit(EXIT_FAILURE);
				}

				pthread_mutex_lock(&operation_queue[i]->work_queue_mutex);
				operation_queue[i]->work_queue.pop();
			}
			pthread_mutex_unlock(&operation_queue[i]->work_queue_mutex);

		}

		

        
		/*
			Process of default & supplementary launch queues.
		*/
		// checks default queue & launch queue of 'turn'.
		// pop one from one queue, then launch it.
		launch_queue_t* target_queue = NULL;
		bool is_default = false;

		pthread_mutex_lock(&default_queue[turn]->work_queue_mutex);
		if(!(default_queue[turn]->work_queue.empty())) {
			target_queue = default_queue[turn];
		}
		pthread_mutex_unlock(&default_queue[turn]->work_queue_mutex);


		if(target_queue == NULL) {
			pthread_mutex_lock(launch_queue_mutex[turn]);
			for(launch_queue_t* elem : *launch_queue[turn]) {
				pthread_mutex_lock(&elem->work_queue_mutex);
				if(!elem->work_queue.empty()) {
					target_queue = elem;
					pthread_mutex_unlock(&elem->work_queue_mutex);
					break;
				}
				pthread_mutex_unlock(&elem->work_queue_mutex);
			}
			pthread_mutex_unlock(launch_queue_mutex[turn]);
		}

		if(target_queue != NULL) {
			// We should delay popping until the end of the execution,
			// otherwise the client will proceed and may invaildate some arguments.
			pthread_mutex_lock(&target_queue->work_queue_mutex);
			queue_record qrecord = (target_queue->work_queue).front();
			pthread_mutex_unlock(&target_queue->work_queue_mutex);

			bool pop_next = true;

			switch(qrecord.type) {

                case RECORD_CUDAMALLOC: {
                    record_cudaMalloc record = qrecord.data.r_cudaMalloc;
                    *record.status = actual_cudaMallocAsync(record.devPtr, record.size, target_queue->inner_stream);
                }
				break;

				case RECORD_CUDAMALLOCASYNC: {
					fprintf(stderr, "Error: cudaAsync APIs are to be resolved with non-Async APIs!\n");
					std::exit(-1);
				}
				break;

                case RECORD_CUMEMALLOC: {
                    record_cuMemAlloc record = qrecord.data.r_cuMemAlloc;
                    *record.status = actual_cuMemAlloc(record.dptr, record.bytesize);
                }
                break;

                case RECORD_CUMEMALLOCHOST: {
                    record_cuMemAllocHost record = qrecord.data.r_cuMemAllocHost;
                    *record.status = actual_cuMemAllocHost(record.pp, record.bytesize);
                }
                break;

                case RECORD_CUMEMHOSTALLOC: {
                    record_cuMemHostAlloc record = qrecord.data.r_cuMemHostAlloc;
                    *record.status = actual_cuMemHostAlloc(record.pp, record.bytesize, record.flags);
                }
                break;

                case RECORD_CUMEMFREE: {
                    record_cuMemFree record = qrecord.data.r_cuMemFree;
                    *record.status = actual_cuMemFree(record.dptr);
                }
                break;

                case RECORD_CUMEMFREEHOST: {
                    record_cuMemFreeHost record = qrecord.data.r_cuMemFreeHost;
                    *record.status = actual_cuMemFreeHost(record.p);
                }
                break;

				case RECORD_CULAUNCHKERNEL: {
					record_cuLaunchKernel record = qrecord.data.r_cuLaunchKernel;
					launch_lidx = record.lidx;
					launch_hidx = record.hidx;
					launch_signal = 1;

					cudaEvent_t launch_finish_event;
					cudaEventCreateWithFlags(&launch_finish_event, cudaEventDisableTiming);
					
					last_client = turn;

					CUresult result;
	
					pthread_mutex_lock(context_sync_mutex);
					result = (*actual_cuLaunchKernel)(record.f, record.gridDimX, record.gridDimY, record.gridDimZ, record.blockDimX, record.blockDimY, record.blockDimZ, record.sharedMemBytes, target_queue->inner_stream, record.kernelParams, record.extra);
					if(result != CUDA_SUCCESS) {
						fprintf(stderr, "kernel launch error : %d\n", result);
						std::exit(1);
					}
					if(NO_WRAPPER != 1) {
						hash_insert(last_key, last_metadata);
					}
					pthread_mutex_unlock(context_sync_mutex);
					
					cudaEventRecord(launch_finish_event, target_queue->inner_stream);
					if(NO_WRAPPER != 1) {
						release_queue_insert(last_key, launch_finish_event);
					}
					// fprintf(stderr, "scheduler finish submitting job of #%d: function = %ld, lidx = %d\n", turn, (uint64_t)record.f, record.lidx);

				}
				break;

				case RECORD_CULAUNCHKERNELEX: {
					record_cuLaunchKernelEx record = qrecord.data.r_cuLaunchKernelEx;
					launch_lidx = record.lidx;
					launch_hidx = record.hidx;
					launch_signal = 1;

					cudaEvent_t launch_finish_event;
					cudaEventCreateWithFlags(&launch_finish_event, cudaEventDisableTiming);
					
					last_client = turn;

					CUresult result;
					pthread_mutex_lock(context_sync_mutex);
					record.config.hStream = (CUstream)target_queue->inner_stream;
					result = (*actual_cuLaunchKernelEx)(&(record.config), record.f, record.kernelParams, record.extra);
					if(result != CUDA_SUCCESS) {
						fprintf(stderr, "kernelEx launch error : %d\n", result);
						std::exit(1);
					}
					if(NO_WRAPPER != 1) {
						hash_insert(last_key, last_metadata);
					}
					pthread_mutex_unlock(context_sync_mutex);
					
					cudaEventRecord(launch_finish_event, target_queue->inner_stream);
					if(NO_WRAPPER != 1) {
						release_queue_insert(last_key, launch_finish_event);
					}
					// fprintf(stderr, "scheduler finish submitting job of #%d: function = %ld, lidx = %d\n", turn, (uint64_t)record.f, record.lidx);

				}
				break;

				case RECORD_CUDAEVENT: {
					record_cudaEvent record_event = qrecord.data.r_cudaEvent;
					// fprintf(stderr, "event recorded for #%d\n", turn);
					if (cudaEventRecord(record_event.event, target_queue->inner_stream) != cudaSuccess) {
                        // fprintf(stderr, "Scheduler event record failed\n");
                        std::exit(EXIT_FAILURE);
                    }
				}
				break;

				case RECORD_CUDAMEMSET: {
					record_cudaMemset record_event = qrecord.data.r_cudaMemset;

					if (actual_cudaMemsetAsync(record_event.devPtr, record_event.value, record_event.count, target_queue->inner_stream) != cudaSuccess) {
                        fprintf(stderr, "Scheduler memset record failed\n");
                        std::exit(EXIT_FAILURE);
                    }
				}
				break;

				case RECORD_CUDAMEMSETASYNC: {
					fprintf(stderr, "Error: cudaAsync APIs are to be resolved with non-Async APIs!\n");
					std::exit(-1);
				}
				break;

				case RECORD_CUDAMEMCPY: {
					record_cudaMemcpy record_event = qrecord.data.r_cudaMemcpy;

					if (actual_cudaMemcpyAsync(record_event.dst, record_event.src, record_event.count, record_event.kind, target_queue->inner_stream) != cudaSuccess) {
                        fprintf(stderr, "Scheduler memcpy record failed\n");
                        std::exit(EXIT_FAILURE);
                    }
				}
				break;

				case RECORD_CUDAMEMCPYASYNC: {
					fprintf(stderr, "Error: cudaAsync APIs are to be resolved with non-Async APIs!\n");
					std::exit(-1);
				}
				break;

				case RECORD_CUEVENTRECORD: {
					record_cuEventRecord record_eventrecord = qrecord.data.r_cuEventRecord;
					bool found = false;
					event_status_t status;
					
					pthread_mutex_lock(event_status_table_mutex);
					auto it = (*event_status_table).find(record_eventrecord.hEvent);
					if(it != (*event_status_table).end()) {
						found = true;
						status = it->second;
					}
					pthread_mutex_unlock(event_status_table_mutex);

					if(found) {
						CUevent inner_event;
						actual_cuEventCreate(&inner_event, status.Flags);
						actual_cuEventRecord(inner_event, target_queue->inner_stream);

						pthread_mutex_lock(event_instance_table_mutex);
						pthread_mutex_lock(&(record_eventrecord.event_instance->mutex));
						record_eventrecord.event_instance->inner_event = inner_event;
						record_eventrecord.event_instance->done = true;

						// delete the event_instance if the condition is met.
						auto it = (*event_instance_table).find(record_eventrecord.hEvent);
						if(record_eventrecord.event_instance->count == 0 && it->second != record_eventrecord.event_instance) {
							// TODO: destroy the inner event.
							pthread_mutex_unlock(&(record_eventrecord.event_instance->mutex));
							free(record_eventrecord.event_instance);

						} else {
							pthread_mutex_unlock(&(record_eventrecord.event_instance->mutex));
						}
						pthread_mutex_unlock(event_instance_table_mutex);
					}

					
					
				}
				break;

				case RECORD_CUSTREAMWAITEVENT: {
					record_cuStreamWaitEvent record_waitrecord = qrecord.data.r_cuStreamWaitEvent;
					pthread_mutex_lock(event_instance_table_mutex);
					pthread_mutex_lock(&record_waitrecord.event_instance->mutex);
					if(record_waitrecord.event_instance->done) {
						actual_cuStreamWaitEvent(target_queue->inner_stream, record_waitrecord.event_instance->inner_event, record_waitrecord.Flags);
						record_waitrecord.event_instance->count -= 1;

						auto it = (*event_instance_table).find(record_waitrecord.hEvent);
						if(record_waitrecord.event_instance->count == 0 && it->second != record_waitrecord.event_instance) {
							// TODO: destroy the inner event.
							pthread_mutex_unlock(&record_waitrecord.event_instance->mutex);
							free(record_waitrecord.event_instance);
						} else {
							pthread_mutex_unlock(&record_waitrecord.event_instance->mutex);
						}
					} else {
						pop_next = false;
						pthread_mutex_unlock(&record_waitrecord.event_instance->mutex);
					}
					pthread_mutex_unlock(event_instance_table_mutex);
				}
				break;

				default:
				fprintf(stderr, "Error: unknown record type\n");
                    std::exit(EXIT_FAILURE);
			}

			if(pop_next) {
				pthread_mutex_lock(&target_queue->work_queue_mutex);
				(target_queue->work_queue).pop();
				pthread_mutex_unlock(&target_queue->work_queue_mutex);
			}
		}
		turn = (turn + 1) % THREAD_NUM;
	}

	return nullptr;
	
}

int main(int argc, char** argv) {

	// create N client threads and 1 scheduler thread.
	pthread_t threads[THREAD_NUM + 1];

	// data structure used for N client threads.
	arg_t args[THREAD_NUM];
    if (argc == 2 && std::string(argv[1]) == "--list") { testcase::list(); return 0; }
    if (argc != 1 && argc != 2 && argc != THREAD_NUM + 1) {
        fprintf(stderr, "Usage: %s [name[:size[:iterations[:work[:seed]]]]]\n"
                        "Supply one workload for all clients, or exactly %d specs.\n", argv[0], THREAD_NUM);
        return 2;
    }
    try {
        for (int i = 0; i < THREAD_NUM; ++i) {
            const char* spec = argc == 1 ? "coverage" : argv[argc == 2 ? 1 : i + 1];
            args[i].selection = testcase::parse(spec);
            args[i].result = {false, "Not run"};
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what()); return 2;
    }

	size_t scheduler_idx = THREAD_NUM;

	printf("starting...\n");

	// register real kernel functions.
	register_functions();

	printf("register_functions done.\n");

	// setup variables that is from hooking.cpp.
	variables_setup();

	printf("variables_setup done.\n");

	// create THREAD_NUM default streams.
	create_default_streams();
	
	printf("create_default_streams done.\n");

	// Kernel Launch of wrapper and idle kernel, to assign wrapper kernel and idle kernel.
	// These launches should not be hooked.
	assign_launch();

	printf("assign_launch done.\n");

    // Capture the context that owns the streams and metadata before starting clients.
    scheduler_arg scarg = {};
    CUresult context_status = cuCtxGetCurrent(&scarg.context);
    if (context_status != CUDA_SUCCESS || scarg.context == NULL) {
        fprintf(stderr, "Cannot obtain main CUDA context: status=%d, context=%p\n",
                (int)context_status, (void*)scarg.context);
        return EXIT_FAILURE;
    }



	// create [num] threads to run kernel.
	// each thread gets arguments.
	printf("creating clients...\n");
	for(int i = 0; i < THREAD_NUM; i++) {
		if (pthread_create(&threads[i], NULL, thread_wrapper, &args[i]) != 0) {
            fprintf(stderr, "Client creation failed\n"); std::exit(EXIT_FAILURE);
        }
		printf("created thread %d: id %ld\n", i, threads[i]);
	}

	// setup of thread_ids is done here.
	pthread_t** tids = (pthread_t**)dlsym(klib, "thread_ids");
	*tids = (pthread_t*)malloc(THREAD_NUM * sizeof(pthread_t));
	for (int i = 0; i < THREAD_NUM; i++) {
		(*tids)[i] = threads[i];
	}

	// create scheduler.
	printf("creating scheduler...\n");
	if (pthread_create(&threads[scheduler_idx], NULL, scheduler, &scarg) != 0) {
        fprintf(stderr, "Scheduler creation failed\n"); std::exit(EXIT_FAILURE);
    }
	printf("created scheduler: id %ld\n", threads[scheduler_idx]);

	// join everything.
	for(int i = 0; i < THREAD_NUM + 1; i++) {
		pthread_join(threads[i], NULL);
	}
	printf("launch complete.\n");

    bool passed = true;
    for (int i = 0; i < THREAD_NUM; ++i) {
        const auto& result = args[i].result;
        printf("client %d %s: %s: %s\n", i, args[i].selection.entry->name,
               result.passed ? "PASS" : "FAIL", result.message.c_str());
        passed &= result.passed;
    }
    return passed ? 0 : 1;
}
