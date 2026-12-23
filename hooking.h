
#define NO_WRAPPER 0

#define THREAD_NUM 9

enum operation_type {
	OP_STREAM_CREATE,
	OP_STREAM_DESTROY,
	OP_EVENT_CREATE,
	OP_EVENT_DESTROY,
	OP_OTHERS
};

typedef struct operation_stream_create {
	size_t client_idx;
	unsigned int Flags;
	CUstream* stream_num;
} operation_stream_create;

typedef struct operation_stream_destroy {
	size_t client_idx;
	CUstream hStream;
} operation_stream_destroy;

typedef struct operation_event_create {
	unsigned int Flags;
	CUevent* event_num;
} operation_event_create;

typedef struct operation_event_destroy {
	CUevent hEvent;
} operation_event_destroy;

union operation_data {
	operation_stream_create o_stream_create;
	operation_stream_destroy o_stream_destroy;
	operation_event_create o_event_create;
	operation_event_destroy o_event_destroy;

	operation_data() {}
	~operation_data(){};
};

typedef struct operation {
	enum operation_type type;
	union operation_data data;
} operation;

typedef struct operation_queue_t {
	std::queue<operation> work_queue;
	pthread_mutex_t work_queue_mutex;
} operation_queue_t;

enum record_type {
	RECORD_CULAUNCHKERNEL,
	RECORD_CULAUNCHKERNELEX,
	RECORD_CUDAEVENT,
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
	
	RECORD_CUEVENTRECORD,
	RECORD_CUSTREAMWAITEVENT,
	
	RECORD_OTHERS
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

typedef struct record_cudaEvent {
	cudaEvent_t event;
} record_cudaEvent;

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

typedef struct event_instance_t {
	CUevent inner_event;
	CUevent pseudo_event_num; // DIFFERENT from inner_event;
	pthread_mutex_t mutex;
	int count;
	bool done;
} event_instance_t;

typedef struct record_cuEventRecord {
	CUevent hEvent;
	event_instance_t* event_instance;
} record_cuEventRecord;

typedef struct record_cuStreamWaitEvent {
	CUevent hEvent;
	unsigned int Flags;
	event_instance_t* event_instance;
} record_cuStreamWaitEvent;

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
	record_cudaEvent r_cudaEvent;
	record_cudaMemset r_cudaMemset;
	record_cudaMemsetAsync r_cudaMemsetAsync;
	record_cudaMemcpy r_cudaMemcpy;
	record_cudaMemcpyAsync r_cudaMemcpyAsync;
	record_cuEventRecord r_cuEventRecord;
	record_cuStreamWaitEvent r_cuStreamWaitEvent;
	

	record_data() {}
	~record_data(){};
};

typedef struct queue_record {
	enum record_type type;
	union record_data data;
} queue_record;


typedef struct launch_queue_t {
	CUstream inner_stream;
	CUstream pseudo_stream_num; // Currently same as inner_stream;
	bool destroy; // used for asyncronous destroy.
	std::queue<queue_record> work_queue;
	pthread_mutex_t work_queue_mutex;
} launch_queue_t;

typedef struct event_status_t {
	unsigned int Flags;

} event_status_t;

