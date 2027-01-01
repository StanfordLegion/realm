/*
 * Copyright 2026 Stanford University, NVIDIA Corporation
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// C-only header for Realm - mostly includes typedefs right now,
//  but may be expanded to provide C bindings for the Realm API

#ifndef REALM_C_H
#define REALM_C_H

#include "realm/realm_config.h"

#ifndef LEGION_USE_PYTHON_CFFI
// for size_t
#include <stddef.h>
// TODO: Fix me, use dllimport / visibility from realm_exports.h
#define REALM_EXPORT REALM_PUBLIC_API
#else
#define REALM_EXPORT
#endif // LEGION_USE_PYTHON_CFFI

// for uint64_t
#include <stdint.h>

#if defined(_WIN32)
// Force a specific calling convention for function pointers
#define REALM_FNPTR __stdcall
#else
#define REALM_FNPTR
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct realm_runtime_st;
typedef struct realm_runtime_st *realm_runtime_t;

struct realm_profiling_request_set_st;
typedef struct realm_profiling_request_set_st *realm_profiling_request_set_t;

struct realm_processor_query_st;
typedef struct realm_processor_query_st *realm_processor_query_t;

struct realm_memory_query_st;
typedef struct realm_memory_query_st *realm_memory_query_t;

struct realm_sparsity_handle_st;
typedef struct realm_sparsity_handle_st *realm_sparsity_handle_t;

typedef unsigned long long realm_id_t;
typedef realm_id_t realm_event_t;
typedef realm_id_t realm_user_event_t;
typedef realm_id_t realm_processor_t;
typedef realm_id_t realm_memory_t;
typedef realm_id_t realm_region_instance_t;
#define IDFMT "%llx" // TODO: name it to REALM_IDFMT

typedef unsigned int realm_address_space_t;
typedef unsigned realm_task_func_id_t;
typedef int realm_reduction_op_id_t;
typedef int realm_custom_serdez_id_t;
typedef unsigned realm_event_gen_t;
typedef int realm_field_id_t;
typedef unsigned long long realm_barrier_timestamp_t;

typedef struct realm_barrier_t {
  realm_event_t id;
  realm_barrier_timestamp_t timestamp;
} realm_barrier_t;

// type of external resource
typedef enum realm_external_resource_type_enum
{
  REALM_EXTERNAL_RESOURCE_TYPE_CUDA_MEMORY = 0, // the external resource is a cuda memory
  REALM_EXTERNAL_RESOURCE_TYPE_SYSTEM_MEMORY, // the external resource is a system memory
  REALM_EXTERNAL_RESOURCE_TYPE_NUM,
  REALM_EXTERNAL_RESOURCE_TYPE_MAX = 0x7fffffffULL,
} realm_external_resource_type_t;

// cuda memory external resource
typedef struct realm_external_cuda_memory_resource_st {
  int cuda_device_id; // the cuda device id
  const void *base;   // the base address of the cuda memory
  size_t size;        // the size of the cuda memory
  int read_only;      // whether the cuda memory is read only
} realm_external_cuda_memory_resource_t;

// system memory external resource
typedef struct realm_external_system_memory_resource_st {
  const void *base; // the base address of the system memory
  size_t size;      // the size of the system memory
  int read_only;    // whether the system memory is read only
} realm_external_system_memory_resource_t;

// the struct of different types of external resource
typedef struct realm_external_resource_st {
  realm_external_resource_type_t type;
  union {
    realm_external_cuda_memory_resource_t cuda_memory;
    realm_external_system_memory_resource_t system_memory;
  } resource;
} realm_external_resource_t;

typedef void *realm_coord_t;

// data type range of realm region instance coordinate
typedef enum realm_coord_type_enum
{
  REALM_COORD_TYPE_LONG_LONG = 0, // the coordinate range is long long
  REALM_COORD_TYPE_INT,           // the coordinate range is int
  REALM_COORD_TYPE_NUM,
  REALM_COORD_TYPE_MAX = 0x7fffffffULL,
} realm_coord_type_t;

// Currently, we only support dense index space
typedef struct realm_index_space_t {
  realm_coord_t lower_bound;
  realm_coord_t upper_bound;
  size_t num_dims;
  realm_coord_type_t coord_type;
} realm_index_space_t;

// data type of region instance create params
typedef struct realm_region_instance_create_params_t {
  realm_memory_t memory;                // the memory where the region instance is created
  realm_coord_t lower_bound;            // the lower bound of the region instance
  realm_coord_t upper_bound;            // the upper bound of the region instance
  size_t num_dims;                      // the number of dimensions of the region instance
  realm_coord_type_t coord_type;        // the data type of the coordinate
  realm_sparsity_handle_t sparsity_map; // the sparsity map of the region instance
  realm_field_id_t *field_ids;          // the field ids of the region instance
  size_t *field_sizes;                  // the field sizes of the region instance
  size_t num_fields;                    // the number of fields of the region instance
  size_t block_size;                    // the block size of the region instance
  const realm_external_resource_t *external_resource; // the external resource of the
                                                      // region instance
} realm_region_instance_create_params_t;

typedef struct realm_copy_src_dst_field_t {
  realm_region_instance_t inst; // the region instance to be copied
  realm_field_id_t field_id;    // the field id of the field to be copied
  size_t size;                  // the size of the field to be copied
} realm_copy_src_dst_field_t;

typedef struct realm_region_instance_copy_params_t {
  realm_copy_src_dst_field_t *srcs;     // the source fields to be copied
  realm_copy_src_dst_field_t *dsts;     // the destination fields to be copied
  size_t num_fields;                    // the number of fields to be copied
  realm_coord_t lower_bound;            // the lower bound of the region instance
  realm_coord_t upper_bound;            // the upper bound of the region instance
  size_t num_dims;                      // the number of dimensions of the region instance
  realm_coord_type_t coord_type;        // the data type of the coordinate
  realm_sparsity_handle_t sparsity_map; // the sparsity map of the region instance
} realm_region_instance_copy_params_t;

#define REALM_NO_PROC ((realm_processor_t)0ULL)
#define REALM_NO_MEM ((realm_memory_t)0ULL)
#define REALM_NO_EVENT ((realm_event_t)0ULL)
#define REALM_NO_USER_EVENT ((realm_user_event_t)0ULL)
#define REALM_NO_INST ((realm_region_instance_t)0ULL)
#ifdef __cplusplus
#define REALM_NO_BARRIER (realm_barrier_t{REALM_NO_EVENT, 0ULL})
#else
#define REALM_NO_BARRIER ((realm_barrier_t){REALM_NO_EVENT, 0ULL})
#endif

#define REALM_BARRIER_MAX_PHASES                                                         \
  (((realm_event_gen_t)1U << REALM_EVENT_GENERATION_BITS) - 1U)

#define REALM_TASK_ID_PROCESSOR_NOP ((realm_task_func_id_t)0U)
#define REALM_TASK_ID_PROCESSOR_INIT ((realm_task_func_id_t)1U)
#define REALM_TASK_ID_PROCESSOR_SHUTDOWN ((realm_task_func_id_t)2U)
#define REALM_TASK_ID_FIRST_AVAILABLE ((realm_task_func_id_t)4U)

#define REALM_WAIT_INFINITE ((int64_t)INT64_MIN)

typedef enum realm_register_task_flags
{
  REALM_REGISTER_TASK_DEFAULT = 0x0ULL,
  REALM_REGISTER_TASK_GLOBAL = 0x1ULL,
  REALM_REGISTER_TASK_NUM,
  REALM_REGISTER_TASK_MAX = 0x7fffffffULL,
} realm_register_task_flags_t;

typedef enum realm_processor_attr_enum
{
  REALM_PROCESSOR_ATTR_KIND = 0x0ULL,
  REALM_PROCESSOR_ATTR_ADDRESS_SPACE,
  REALM_PROCESSOR_ATTR_NUM,
  REALM_PROCESSOR_ATTR_MAX = 0xFFFFFFFFFFFFFFFFULL,
} realm_processor_attr_t;

typedef enum realm_memory_attr_enum
{
  REALM_MEMORY_ATTR_KIND = 0x0ULL,
  REALM_MEMORY_ATTR_ADDRESS_SPACE,
  REALM_MEMORY_ATTR_CAPACITY,
  REALM_MEMORY_ATTR_NUM,
  REALM_MEMORY_ATTR_MAX = 0xFFFFFFFFFFFFFFFFULL,
} realm_memory_attr_t;

typedef enum realm_runtime_attr_enum
{
  REALM_RUNTIME_ATTR_ADDRESS_SPACE = 0x0ULL, // The total number of address spaces
  REALM_RUNTIME_ATTR_LOCAL_ADDRESS_SPACE,    // The address space of the current process
  REALM_RUNTIME_ATTR_NUM,
  REALM_RUNTIME_ATTR_MAX = 0xFFFFFFFFFFFFFFFFULL,
} realm_runtime_attr_t;

typedef enum realm_region_instance_attr_enum
{
  REALM_REGION_INSTANCE_ATTR_MEMORY = 0x0ULL, // The memory of the region instance
  REALM_REGION_INSTANCE_ATTR_NUM,
  REALM_REGION_INSTANCE_ATTR_MAX = 0xFFFFFFFFFFFFFFFFULL,
} realm_region_instance_attr_t;

typedef struct realm_region_instance_attr_value_t {
  realm_region_instance_attr_t type;
  union {
    realm_memory_t memory;
  } value;
} realm_region_instance_attr_value_t;

// Different Processor types
// clang-format off
#define REALM_PROCESSOR_KINDS(__op__) \
  __op__(NO_KIND, "") \
  __op__(TOC_PROC, "Throughput core") \
  __op__(LOC_PROC, "Latency core") \
  __op__(UTIL_PROC, "Utility core") \
  __op__(IO_PROC, "I/O core") \
  __op__(PROC_GROUP, "Processor group") \
  __op__(PROC_SET, "Set of Processors for OpenMP/Kokkos etc.") \
  __op__(OMP_PROC, "OpenMP (or similar) thread pool") \
  __op__(PY_PROC, "Python interpreter")
// clang-format on

typedef enum realm_processor_kind_t
{
#define C_ENUMS(name, desc) name,
  REALM_PROCESSOR_KINDS(C_ENUMS)
#undef C_ENUMS
} realm_processor_kind_t;

// Different Memory types
// clang-format off
#define REALM_MEMORY_KINDS(__op__) \
  __op__(NO_MEMKIND, "") \
  __op__(GLOBAL_MEM, "Guaranteed visible to all processors on all nodes (e.g. GASNet memory, universally slow)") \
  __op__(SYSTEM_MEM, "Visible to all processors on a node") \
  __op__(REGDMA_MEM, "Registered memory visible to all processors on a node, can be a target of RDMA") \
  __op__(SOCKET_MEM, "Memory visible to all processors within a node, better performance to processors on same socket") \
  __op__(Z_COPY_MEM, "Zero-Copy memory visible to all CPUs within a node and one or more GPUs") \
  __op__(GPU_FB_MEM, "Framebuffer memory for one GPU and all its SMs") \
  __op__(DISK_MEM, "Disk memory visible to all processors on a node") \
  __op__(HDF_MEM, "HDF memory visible to all processors on a node") \
  __op__(FILE_MEM, "file memory visible to all processors on a node") \
  __op__(LEVEL3_CACHE, "CPU L3 Visible to all processors on the node, better performance to processors on same socket") \
  __op__(LEVEL2_CACHE, "CPU L2 Visible to all processors on the node, better performance to one processor") \
  __op__(LEVEL1_CACHE, "CPU L1 Visible to all processors on the node, better performance to one processor") \
  __op__(GPU_MANAGED_MEM, "Managed memory that can be cached by either host or GPU") \
  __op__(GPU_DYNAMIC_MEM, "Dynamically-allocated framebuffer memory for one GPU and all its SMs")
// clang-format on

typedef enum realm_memory_kind_t
{
#define C_ENUMS(name, desc) name,
  REALM_MEMORY_KINDS(C_ENUMS)
#undef C_ENUMS
} realm_memory_kind_t;

// file modes - to be removed soon
typedef enum realm_file_mode_t
{
  REALM_FILE_READ_ONLY,
  REALM_FILE_READ_WRITE,
  REALM_FILE_CREATE,
  // These are deprecated but maintained for backwards compatibility
  LEGION_FILE_READ_ONLY = REALM_FILE_READ_ONLY,
  LEGION_FILE_READ_WRITE = REALM_FILE_READ_WRITE,
  LEGION_FILE_CREATE = REALM_FILE_CREATE,
} realm_file_mode_t;

typedef struct realm_affinity_details_t {
  unsigned bandwidth; // in MB/s
  unsigned latency;   // in nanoseconds
} realm_affinity_details_t;

// Prototype for a Realm task
typedef void(REALM_FNPTR *realm_task_pointer_t)(const void * /*data*/, size_t /*datalen*/,
                                                const void * /*userdata*/,
                                                size_t /*userlen*/,
                                                realm_processor_t /*proc_id*/);

// error code
typedef enum realm_status_enum
{
  // To comply with other C libraries, we use 0 for success, negative numbers for errors
  REALM_SUCCESS = 0,
  REALM_ERROR = -1,
  REALM_ERROR_INVALID_PARAMETER = -2,
  REALM_ARGUMENT_ERROR_WITH_EXTRA_FLAGS =
      -1000, // this is a soft error, the caller will expect to receive correct results
  REALM_ARGUMENT_ERROR_UNKNOWN_INTEGER = -1001,
  REALM_ARGUMENT_ERROR_UNKNOWN_INTEGER_UNIT = -1002,
  REALM_ARGUMENT_ERROR_MISSING_INPUT = -1003,
  REALM_ARGUMENT_ERROR_OUTPUT_STRING_TOO_SHORT = -1004,
  REALM_ARGUMENT_ERROR_METHOD_RETURN_FALSE = -1005,
  REALM_TOPOLOGY_ERROR_NO_AFFINITY = -2001,
  REALM_TOPOLOGY_ERROR_LINUX_NO_CPU_DIR = -2002,
  REALM_TOPOLOGY_ERROR_LINUX_NO_NUMA_DIR = -2003,
  REALM_TOPOLOGY_ERROR_HWLOC_INIT_FAILED = -2004,
  REALM_TOPOLOGY_ERROR_HWLOC_LOAD_TOPO_FAILED = -2005,
  REALM_TOPOLOGY_ERROR_HWLOC_TYPE_DEPTH_UNKNOWN = -2006,
  REALM_TOPOLOGY_ERROR_ENV_LOAD_FAILED = -2007,
  REALM_TOPOLOGY_ERROR_WIN32_NO_PROC_INFO = -2008,
  REALM_RUNTIME_ERROR_INVALID_RUNTIME = -3001,
  REALM_RUNTIME_ERROR_NOT_INITIALIZED = -3002,
  REALM_RUNTIME_ERROR_INVALID_ATTRIBUTE = -3003,
  REALM_RUNTIME_ERROR_INVALID_AFFINITY = -3004,
  REALM_MACHINE_ERROR_INVALID_MACHINE = -4001,
  REALM_MEMORY_ERROR_INVALID_MEMORY = -5001,
  REALM_PROCESSOR_ERROR_INVALID_PROCESSOR = -6001,
  REALM_PROCESSOR_ERROR_INVALID_PROCESSOR_KIND = -6002,
  REALM_PROCESSOR_ERROR_INVALID_ATTRIBUTE = -6003,
  REALM_PROCESSOR_ERROR_INVALID_TASK_FUNCTION = -6004,
  REALM_PROCESSOR_ERROR_OUTSIDE_TASK = -6005,
  REALM_MEMORY_ERROR_INVALID_MEMORY_KIND = -7001,
  REALM_MEMORY_ERROR_INVALID_ATTRIBUTE = -7002,
  REALM_EVENT_ERROR_INVALID_EVENT = -8001,
  REALM_PROCESSOR_QUERY_ERROR_INVALID_QUERY = -9001,
  REALM_PROCESSOR_QUERY_ERROR_INVALID_CALLBACK = -9002,
  REALM_MEMORY_QUERY_ERROR_INVALID_QUERY = -10001,
  REALM_MEMORY_QUERY_ERROR_INVALID_CALLBACK = -10002,
  REALM_ADDRESS_SPACE_INVALID = -11001,
  REALM_REGION_INSTANCE_ERROR_INVALID_DIMS = -12001,
  REALM_REGION_INSTANCE_ERROR_INVALID_FIELDS = -12002,
  REALM_REGION_INSTANCE_ERROR_INVALID_INSTANCE = -12003,
  REALM_REGION_INSTANCE_ERROR_INVALID_EVENT = -12004,
  REALM_REGION_INSTANCE_ERROR_INVALID_PARAMS = -12005,
  REALM_REGION_INSTANCE_ERROR_INVALID_COORD_TYPE = -12006,
  REALM_REGION_INSTANCE_ERROR_INVALID_ATTRIBUTE = -12007,
  REALM_EXTERNAL_RESOURCE_ERROR_INVALID_RESOURCE = -13001,
  REALM_EXTERNAL_RESOURCE_ERROR_INVALID_BASE = -13002,
  REALM_EXTERNAL_RESOURCE_ERROR_INVALID_SIZE = -13003,
  REALM_EXTERNAL_RESOURCE_ERROR_INVALID_CUDA_DEVICE_ID = -13004,
  REALM_EXTERNAL_RESOURCE_ERROR_INVALID_TYPE = -13005,
  REALM_EXTERNAL_RESOURCE_ERROR_INVALID_PARAMS = -13006,
  REALM_CUDA_ERROR_NOT_ENABLED = -14001,
  REALM_MODULE_CONFIG_ERROR_INVALID_NAME = -16001,
  REALM_MODULE_CONFIG_ERROR_NO_RESOURCE = -16002,
  REALM_MODULE_CONFIG_ERROR_INVALID_TYPE = -16003,
  REALM_BARRIER_ERROR_INVALID_BARRIER = -17001,
  REALM_BARRIER_ERROR_INVALID_ARRIVAL_COUNT = -17002,
  REALM_BARRIER_ERROR_INVALID_REDUCTION = -17003,
} realm_status_t;

typedef realm_status_t RealmStatus;

// Callback function for processor query iteration.
typedef realm_status_t(REALM_FNPTR *realm_processor_query_cb_t)(realm_processor_t /*p*/,
                                                                void * /*user_data*/);

// Callback function for memory query iteration.
typedef realm_status_t(REALM_FNPTR *realm_memory_query_cb_t)(realm_memory_t /*m*/,
                                                             void * /*user_data*/);

/**
 * @brief Returns the version of the Realm library.
 *
 * @param[out] version The version of the Realm library.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Realm
 */
realm_status_t REALM_EXPORT realm_get_library_version(const char **version);

/*
 * @defgroup Runtime Runtime API
 * @ingroup Realm
 */

/**
 * @brief Creates a new Realm runtime instance.
 *
 * @param[out] runtime A pointer to the runtime instance to be created.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Runtime
 */
realm_status_t REALM_EXPORT realm_runtime_create(realm_runtime_t *runtime);

/**
 * @brief Destroys a Realm runtime instance, please make sure all works are finished and
 * the runtime has been shutdown before destroying the runtime.
 *
 * @param runtime The runtime instance to be destroyed.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Runtime
 */
realm_status_t REALM_EXPORT realm_runtime_destroy(realm_runtime_t runtime);

/**
 * @brief Returns the current Realm runtime instance.
 *
 * @param[out] runtime A pointer to the runtime instance to be returned.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Runtime
 */
realm_status_t REALM_EXPORT realm_runtime_get_runtime(realm_runtime_t *runtime);

/**
 * @brief Creates and initializes the Realm runtime with command-line arguments.
 *
 * @param runtime A pointer to the runtime instance to be initialized.
 * @param[in,out] argc A pointer to the argument count.
 * @param[in,out] argv A pointer to the argument vector.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Runtime
 */
realm_status_t REALM_EXPORT realm_runtime_init(realm_runtime_t runtime, int *argc,
                                               char ***argv);

/**
 * @brief Shuts down the Realm runtime.
 *
 * @param runtime The runtime instance to be shut down.
 * @param wait_on An event to wait on before shutting down.
 * @param result_code The result code to return upon shutdown.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Runtime
 */
realm_status_t REALM_EXPORT realm_runtime_signal_shutdown(realm_runtime_t runtime,
                                                          realm_event_t wait_on,
                                                          int result_code);

/**
 * @brief Waits for the Realm runtime to shut down.
 *
 * @param runtime The runtime instance to wait for.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Runtime
 */
realm_status_t REALM_EXPORT realm_runtime_wait_for_shutdown(realm_runtime_t runtime);

/**
 * @brief Spawns the task registered by the task id by \p task_id on the processor given
 * by \p target_proc.  This call has special meaning for multi-process realms as all
 * processes calling this will perform a barrier and a single arbitrary process will be
 * elected to launch the task on the processor.  It is undefined if these arguments do not
 * match across all processes calls in a multi-process invocation.
 *
 * @param runtime The runtime instance to use.
 * @param target_proc The target processor for the task.
 * @param task_id The ID of the task to be spawned.
 * @param args This is a buffer of bytes of length \p arglen to be copied to the executor
 * of the given \p task_id.
 * @param arglen The length of the arguments.
 * @param wait_on An event to wait on before spawning the task.
 * @param priority The priority of the task.
 * @param[out] event An event to signal upon task completion.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Runtime
 */
realm_status_t REALM_EXPORT realm_runtime_collective_spawn(
    realm_runtime_t runtime, realm_processor_t target_proc, realm_task_func_id_t task_id,
    const void *args, size_t arglen, realm_event_t wait_on, int priority,
    realm_event_t *event);

/**
 * @brief Returns the attributes of a runtime.
 *
 * @param runtime The runtime instance to use.
 * @param attrs The attributes to get.
 * @param values The values of the attributes.
 * @param num The number of attributes to get.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Runtime
 */
realm_status_t REALM_EXPORT realm_runtime_get_attributes(realm_runtime_t runtime,
                                                         realm_runtime_attr_t *attrs,
                                                         uint64_t *values, size_t num);

/**
 * @brief Checks if two memories have affinity. If there is a affinity, we can do one-hop
 * copy between them.
 *
 * @param runtime The runtime instance to use.
 * @param mem1 The first memory.
 * @param mem2 The second memory.
 * @param[out] details The details of the affinity.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Runtime
 */
realm_status_t REALM_EXPORT realm_runtime_get_memory_memory_affinity(
    realm_runtime_t runtime, realm_memory_t mem1, realm_memory_t mem2,
    realm_affinity_details_t *details);

/**
 * @brief Checks if a processor has affinity to a memory. If there is a affinity, the
 * processor can access the memory directly.
 * @param runtime The runtime instance to use.
 * @param proc The processor.
 * @param mem The memory.
 * @param[out] details The details of the affinity.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Runtime
 */
realm_status_t REALM_EXPORT realm_runtime_get_processor_memory_affinity(
    realm_runtime_t runtime, realm_processor_t proc, realm_memory_t mem,
    realm_affinity_details_t *details);

/*
 * @defgroup Processor Processor API
 * @ingroup Realm
 */

/**
 * @brief Registers a task with all processors whose kind matches that of \p target_kind
 *
 * @param runtime The runtime instance to use.
 * @param target_kind The kind of processor to register the task with.
 * @param global Registrations that are global are ones in which the registration only has
 * to be done by one process in a multi-process realm.  This has the requirement that the
 * function is referenceable through calls such as dladdr and dlsym and that the function
 * has the same offset across all processes in the realm.  This usually requires the
 * application to compile with -rdynamic.
 * @param task_id The ID of the task to be registered.
 * @param func The function pointer for the task.
 * @param user_data User data to pass to the task.
 * @param user_data_len The length of the user data.
 * @param[out] event An event to signal upon task registration.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Processor
 */
realm_status_t REALM_EXPORT realm_processor_register_task_by_kind(
    realm_runtime_t runtime, realm_processor_kind_t target_kind,
    realm_register_task_flags_t flags, realm_task_func_id_t task_id,
    realm_task_pointer_t func, void *user_data, size_t user_data_len,
    realm_event_t *event);

/**
 * @brief Spawns a task on a specific processor.
 *
 * @param runtime The runtime instance to use.
 * @param target_proc The target processor for the task.
 * @param task_id The ID of the task to be spawned.
 * @param args The arguments for the task.
 * @param arglen The length of the arguments.
 * @param prs The profiling request set.
 * @param wait_on An event to wait on before spawning the task.
 * @param priority The priority of the task.
 * @param[out] event An event to signal upon task completion.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Processor
 */
realm_status_t REALM_EXPORT realm_processor_spawn(
    realm_runtime_t runtime, realm_processor_t target_proc, realm_task_func_id_t task_id,
    const void *args, size_t arglen, realm_profiling_request_set_t prs,
    realm_event_t wait_on, int priority, realm_event_t *event);

/**
 * @brief Returns the attributes of a processor.
 *
 * @param runtime The runtime instance to use.
 * @param proc The processor to get the attributes of.
 * @param attrs The attributes to get.
 * @param[out] values The values of the attributes.
 * @param num The number of attributes to get.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Processor
 */
realm_status_t REALM_EXPORT realm_processor_get_attributes(realm_runtime_t runtime,
                                                           realm_processor_t proc,
                                                           realm_processor_attr_t *attrs,
                                                           uint64_t *values, size_t num);

/*
 * @defgroup ProcessorQuery ProcessorQuery API
 * @ingroup Realm
 */

/**
 * @brief Creates a new processor query.
 *
 * @param machine The machine instance.
 * @param[out] query The processor query to be created.
 * @return Realm status indicating success or failure.
 *
 * @ingroup ProcessorQuery
 */
realm_status_t REALM_EXPORT realm_processor_query_create(realm_runtime_t runtime,
                                                         realm_processor_query_t *query);

/**
 * @brief Destroys a processor query.
 *
 * @param query The processor query to be destroyed.
 * @return Realm status indicating success or failure.
 *
 * @ingroup ProcessorQuery
 */
realm_status_t REALM_EXPORT realm_processor_query_destroy(realm_processor_query_t query);

/**
 * @brief Restricts the processor query to a specific kind.
 *
 * @param query The processor query to be restricted.
 * @param kind The kind of processor to restrict to.
 * @return Realm status indicating success or failure.
 *
 * @ingroup ProcessorQuery
 */
realm_status_t REALM_EXPORT realm_processor_query_restrict_to_kind(
    realm_processor_query_t query, realm_processor_kind_t kind);

/**
 * @brief Restricts the processor query to address space.
 *
 * @param query The processor query to be restricted.
 * @param address_space The address space to restrict to.
 * @return Realm status indicating success or failure.
 *
 * @ingroup ProcessorQuery
 */
realm_status_t REALM_EXPORT realm_processor_query_restrict_to_address_space(
    realm_processor_query_t query, realm_address_space_t address_space);

/**
 * @brief Iterates over the processors in the query.
 *
 * @param query The processor query to be iterated over.
 * @param cb The callback function to be called for each processor.
 * @param user_data The user data to be passed to the callback function.
 * @param max_queries The maximum number of processors to iterate over.
 * @return Realm status indicating success or failure.
 *
 * @ingroup ProcessorQuery
 */
realm_status_t REALM_EXPORT realm_processor_query_iter(realm_processor_query_t query,
                                                       realm_processor_query_cb_t cb,
                                                       void *user_data,
                                                       size_t max_queries);

/*
 * @defgroup Memory Memory API
 * @ingroup Realm
 */

/**
 * @brief Returns the attributes of a memory.
 *
 * @param runtime The runtime instance to use.
 * @param mem The memory to get the attributes of.
 * @param attrs The attributes to get.
 * @param[out] values The values of the attributes.
 * @param num The number of attributes to get.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Memory
 */
realm_status_t REALM_EXPORT realm_memory_get_attributes(realm_runtime_t runtime,
                                                        realm_memory_t mem,
                                                        realm_memory_attr_t *attrs,
                                                        uint64_t *values, size_t num);

/*
 * @defgroup MemoryQuery MemoryQuery API
 * @ingroup Realm
 */

/**
 * @brief Creates a new memory query.
 *
 * @param machine The machine instance.
 * @param[out] query The memory query to be created.
 * @return Realm status indicating success or failure.
 *
 * @ingroup MemoryQuery
 */
realm_status_t REALM_EXPORT realm_memory_query_create(realm_runtime_t runtime,
                                                      realm_memory_query_t *query);

/**
 * @brief Destroys a memory query.
 *
 * @param query The memory query to be destroyed.
 * @return Realm status indicating success or failure.
 *
 * @ingroup MemoryQuery
 */
realm_status_t REALM_EXPORT realm_memory_query_destroy(realm_memory_query_t query);

/**
 * @brief Restricts the memory query to a specific kind.
 *
 * @param query The memory query to be restricted.
 * @param kind The kind of memory to restrict to.
 * @return Realm status indicating success or failure.
 *
 * @ingroup MemoryQuery
 */
realm_status_t REALM_EXPORT
realm_memory_query_restrict_to_kind(realm_memory_query_t query, realm_memory_kind_t kind);

/**
 * @brief Restricts the memory query to address space.
 *
 * @param query The memory query to be restricted.
 * @param address_space The address space to restrict to.
 * @return Realm status indicating success or failure.
 *
 * @ingroup MemoryQuery
 */
realm_status_t REALM_EXPORT realm_memory_query_restrict_to_address_space(
    realm_memory_query_t query, realm_address_space_t address_space);

/**
 * @brief Restricts the memory query to a minimum capacity.
 *
 * @param query The memory query to be restricted.
 * @param min_bytes The minimum capacity to restrict to.
 * @return Realm status indicating success or failure.
 *
 * @ingroup MemoryQuery
 */
realm_status_t REALM_EXPORT
realm_memory_query_restrict_by_capacity(realm_memory_query_t query, size_t min_bytes);

/**
 * @brief Iterates over the memories in the query.
 *
 * @param query The memory query to be iterated over.
 * @param cb The callback function to be called for each memory.
 * @param user_data The user data to be passed to the callback function.
 * @param max_queries The maximum number of memories to iterate over.
 * @return Realm status indicating success or failure.
 *
 * @ingroup MemoryQuery
 */
realm_status_t REALM_EXPORT realm_memory_query_iter(realm_memory_query_t query,
                                                    realm_memory_query_cb_t cb,
                                                    void *user_data, size_t max_queries);

/*
 * @defgroup Event Event API
 * @ingroup Realm
 */

/**
 * @brief Waits for a specific event to complete.
 *
 * @param runtime The runtime instance to use.
 * @param event The event to wait for.
 * @param max_ns The maximum number of nanoseconds to wait.
 *               REALM_WAIT_INFINITE is a special value that means wait forever.
 * @param[out] poisoned Whether the event is poisoned.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Event
 */
realm_status_t REALM_EXPORT realm_event_wait(realm_runtime_t runtime, realm_event_t event,
                                             int64_t max_ns, int *poisoned);

/**
 * @brief Merges multiple events into a single event.
 *
 * @param runtime The runtime instance to use.
 * @param wait_for The events to wait for.
 * @param num_events The number of events to wait for.
 * @param[out] event The merged event.
 * @param ignore_faults Whether to ignore any poison on the input events.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Event
 */
realm_status_t REALM_EXPORT realm_event_merge(realm_runtime_t runtime,
                                              const realm_event_t *wait_for,
                                              size_t num_events, realm_event_t *event,
                                              int ignore_faults);

/**
 * @brief Checks if an event has triggered.
 *
 * @param runtime The runtime instance to use.
 * @param event The event to check.
 * @param[out] has_triggered Whether the event has triggered.
 * @param[out] poisoned Whether the event is poisoned.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Event
 */
realm_status_t REALM_EXPORT realm_event_has_triggered(realm_runtime_t runtime,
                                                      realm_event_t event,
                                                      int *has_triggered, int *poisoned);

/**
 * @brief Subscribes to an event (or barrier ID), ensuring that the triggeredness of the
 * event will be available as soon as possible without having to call wait.
 *
 * @param runtime The runtime instance to use.
 * @param event The event (or barrier ID) to subscribe to.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Event
 */
realm_status_t REALM_EXPORT realm_event_subscribe(realm_runtime_t runtime,
                                                  realm_event_t event);

/*
 * @defgroup UserEvent UserEvent API
 * @ingroup Realm
 */

/**
 * @brief Creates a new user event.
 *
 * @param[out] event The user event to be created.
 * @return Realm status indicating success or failure.
 *
 * @ingroup UserEvent
 */
realm_status_t REALM_EXPORT realm_user_event_create(realm_runtime_t runtime,
                                                    realm_user_event_t *event);

/**
 * @brief Triggers a user event.
 *
 * @param event The user event to be triggered.
 * @param wait_on The event to wait on.
 * @param ignore_faults Whether to ignore any poison on the input events.
 * @return Realm status indicating success or failure.
 *
 * @ingroup UserEvent
 */
realm_status_t REALM_EXPORT realm_user_event_trigger(realm_runtime_t runtime,
                                                     realm_user_event_t event,
                                                     realm_event_t wait_on,
                                                     int ignore_faults);

/*
 * @defgroup Barrier Barrier API
 * @ingroup Realm
 */

/**
 * @brief Creates a new barrier expecting \p expected_arrivals arrivals per generation.
 *
 * \p expected_arrivals must be POSITIVE, and the count must be positive for
 * every generation of the barrier's life AT THE POINT THAT GENERATION COMES UP
 * (see realm_barrier_alter_arrival_count). A barrier that expects no arrivals
 * has no defined meaning: there is nothing for a generation to wait for, and
 * zero is also the value Realm uses internally for "not yet known".
 *
 * A count may dip to zero or below TRANSIENTLY at a generation that is not yet
 * reachable, provided something orders the messages so nothing can observe it -
 * cancelling a raise from a later generation is the ordinary case. Where
 * nothing orders them, the caller must keep the count positive under every
 * interleaving, because Realm cannot determine the order either.
 *
 * A program that leaves a generation's count at zero when that generation comes
 * up is ILLEGAL - including the case where
 * every process lowers the count of the generation after its last one until the
 * final process takes it to zero.
 *
 * IT MUST ALSO NEVER EXCEED \c UINT32_MAX, under any possible ordering of
 * alterations. Because alterations are persistent and arrive asynchronously,
 * the positive deltas applying to a generation must keep it under the limit no
 * matter when the negative ones land - it is not enough for the steady-state
 * count to fit. The limit exists because a plan quota travels the wire as a
 * 32-bit value; exceeding it is refused rather than accommodated.
 *
 * A barrier handle's \c id field is a \c realm_event_t and may be passed directly to
 * event operations such as realm_event_wait, realm_event_has_triggered,
 * realm_event_subscribe, realm_event_merge, and \c wait_on parameters.
 *
 * @param runtime The runtime instance to use.
 * @param expected_arrivals Number of arrivals expected per generation (must be > 0).
 * @param redop_id Reduction operator ID, or 0 for a plain (non-reduction) barrier.
 * @param initial_value Pointer to the initial reduction value when \p redop_id != 0,
 *                      or NULL. NULL with \p redop_id != 0 means "use the
 *                      reduction operator's identity", exactly as in C++; it is
 *                      not an error. Must be NULL when \p redop_id == 0.
 * @param initial_value_size Size in bytes of \p initial_value: the reduction
 *                           operator's LHS size when a value is supplied, and 0
 *                           when \p initial_value is NULL. A size without a
 *                           pointer, or a pointer without a size, is an error.
 * @param[out] barrier The newly created barrier handle.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Barrier
 */
realm_status_t REALM_EXPORT realm_barrier_create(
    realm_runtime_t runtime, unsigned expected_arrivals, realm_reduction_op_id_t redop_id,
    const void *initial_value, size_t initial_value_size, realm_barrier_t *barrier);

/**
 * @brief Releases a barrier, allowing the runtime to recycle it.
 *
 * CALL IT EXACTLY ONCE, ANYWHERE IN THE MACHINE, on a handle naming the LAST
 * GENERATION OF THE BARRIER ANYWHERE IN THE MACHINE. It is NOT collective -
 * one call from one node ends the barrier's life for everybody - but it IS a
 * global primitive: the generation you name is the last one any process
 * arrived at, not the last one you arrived at yourself. If this process
 * arrives at generations 1-3 while another arrives at 1-5, a call made here
 * must still name generation 5.
 *
 * It may be called BEFORE that generation triggers; there is nothing to wait
 * for. The runtime reclaims the barrier once the generation has triggered,
 * which is its concern and not the caller's.
 *
 * THE BARRIER MUST HAVE COMPLETED AT LEAST ONE GENERATION. There is no legal
 * way to destroy a barrier that was created and never used, so a caller with
 * an error path that may skip a barrier entirely must still run one
 * generation of it. Note that realm_barrier_get_previous_phase() on a first
 * generation yields REALM_NO_BARRIER, and destroying that is an error - the
 * lookup finds nothing to destroy.
 *
 * DESTRUCTION DOES NOT INVALIDATE HANDLES, and there is NO DEADLINE for
 * readers. A barrier is a generational event structure like any other:
 * destruction makes the slot eligible to be handed out again, and a reused
 * slot starts at the first generation past the last one used, so handles
 * already held keep naming generations in the past. Querying them -
 * realm_event_has_triggered(), waiting, or realm_barrier_get_result() - stays
 * legal for ever. An earlier version of this comment told callers to order
 * every read before \p event triggers; that is not a rule a caller can follow,
 * since the event is Realm's, and it is not needed.
 *
 * What a caller may NOT do is reach backwards past its own allocation: after a
 * slot has been destroyed and handed out again,
 * realm_barrier_get_previous_phase() on the new barrier's first generation
 * yields REALM_NO_BARRIER rather than the previous occupant's last phase.
 *
 * @param runtime The runtime instance to use.
 * @param barrier The barrier to destroy.
 * @param[out] event Triggers when the barrier has been released EVERYWHERE
 *                   and the slot is safe to reuse - not merely when the last
 *                   generation triggered. Never carries poison, even if
 *                   generations of this barrier were poisoned. May be NULL if
 *                   the caller does not need it. Today this is always
 *                   REALM_NO_EVENT, because nothing is recycled yet; the
 *                   contract above is what callers may rely on.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Barrier
 */
realm_status_t REALM_EXPORT realm_barrier_destroy(realm_runtime_t runtime,
                                                  realm_barrier_t barrier,
                                                  realm_event_t *event);

/**
 * @brief Advances a barrier handle to the next phase (generation).
 *
 * The returned handle's \c timestamp is cleared to 0 regardless of the timestamp on
 * \p barrier. Attempting to advance past \c REALM_BARRIER_MAX_PHASES sets
 * \p next_barrier to \c REALM_NO_BARRIER and returns \c REALM_SUCCESS.
 *
 * @param runtime The runtime instance to use.
 * @param barrier The barrier handle to advance.
 * @param[out] next_barrier The barrier handle for the next phase, or
 *                          \c REALM_NO_BARRIER past the last phase.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Barrier
 */
realm_status_t REALM_EXPORT realm_barrier_advance(realm_runtime_t runtime,
                                                  realm_barrier_t barrier,
                                                  realm_barrier_t *next_barrier);

/**
 * @brief Gets the previous phase (generation) of a barrier handle.
 *
 * As with realm_barrier_advance, the returned handle's \c timestamp is cleared to 0.
 *
 * There is no phase before the first one, so the previous phase of generation 1
 * is \c REALM_NO_BARRIER - a handle that reads as already triggered and remains
 * usable as a precondition - and NOT a handle naming generation 0.  A handle
 * that names generation 0 is not a phase at all and is rejected with
 * \c REALM_BARRIER_ERROR_INVALID_BARRIER, here and in every other barrier call.
 *
 * @param runtime The runtime instance to use.
 * @param barrier The barrier handle.
 * @param[out] prev_barrier The barrier handle for the previous phase.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Barrier
 */
realm_status_t REALM_EXPORT realm_barrier_get_previous_phase(
    realm_runtime_t runtime, realm_barrier_t barrier, realm_barrier_t *prev_barrier);

/**
 * @brief Alters the expected arrival count of a barrier.
 *
 * Adjusts the expected arrival count of \p barrier by \p delta.
 *
 * ALTERATIONS ARE PERSISTENT. The change applies to the generation named by
 * \p barrier AND TO EVERY GENERATION AFTER IT, not to that one generation
 * alone. A barrier created expecting 2 whose count is raised by 2 at
 * generation 1 expects 4 at generation 1, 4 at generation 2, and so on until
 * something lowers it again. A caller that wants a one-generation change must
 * lower the count again for the following generation.
 *
 * When raising (\p delta > 0), \p new_barrier carries a timestamp that orders
 * this adjustment against arrivals made on it. Two obligations come with a
 * raise, and Realm cannot check either:
 *
 *  - YOU MUST STILL OWE AN ARRIVAL for the generation you are raising, and you
 *    must make it on \p new_barrier (or a handle descended from it) AFTER this
 *    call. That arrival is what holds the generation open until the owner has
 *    learned of the raise; a raise with nothing left to hold it can let the
 *    generation complete at the old count.
 *  - THE ARRIVALS THE RAISE ADDS GO ON \p new_barrier TOO. A \p delta of +k
 *    needs k+1 arrivals on it: the one held in reserve and the k just added.
 *    An arrival made on the pre-alteration handle carries no timestamp, so the
 *    owner cannot tell it from one issued before the raise.
 *  - A CHAINED LOWERING CANCELS THEM, AND WHAT IS OWED STOPS AT ZERO. A +k
 *    followed by a -j on the handle it returned needs max(k+1-j, 0) arrivals
 *    on the LAST handle in the chain. Cancelling more than was raised is legal
 *    and owes nothing; what bounds it is the count, below, and not this
 *    arithmetic.
 *
 * Lowering carries no such requirement - a negative \p delta is itself an
 * arrival - but a generation's count must be POSITIVE by the time it is the next
 * to trigger. Zero or below at that point is a fatal error.
 *
 * A \p delta of 0 changes nothing and returns \p barrier unchanged (including its
 * timestamp).
 *
 * See alter_arrival_count() in realm/event.h for the full contract, including
 * what orders what when several alterations are in flight.
 *
 * @param runtime The runtime instance to use.
 * @param barrier The barrier handle to alter.
 * @param delta The signed change to apply to the expected arrival count.
 * @param[out] new_barrier The new barrier handle (or \p barrier unchanged when
 *                         \p delta == 0).
 * @return Realm status indicating success or failure.
 *
 * @ingroup Barrier
 */
realm_status_t REALM_EXPORT
realm_barrier_alter_arrival_count(realm_runtime_t runtime, realm_barrier_t barrier,
                                  int delta, realm_barrier_t *new_barrier);

/**
 * @brief Arrives at a barrier, satisfying \p count arrivals for its generation.
 *
 * A \p count of 0 does nothing, silently, and ignores \p wait_on and
 * \p reduce_value.  It is a correct call on any handle, including
 * \c REALM_NO_BARRIER and a handle whose generation has already triggered: the
 * model is \c free(NULL), which does not warn either.  (No warning is logged;
 * an earlier version of this call logged one.)  The same holds for
 * realm_barrier_alter_arrival_count with \p delta == 0.
 *
 * ON A REDUCTION BARRIER EVERY ARRIVAL CARRIES A VALUE, so \p reduce_value must
 * be non-NULL and \p reduce_value_size must match the operator's right-hand
 * size.  A count-only arrival on a reduction barrier is a contract violation.
 * Conversely a non-NULL \p reduce_value on a plain barrier is rejected.  A
 * negative alteration is the one exception: it acts as an arrival and carries
 * no value.
 *
 * THOSE TWO PARAGRAPHS DO NOT CONTRADICT EACH OTHER, and the order they are in
 * is the whole of it: the zero-count rule above wins, because a \p count of 0
 * satisfies no arrival and there is therefore no arrival for a value to belong
 * to.  \c realm_barrier_arrive(rt, b, 0, ev, &v, sizeof v) returns
 * \c REALM_SUCCESS and applies nothing, on a reduction barrier as on a plain
 * one.  No warning is logged for it either, for the reason on the zero-count
 * rule: a process that computes a share of zero and passes its value anyway is
 * a correct program.
 *
 * NOR DOES IT CONTRADICT realm_barrier_create(), which DOES reject a value with
 * a zero size.  The two calls are checking different things.  \c create's value
 * is the reduction operator's IDENTITY and its size is how that identity is
 * validated, so a value with a zero size there is a mis-specified operator and
 * is rejected whatever else the call says.  \c arrive's value is one
 * contribution among many and its \p count says how many arrivals it belongs
 * to; at zero it belongs to none.  The asymmetry is deliberate and has been
 * reported as drift more than once, which is why it is written down here.
 *
 * A \p count greater than \c INT_MAX is only permitted when
 * \p reduce_value_size == 0.  The expected arrival count of any generation must
 * also stay at or below \c UINT32_MAX under every ordering of alterations.
 *
 * WHAT IS REPORTED AND WHAT IS NOT.  This binding returns a status for misuse
 * it can detect locally and synchronously - a bad handle, a bad size, a value
 * on a plain barrier.  Misuse that is only discovered later and elsewhere, such
 * as a remote over-arrival or a remote size mismatch, cannot be reported by the
 * call that caused it and terminates the process where it is found.  That is a
 * property of an asynchronous runtime, not an inconsistency in this API.
 *
 * @param runtime The runtime instance to use.
 * @param barrier The barrier handle to arrive on.
 * @param count The number of arrivals to satisfy.
 * @param wait_on An event (or barrier ID) that must trigger before the arrival takes
 *                effect, or \c REALM_NO_EVENT for an immediate arrival.
 * @param reduce_value Pointer to the reduction value to apply, or NULL when
 *                     \p reduce_value_size == 0.
 * @param reduce_value_size Size in bytes of \p reduce_value (0 for a count-only
 *                          arrival).
 * @return Realm status indicating success or failure.
 *
 * @ingroup Barrier
 */
realm_status_t REALM_EXPORT realm_barrier_arrive(realm_runtime_t runtime,
                                                 realm_barrier_t barrier, unsigned count,
                                                 realm_event_t wait_on,
                                                 const void *reduce_value,
                                                 size_t reduce_value_size);

/**
 * @brief Retrieves the resulting reduction value of a reduction barrier generation.
 *
 * This call does not subscribe to the barrier: on a remote node that has not learned
 * of the generation, \p ready will remain 0 until the caller waits on or subscribes to
 * \c barrier.id.
 *
 * @param runtime The runtime instance to use.
 * @param barrier The barrier handle to query.
 * @param[out] value Buffer to receive the reduction result.
 * @param value_size Size in bytes of \p value (must match the reduction operator's
 *                   LHS size).
 * @param[out] ready Set to 1 if the generation has triggered and \p value was populated,
 *                   or 0 if the generation has not triggered yet.
 * @return Realm status indicating success or failure.
 *
 * @ingroup Barrier
 */
realm_status_t REALM_EXPORT realm_barrier_get_result(realm_runtime_t runtime,
                                                     realm_barrier_t barrier, void *value,
                                                     size_t value_size, int *ready);

/*
 * @defgroup RegionInstance RegionInstance API
 * @ingroup Realm
 */

/**
 * @brief Creates a new region instance.
 *
 * @param runtime The runtime instance to use.
 * @param instance_params The parameters to create the region instance.
 * @param prs The profiling request set.
 * @param wait_on The event to wait on before creating the region instance.
 * @param[out] instance The region instance to be created.
 * @param[out] event The event to signal upon region instance creation.
 * @return Realm status indicating success or failure.
 *
 * @ingroup RegionInstance
 */
realm_status_t REALM_EXPORT realm_region_instance_create(
    realm_runtime_t runtime,
    const realm_region_instance_create_params_t *instance_creation_params,
    realm_profiling_request_set_t prs, realm_event_t wait_on,
    realm_region_instance_t *instance, realm_event_t *event);

/**
 * @brief Copies data between region instances.
 *
 * @param runtime The runtime instance to use.
 * @param params The parameters to copy the region instances.
 * @param prs The profiling request set.
 * @param wait_on The event to wait on before copying.
 * @param priority The priority of the copy.
 * @param[out] event The event to signal upon copy completion.
 * @return Realm status indicating success or failure.
 *
 * @ingroup RegionInstance
 */
realm_status_t REALM_EXPORT realm_region_instance_copy(
    realm_runtime_t runtime,
    const realm_region_instance_copy_params_t *instance_copy_params,
    realm_profiling_request_set_t prs, realm_event_t wait_on, int priority,
    realm_event_t *event);

/**
 * @brief Destroys a region instance.
 *
 * @param runtime The runtime instance to use.
 * @param instance The region instance to destroy.
 * @param wait_on The event to wait on before destroying the region instance.
 * @return Realm status indicating success or failure.
 *
 * @ingroup RegionInstance
 */
realm_status_t REALM_EXPORT realm_region_instance_destroy(
    realm_runtime_t runtime, realm_region_instance_t instance, realm_event_t wait_on);

/**
 * @brief Fetches the metadata of a region instance.
 *
 * @param runtime The runtime instance to use.
 * @param instance The region instance to fetch the metadata of.
 * @param target The target processor to fetch the metadata on.
 * @param[out] event The event to signal upon metadata fetch completion.
 * @return Realm status indicating success or failure.
 *
 * @ingroup RegionInstance
 */
realm_status_t REALM_EXPORT realm_region_instance_fetch_metadata(
    realm_runtime_t runtime, realm_region_instance_t instance, realm_processor_t target,
    realm_event_t *event);

/**
 * @brief Gets the attributes of a region instance.
 *
 * @param runtime The runtime instance to use.
 * @param instance The region instance to get the attributes of.
 * @param attrs The attributes to get.
 * @param[out] values The values of the attributes.
 * @param num The number of attributes to get.
 * @return Realm status indicating success or failure.
 *
 * @ingroup RegionInstance
 */
realm_status_t REALM_EXPORT realm_region_instance_get_attributes(
    realm_runtime_t runtime, realm_region_instance_t instance,
    realm_region_instance_attr_t *attrs, realm_region_instance_attr_value_t *values,
    size_t num);

/**
 * @brief Generates an external instance resource info for a region instance.
 *
 * @param runtime The runtime instance to use.
 * @param instance The region instance to generate the external instance resource info
 * for.
 * @param index_space The index space of the region instance.
 * @param field_ids The field ids of the region instance.
 * @param num_fields The number of fields of the region instance.
 * @param read_only Whether the external instance resource is read only.
 * @param[out] external_resource The external instance resource info. It should be either
 * realm_external_cuda_memory_resource_t or realm_external_system_memory_resource_t. It is
 * caller's responsibility to allocate the memory for the external instance resource.
 * @return Realm status indicating success or failure.
 *
 * @ingroup RegionInstance
 */
realm_status_t REALM_EXPORT realm_region_instance_generate_external_resource_info(
    realm_runtime_t runtime, realm_region_instance_t instance,
    const realm_index_space_t *index_space, const realm_field_id_t *field_ids,
    size_t num_fields, int read_only, realm_external_resource_t *external_resource);

/**
 * @brief Gets the suggested memory for an external instance resource.
 *
 * @param runtime The runtime instance to use.
 * @param resource The external instance resource to get the suggested memory for.
 * @param[out] memory The suggested memory.
 * @return Realm status indicating success or failure.
 *
 * @ingroup RegionInstance
 */
realm_status_t REALM_EXPORT realm_external_resource_suggested_memory(
    realm_runtime_t runtime, const realm_external_resource_t *external_resource,
    realm_memory_t *memory);
#ifdef __cplusplus
}
#endif

#endif // ifndef REALM_C_H
