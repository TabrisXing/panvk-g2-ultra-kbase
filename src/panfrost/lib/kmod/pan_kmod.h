/*
 * Copyright © 2023 Collabora, Ltd.
 * Copyright © 2026 Arm Ltd.
 * SPDX-License-Identifier: MIT
 */

/*
 * This file exposes some core KMD functionalities in a driver-agnostic way.
 * The drivers are still assumed to be regular DRM drivers, such that some
 * operations can be handled generically.
 *
 * Any operation that's too specific to be abstracted can either have a backend
 * specific helper exposed through pan_kmod_<backend>.h, or no helper at all
 * (in the latter case, users are expected to call the ioctl directly).
 *
 * If some operations are not natively supported by a KMD, the kmod backend
 * should fail or emulate the functionality (if deemed necessary).
 */

#pragma once

#include <fcntl.h>
#include <inttypes.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/drm.h"

struct drm_panthor_csif_info;

#include "util/bitset.h"
#include "util/cache_ops.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_file.h"
#include "util/os_mman.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "util/sparse_array.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"

#include "kmod/panthor_kmod.h"
#include "pan_props.h"
#include "pan_trace.h"
#include "perf/mali_perf.h"

#if defined(__cplusplus)
extern "C" {
#endif

struct pan_kmod_dev;

/* GPU VM creation flags. */
enum pan_kmod_vm_flags {
   /* Set if you want the VM to automatically assign virtual addresses when
    * pan_kmod_vm_map(). If this flag is set, all pan_kmod_vm_map() calls
    * must have va=PAN_KMOD_VM_MAP_AUTO_VA.
    */
   PAN_KMOD_VM_FLAG_AUTO_VA = BITFIELD_BIT(0),

   /* Let the backend know whether it should track the VM activity or not.
    * Needed if PAN_KMOD_VM_OP_MODE_DEFER_TO_NEXT_IDLE_POINT is used.
    */
   PAN_KMOD_VM_FLAG_TRACK_ACTIVITY = BITFIELD_BIT(1),
};

#define PAN_PGSIZE_4K (uint64_t)0x1000
#define PAN_PGSIZE_2M (uint64_t)0x200000

/* Object representing a GPU VM. */
struct pan_kmod_vm {
   /* Page sizes supported by this VM. */
   uint64_t pgsize_bitmap;

   /* Combination of pan_kmod_vm_flags flags. */
   uint32_t flags;

   /* The VM handle returned by the KMD. If the KMD supports only one VM per
    * context, this should be zero.
    */
   uint32_t handle;

   /* Device this VM was created from. */
   struct pan_kmod_dev *dev;

   /* Dummy BO for sparse emulation and lock. */
   struct {
      struct pan_kmod_bo *bo;
      simple_mtx_t lock;
   } sparse_dummy;
};

/* Buffer object flags. */
enum pan_kmod_bo_flags {
   /* Allow GPU execution on this buffer. */
   PAN_KMOD_BO_FLAG_EXECUTABLE = BITFIELD_BIT(0),

   /* Allocate memory when a GPU fault occurs instead of allocating
    * up-front.
    */
   PAN_KMOD_BO_FLAG_ALLOC_ON_FAULT = BITFIELD_BIT(1),

   /* If set, the buffer object will never be CPU-mapped in userspace. */
   PAN_KMOD_BO_FLAG_NO_MMAP = BITFIELD_BIT(2),

   /* Set when the buffer object has been exported. Users don't directly
    * control this flag, it's set when pan_kmod_bo_export() is called.
    */
   PAN_KMOD_BO_FLAG_EXPORTED = BITFIELD_BIT(3),

   /* Set when the buffer object has been impported. Users don't directly
    * control this flag, it's set when pan_kmod_bo_import() is called.
    */
   PAN_KMOD_BO_FLAG_IMPORTED = BITFIELD_BIT(4),

   /* If set, the buffer in mapped GPU-uncached when pan_kmod_vm_map()
    * is called.
    */
   PAN_KMOD_BO_FLAG_GPU_UNCACHED = BITFIELD_BIT(5),

   /* CPU map the buffer object in userspace by forcing the "Write-Back
    * Cacheable" cacheability attribute. The mapping otherwise uses the
    * "Non-Cacheable" attribute if the ACE-Lite coherency protocol isn't
    * supported by the GPU.
    */
   PAN_KMOD_BO_FLAG_WB_MMAP = BITFIELD_BIT(6),

   /* Set by default when the device is IO coherent. We might want to
    * make it optional at some point and pass a NON_COHERENT flag to
    * the KMD to force non-coherent mappings on IO coherent setup.
    */
   PAN_KMOD_BO_FLAG_IO_COHERENT = BITFIELD_BIT(7),

   /* Ask the backend for a 64 KiB-aligned GPU VA.
    *
    * A DRM_FORMAT_MOD_ARM_INTERLEAVED_64K image is only addressable when its
    * plane base is 64 KiB aligned (facts B.302/B.304/B.305: with any
    * other base the hardware decodes zeroes, which for BC1 is opaque black --
    * the "environment textures are black" symptom). The alignment has to come
    * from the VA the memory is mapped at, so the allocation site asks for it
    * before any image is bound.
    *
    * Only a backend that picks VAs itself (kbase SAME_VA) can act on it; a
    * backend with caller-chosen VAs (panthor) satisfies the requirement through
    * panvk's own VA allocator (panvk_device_memory.c) and ignores this flag.
    */
   PAN_KMOD_BO_FLAG_VA_64K = BITFIELD_BIT(8),
};

/* Allowed group priority flags. */
enum pan_kmod_group_allow_priority_flags {
   /* Allow low priority group. */
   PAN_KMOD_GROUP_ALLOW_PRIORITY_LOW = BITFIELD_BIT(0),

   /* Allow medium priority group. */
   PAN_KMOD_GROUP_ALLOW_PRIORITY_MEDIUM = BITFIELD_BIT(1),

   /* Allow high priority group. */
   PAN_KMOD_GROUP_ALLOW_PRIORITY_HIGH = BITFIELD_BIT(2),

   /* Allow realtime priority group. */
   PAN_KMOD_GROUP_ALLOW_PRIORITY_REALTIME = BITFIELD_BIT(3),
};

/* vm_bind operation specific flags. */
enum supported_vm_op_flags {
   /* Flag the operation as sparse, so that it doesn't need a backing BO */
   PAN_KMOD_VM_OP_OP_MAP_SPARSE = BITFIELD_BIT(0),
};

/* Buffer object. */
struct pan_kmod_bo {
   /* Atomic reference count. The only reason we need to refcnt BOs at this
    * level is because of how DRM prime import works: the import logic
    * returns the handle of an existing object if the object was previously
    * imported or was created by the driver.
    * In order to prevent call GEM_CLOSE on an object that's still supposed
    * to be active, we need count the number of users left.
    */
   int32_t refcnt;

   /* Size of the buffer object. */
   uint64_t size;

   /* Handle attached to the buffer object. */
   uint32_t handle;

   /* Combination of pan_kmod_bo_flags flags. */
   uint32_t flags;

   /* (diagnostic only): which part of the driver asked for this BO.
    * Classified through pan_kmod_bo_diag_set_class() and reported per class in
    * the PANVK_KBASE_DIAG 5 s resource line, so a growing BO population can be
    * attributed to a subsystem instead of only "BOs went up". */
   uint8_t diag_class;

   /* True if some deferred syncs targetting this BO are pending. */
   bool has_pending_deferred_syncs;

   /* If non-NULL, the buffer object can only by mapped on this VM. Typical
    * the case for all internal/non-shareable buffers. The backend can
    * optimize things based on this information. Calling pan_kmod_bo_export()
    * on such buffer objects is forbidden.
    */
   struct pan_kmod_vm *exclusive_vm;

   /* The device this buffer object was created from. */
   struct pan_kmod_dev *dev;

   /* User private data. Use pan_kmod_bo_{set,get}_user_priv() to access it. */
   void *user_priv;
};

/* List of GPU properties needed by the UMD. */
struct pan_kmod_dev_props {
   /* GPU ID. */
   uint64_t gpu_id;

   /* GPU variant. */
   uint32_t gpu_variant;

   /* Bitmask encoding the number of shader cores exposed by the GPU. */
   uint64_t shader_present;

   /* Tiler features bits. */
   uint32_t tiler_features;

   /* Memory related feature bits. */
   uint32_t mem_features;

   /* MMU feature bits. */
   uint32_t mmu_features;
#define MMU_FEATURES_VA_BITS(mmu_features) (mmu_features & 0xff)

   /* Texture feature bits. */
   uint32_t texture_features[4];

   /* L2 feature bits. */
   uint32_t l2_features;

   /* Maximum number of threads per core. */
   uint32_t max_threads_per_core;

   /* Maximum number of compute tasks per core. */
   uint8_t max_tasks_per_core;

   /* Maximum number of threads per workgroup. */
   uint32_t max_threads_per_wg;

   /* Granularity of number of active threads. */
   uint32_t num_threads_active_granularity;

   /* Number of registers per core. Can be used to determine the maximum
    * number of threads that can be allocated for a specific shader based on
    * the number of registers assigned to this shader.
    */
   uint32_t num_registers_per_core;

   /* Maximum number of thread-local storage instance per core.
    * If the GPU doesn't have a THREAD_TLS_ALLOC register or the register
    * value is zero, the backend should assign the value of max_threads_per_core
    * here.
    */
   uint32_t max_tls_instance_per_core;

   /* AFBC feature bits. */
   uint32_t afbc_features;

   /* Support cycle count and timestamp propagation as job requirement */
   bool gpu_can_query_timestamp;

   /* Cycle counter and timestamp device coherent propogation is enabled */
   bool timestamp_device_coherent;

   /* GPU Timestamp frequency */
   uint64_t timestamp_frequency;

   /* Extracted from timestamp_frequency. */
   double timestamp_cycles_to_ns_factor;

   /* A mask of flags containing the allowed group priorities. */
   enum pan_kmod_group_allow_priority_flags allowed_group_priorities_mask;

   /* Mask of BO flags supported by the KMD. */
   uint32_t supported_bo_flags;

   /* Mask of VM OP flags supported by the KMD. */
   uint32_t supported_vm_op_flags;

   /* GPU is IO coherent, meaning BOs can be created with WB_MMAP without
    * requiring explicit CPU cache maintenance.
    */
   bool is_io_coherent;

   /* Bitmask encoding the available GPU page sizes */
   uint64_t pgsize_bitmap;

   /* Set when the KMD owns the queue ring buffers and writes the CALL
    * instruction itself (panthor).  Cleared when userspace owns them and has to
    * write the CALL from the UMD (kbase): panvk then leaves the per-subqueue CS
    * initialization to its own submit path instead of doing it through
    * pan_kmod_group_submit() at queue creation time.
    */
   bool kmd_owns_queue_ringbuf;

   /* Whether this KMD has DRM sync objects for panvk to use as the queue's
    * internal submission sync object (panthor: true; kbase: false -- /dev/mali0
    * is not a DRM device and drmSyncobjCreate() fails there).  When false,
    * panvk falls back to a CSF 64-bit sync object it owns itself.
    */
   bool kmd_has_drm_syncobj;

   /* Whether this KMD can bind a BO at an address chosen by userspace.  panthor
    * takes the VA as part of the VM bind; kbase with SAME_VA assigns the VA
    * itself and rejects a caller-chosen one ("vm_bind(MAP) at a caller-chosen VA
    * is not supported"), so a driver on this backend cannot offer capture/replay
    * or sparse binding/residency, both of which need fixed addresses.
    */
   bool kmd_has_explicit_va;
};

/* Memory allocator for kmod internal allocations. */
struct pan_kmod_allocator {
   /* Allocate and set to zero. */
   void *(*zalloc)(const struct pan_kmod_allocator *allocator, size_t size,
                   bool transient);

   /* Free. */
   void (*free)(const struct pan_kmod_allocator *allocator, void *data);

   /* Private data allocator data. Can be NULL if unused. */
   void *priv;
};

/* Synchronization operation. */
struct pan_kmod_sync_op {
   /* Syncobj handle. */
   uint32_t handle;

   /* Syncobj point. Zero for binary syncobjs. */
   uint64_t point;
};

/* Special value passed to pan_kmod_vm_map() to signify the VM it should
 * automatically allocate a VA. Only valid if the VM was created with
 * PAN_KMOD_VM_FLAG_AUTO_VA.
 */
#define PAN_KMOD_VM_MAP_AUTO_VA ~0ull

/* Special value return when the vm_map() operation failed. */
#define PAN_KMOD_VM_MAP_FAILED ~0ull

/* VM operations can be executed in different modes. */
enum pan_kmod_vm_op_mode {
   /* The map/unmap operation is executed immediately, which might cause
    * GPU faults if the GPU was still accessing buffers when we unmap or
    * remap.
    */
   PAN_KMOD_VM_OP_MODE_IMMEDIATE,

   /* The map/unmap operation is executed asynchronously, and the user
    * provides explicit wait/signal sync operations.
    */
   PAN_KMOD_VM_OP_MODE_ASYNC,

   /* The map/unmap operation is executed when the next GPU/VM idle-point
    * is reached. This guarantees fault-free unmap/remap operations when the
    * kmod user doesn't want to deal with synchronizations explicitly.
    */
   PAN_KMOD_VM_OP_MODE_DEFER_TO_NEXT_IDLE_POINT,
};

/* VM operation type. */
enum pan_kmod_vm_op_type {
   /* Map a buffer object. */
   PAN_KMOD_VM_OP_TYPE_MAP,

   /* Unmap a VA range. */
   PAN_KMOD_VM_OP_TYPE_UNMAP,

   /* Do nothing. Used as a way to execute sync operations on a VM queue,
    * without touching the VM.
    */
   PAN_KMOD_VM_OP_TYPE_SYNC_ONLY,
};

/* VM operation data. */
struct pan_kmod_vm_op {
   /* The type of operation being requested. */
   enum pan_kmod_vm_op_type type;

   /* VA range. */
   struct {
      /* Start of the VA range.
       * Must be PAN_KMOD_VM_MAP_AUTO_VA if PAN_KMOD_VM_FLAG_AUTO_VA was set
       * at VM creation time. In that case, the allocated VA is returned
       * in this field.
       */
      uint64_t start;

      /* Size of the VA range */
      uint64_t size;
   } va;

   union {
      /* Arguments specific to map operations. */
      struct {
         /* Buffer object to map. */
         struct pan_kmod_bo *bo;

         /* Offset in the buffer object. */
         off_t bo_offset;
      } map;
   };

   /* Synchronization operations attached to the VM operation. */
   struct {
      /* Number of synchronization operations. Must be zero if mode is
       * PAN_KMOD_VM_OP_MODE_IMMEDIATE or PAN_KMOD_VM_OP_MODE_WAIT_IDLE.
       */
      uint32_t count;

      /* Array of synchronization operation descriptors. NULL if count is zero. */
      const struct pan_kmod_sync_op *array;
   } signal, wait;

   /* Combination of supported_vm_op_flags flags. */
   uint32_t flags;
};

/* VM state. */
enum pan_kmod_vm_state {
   PAN_KMOD_VM_USABLE,
   PAN_KMOD_VM_FAULTY,
};

/* Device flags. */
enum pan_kmod_dev_flags {
   /* Set when the fd passed to pan_kmod_create() is expected to be
    * owned by the device, iff the device creation succeeded.
    */
   PAN_KMOD_DEV_FLAG_OWNS_FD = (1 << 0),

   /* Force BO syncs through the kernel. */
   PAN_KMOD_DEV_FLAG_MMAP_SYNC_THROUGH_KERNEL = (1 << 1),
};

/* Encode a virtual address range. */
struct pan_kmod_va_range {
   /* Start of the VA range. */
   uint64_t start;

   /* Size of the VA range. */
   uint64_t size;
};

/* KMD information. */
struct pan_kmod_driver {
   /* KMD version. */
   struct {
      uint32_t major;
      uint32_t minor;
   } version;
};

struct pan_kmod_perf_block_config {
   BITSET_DECLARE(counters, MALI_PERF_MAX_COUNTERS_PER_BLOCK);
};

struct pan_kmod_perf_config {
   uint64_t sampling_period_ns;
   uint8_t counter_set;
   struct pan_kmod_perf_block_config blocks[MALI_PERF_BLOCK_TYPE_COUNT];
};

struct pan_kmod_perf_caps {
   uint64_t min_sampling_period_ns;
};

/* Perf session. */
struct pan_kmod_perf_session {
   /* Device this perf session was created from. */
   struct pan_kmod_dev *dev;

   /* Current configuration of the perfcnt session. */
   struct pan_kmod_perf_config config;

   /* Backend implementation for the mali_perf layer. */
   struct mali_perf_backend mali_perf_backend;

   /* Perf counter capabilities. */
   struct pan_kmod_perf_caps caps;
};

/* KMD backend vtable.
 *
 * All methods described there are mandatory, unless explicitly flagged as
 * optional.
 */
/* --------------------------------------------------------------------------
 * Queue groups, tiler heaps and submission
 *
 * The boundary between the UMD and the KMD differs a lot between panthor and
 * kbase, so these ops are cut along *ownership* rather than around ioctl
 * shapes:
 *
 * - panthor: the kernel allocates the queue ring buffers, owns the doorbell
 * and writes the CALL instructions when a group is submitted.  Userspace
 * only hands it the CS chunk address.  The group/queue handles it returns
 * are opaque to us.
 *
 * - kbase: userspace allocates each ring buffer, mmaps the three user-io
 * pages, writes the CALL instructions into the ring buffer itself and
 * updates the insert pointer.  Nothing is submitted without that.
 *
 * A caller therefore only describes *what it needs* (how big a ring buffer per
 * queue, how many CS registers a submit may use, how the group is scheduled)
 * and the backend decides who allocates what.  Backends that own the ring
 * buffer may additionally hand the CPU mapping back through
 * pan_kmod_group::queues[] so that a later submit path can write into it; on
 * panthor those fields are left zero, meaning "the KMD owns it, do not touch".
 * ------------------------------------------------------------------------ */

#define PAN_KMOD_MAX_QUEUES_PER_GROUP 8

/* Per-queue description passed to pan_kmod_group_create(). */
struct pan_kmod_group_queue_info {
   /* Scheduling priority of this queue inside the group. */
   uint32_t priority;

   /* Size of the ring buffer this queue needs. The backend owns the buffer. */
   uint32_t ringbuf_size;

   /* Upper bound on the number of CS registers a submit to this queue may
    * use. kbase stores it; panthor has no place for it in
    * DRM_IOCTL_PANTHOR_GROUP_CREATE and ignores it.
    */
   uint32_t cs_reg_count;
};

struct pan_kmod_group_create_info {
   uint64_t compute_core_mask;
   uint64_t fragment_core_mask;
   uint64_t tiler_core_mask;
   uint32_t max_compute_cores;
   uint32_t max_fragment_cores;
   uint32_t max_tiler_cores;
   uint32_t priority;
   uint32_t queue_count;
   const struct pan_kmod_group_queue_info *queues;

   /* VM the group's memory lives in; 0 for backends with a single implicit
    * VM (kbase).
    */
   uint32_t vm_id;

   /* CS interface exception handlers this group has installed.
    *
    * kbase passes this straight into the group-create ioctl's `csi_handlers`
    * field, which is what tells the FIRMWARE that the group can be asked to run
    * an exception handler itself instead of the kernel tearing the group down.
    * panthor has no such field (its kernel owns the tiler heap), so it ignores
    * this.
    */
   uint32_t csi_handlers;
};

/* (diagnostic only): BO classes reported by the kbase backend's 5 s
 * resource line. PAN_KMOD_BO_DIAG_QUARANTINE is not a class a BO is created
 * with -- it is reported as "how many BOs the quarantine is holding back".
 */
enum pan_kmod_bo_diag_class {
   PAN_KMOD_BO_DIAG_USER = 0,
   PAN_KMOD_BO_DIAG_CS,
   PAN_KMOD_BO_DIAG_DESC,
   PAN_KMOD_BO_DIAG_TLS,
   PAN_KMOD_BO_DIAG_VARYING,
   PAN_KMOD_BO_DIAG_OTHER,
   PAN_KMOD_BO_DIAG_CLASS_COUNT,
};

/* Tag a BO with its class.  Callers that do not classify leave the default
 * (PAN_KMOD_BO_DIAG_OTHER, i.e. zero).  A no-op outside diagnostic builds. */
void pan_kmod_bo_diag_set_class(struct pan_kmod_bo *bo, unsigned cls);

/* pan_kmod_group_create_info::csi_handlers bits.  The kbase values are
 * BASE_CSF_EXCEPTION_HANDLER_FLAGS_MASK / BASE_CSF_TILER_OOM_EXCEPTION_FLAG;
 * they are mirrored here so the Vulkan driver does not have to include a kbase
 * UAPI header.
 */
#define PAN_KMOD_GROUP_CSI_HANDLER_TILER_OOM (1u << 0)

/* Group state flags. They mirror DRM_PANTHOR_GROUP_STATE_*, so that panthor can
 * pass the ioctl result through untouched; kbase maps its own fault reporting
 * onto the same bits.
 */
enum pan_kmod_group_state {
   /* Group had unfinished jobs (panthor); unused by kbase so far. */
   PAN_KMOD_GROUP_STATE_TIMEDOUT = 1 << 0,

   /* Group faced a fatal fault and has to be destroyed and recreated. */
   PAN_KMOD_GROUP_STATE_FATAL_FAULT = 1 << 1,

   /* Group was killed by a reset caused by another group. */
   PAN_KMOD_GROUP_STATE_INNOCENT = 1 << 2,
};

/* Optional fault payload that a backend can hand back alongside a non-zero
 * group state.  kbase gets it from the base_csf_notification it reads off
 * /dev/mali0; panthor has no equivalent (drm_panthor_group_get_state returns
 * the bitmask alone) and leaves it zeroed.
 */
struct pan_kmod_group_error {
   /* One of the base_gpu_queue_group_error_type values of the KMD that
    * reported it, or PAN_KMOD_GROUP_ERROR_NONE when there is nothing to
    * report.  Deliberately a plain uint32_t so panvk does not have to know
    * any backend's header.
    */
   uint32_t type;
   uint32_t queue_index;
   uint32_t status;
   uint64_t sideband;
};
#define PAN_KMOD_GROUP_ERROR_NONE 0xffffffffu

struct pan_kmod_tiler_heap_create_info {
   uint32_t vm_id;
   uint32_t chunk_size;
   uint32_t initial_chunk_count;
   uint32_t max_chunks;
   uint32_t target_in_flight;

   /* GPU VA of the buffer descriptor the firmware uses for tiler heap
    * reclaims. kbase's CS_TILER_HEAP_INIT_1_13 takes it; panthor does not.
    */
   uint64_t buf_desc_va;
};

struct pan_kmod_tiler_heap_out {
   /* Backend handle to pass to pan_kmod_tiler_heap_destroy(). */
   uint32_t handle;

   /* GPU VA of the heap context. */
   uint64_t heap_ctx_va;

   /* GPU VA of the first chunk. */
   uint64_t first_chunk_va;
};

/* Synchronization operation attached to a group submit.
 *
 * PROVISIONAL: the final submit/sync shape is decided by the submit path design
 * (probe/docs/kbase-submit-sync-design.md).  The flags intentionally mirror
 * DRM_PANTHOR_SYNC_OP_* so that the panthor backend can pass them through.
 */
struct pan_kmod_group_sync_op {
   uint32_t flags;
   uint32_t handle;
   uint64_t point;
};

#define PAN_KMOD_GROUP_SYNC_HANDLE_TYPE_MASK 0xff
#define PAN_KMOD_GROUP_SYNC_HANDLE_TYPE_SYNCOBJ 0
#define PAN_KMOD_GROUP_SYNC_HANDLE_TYPE_TIMELINE_SYNCOBJ 1
#define PAN_KMOD_GROUP_SYNC_WAIT (0 << 8)
#define PAN_KMOD_GROUP_SYNC_SIGNAL (1 << 8)

struct pan_kmod_group_submit_queue {
   /* Index of the queue inside the group. */
   uint32_t index;

   /* CS chunk to execute. */
   uint64_t stream_addr;
   uint32_t stream_size;

   uint32_t latest_flush;

   /* Synchronization operations for this queue. */
   uint32_t sync_count;
   const struct pan_kmod_group_sync_op *syncs;

   /* PROVISIONAL (kbase): GPU VA of the ring buffer to submit from, and the
    * insert delta the backend has to publish. panthor ignores both.
    */
   uint64_t ringbuf_va;
};

/* PROVISIONAL: see struct pan_kmod_group_sync_op. */
struct pan_kmod_group_submit {
   uint32_t group_handle;
   uint32_t queue_count;
   const struct pan_kmod_group_submit_queue *queues;
};

struct pan_kmod_ops {
   /* Create a pan_kmod_dev object.
    * Return NULL if the creation fails for any reason.
    */
   struct pan_kmod_dev *(*dev_create)(
      int fd, uint32_t flags, const struct pan_kmod_driver *drv_info,
      const struct pan_kmod_allocator *allocator);

   /* Destroy a pan_kmod_dev object. */
   void (*dev_destroy)(struct pan_kmod_dev *dev);

   /* Query the maxium user VA range.
    * Users are free to use a subset of this range if they need less VA space.
    * This method is optional, when not specified, kmod assumes the whole VA
    * space (extracted from MMU_FEATURES.VA_BITS) is usable.
    */
   struct pan_kmod_va_range (*dev_query_user_va_range)(
      const struct pan_kmod_dev *dev);

   /* Allocate a buffer object.
    * Return NULL if the creation fails for any reason.
    */
   struct pan_kmod_bo *(*bo_alloc)(struct pan_kmod_dev *dev,
                                   struct pan_kmod_vm *exclusive_vm,
                                   uint64_t size, uint32_t flags);

   /* Free buffer object. */
   void (*bo_free)(struct pan_kmod_bo *bo);

   /* Import a buffer object.
    * Return NULL if the import fails for any reason.
    */
   struct pan_kmod_bo *(*bo_import)(struct pan_kmod_dev *dev, uint32_t handle,
                                    uint64_t size);

   /* Import a buffer object from a dma-buf fd.
    *
    * Optional.  The generic pan_kmod_bo_import() path goes through
    * drmPrimeFDToHandle(), which only exists for DRM devices; a backend whose
    * device node is not a DRM one (kbase) implements the fd import itself and
    * pan_kmod_bo_import() calls this instead.  In that case the backend owns
    * the handle namespace and any per-BO import de-duplication.
    */
   struct pan_kmod_bo *(*bo_import_fd)(struct pan_kmod_dev *dev, int fd);

   /* Post export operations.
    * Return 0 on success, -1 otherwise.
    * This method is optional.
    */
   int (*bo_export)(struct pan_kmod_bo *bo, int dmabuf_fd);

   /* Get the file offset to use to mmap() a buffer object. */
   off_t (*bo_get_mmap_offset)(struct pan_kmod_bo *bo);

   /* Map a buffer object.
    *
    * Optional.  The generic path is mmap(dev->fd, bo_get_mmap_offset(bo)),
    * which is all a DRM backend needs.  A SAME_VA backend has to observe the
    * resulting address (it is simultaneously the GPU VA) and therefore maps
    * the BO itself; pan_kmod_bo_mmap() uses this when it is provided.
    */
   void *(*bo_mmap)(struct pan_kmod_bo *bo, int prot, int flags,
                    void *host_addr);

   /* Unmap a buffer object mapped through ->bo_mmap().
    *
    * Optional.  Backends where the mapping *is* the GPU mapping use this to
    * release the region; pan_kmod_bo_munmap() calls it when provided.
    */
   void (*bo_munmap)(struct pan_kmod_bo *bo);

   /* Flush the pending BO map syncs. */
   int (*flush_bo_map_syncs)(struct pan_kmod_dev *dev);

   /* Wait for a buffer object to be ready for read or read/write accesses. */
   bool (*bo_wait)(struct pan_kmod_bo *bo, int64_t timeout_ns,
                   bool for_read_only_access);

   /* Make a buffer object evictable. This method is optional. */
   void (*bo_make_evictable)(struct pan_kmod_bo *bo);

   /* Make the buffer object unevictable. This method is optional. */
   bool (*bo_make_unevictable)(struct pan_kmod_bo *bo);

   /* Create a VM object. */
   struct pan_kmod_vm *(*vm_create)(struct pan_kmod_dev *dev, uint32_t flags,
                                    uint64_t va_start, uint64_t va_range);

   /* Destroy a VM object. */
   void (*vm_destroy)(struct pan_kmod_vm *vm);

   /* Execute VM operations.
    * Return 0 if the submission suceeds, -1 otherwise.
    * For PAN_KMOD_VM_OP_MODE_IMMEDIATE submissions, the return value also
    * reflects the successfulness of the VM operation, for other modes,
    * if any of the VM operation fails, the VM might be flagged as unusable
    * and users should create a new VM to recover.
    */
   int (*vm_bind)(struct pan_kmod_vm *vm, enum pan_kmod_vm_op_mode mode,
                  struct pan_kmod_vm_op *ops, uint32_t op_count);

   /* Query the VM state.
    * This method is optional. When missing the VM is assumed to always be
    * usable.
    */
   enum pan_kmod_vm_state (*vm_query_state)(struct pan_kmod_vm *vm);

   /* Query the current GPU timestamp */
   uint64_t (*query_timestamp)(const struct pan_kmod_dev *dev);

   /* Query the CSF interface information.  Only meaningful for backends that
    * drive a CSF-capable GPU.  The returned structure is owned by the backend
    * and stays valid until dev_destroy().
    */
   const struct drm_panthor_csif_info *(*dev_query_csif_info)(
      const struct pan_kmod_dev *dev);

   /* Latest cache-flush ID. */
   uint32_t (*dev_query_flush_id)(const struct pan_kmod_dev *dev);

   /* Create a scheduling group and the queues it contains.
    * Return 0 on success and fill @group_handle, -1 otherwise.
    */
   int (*group_create)(struct pan_kmod_dev *dev,
                       const struct pan_kmod_group_create_info *info,
                       uint32_t *group_handle);

   /* Destroy a group created by ->group_create(). */
   void (*group_destroy)(struct pan_kmod_dev *dev, uint32_t group_handle);

   /* Submit work to a group.
    * PROVISIONAL: signature subject to the submit path design.
    */
   int (*group_submit)(struct pan_kmod_dev *dev,
                       const struct pan_kmod_group_submit *submit);

   /* Query the state of a group (combination of pan_kmod_group_state).
    * @error may be NULL; when it is not, a backend that has a fault payload
    * fills it in (type set to PAN_KMOD_GROUP_ERROR_NONE when there is none).
    */
   int (*group_get_state)(struct pan_kmod_dev *dev, uint32_t group_handle,
                          uint32_t *state, struct pan_kmod_group_error *error);

   /* Nudge the firmware into re-evaluating the SYNC_WAIT64s parked on a
    * timeline object.  This is the CPU->GPU direction of the event channel and
    * the whole of vkSignalSemaphore on kbase; panthor does not need it (its
    * sync objects are DRM syncobjs).  Optional: NULL means "not supported".
    */
   int (*cs_event_signal)(struct pan_kmod_dev *dev);

   /* kbase: place a queue's initialisation stream at the start of its ring
    * buffer WITHOUT publishing CS_INSERT, so that the first real submission
    * kicks "init + CALL" in one go.  panthor gets this for free: its kernel
    * submits the init stream at queue creation time.  Optional: NULL means the
    * KMD already does it.
    */
   int (*group_queue_preload)(struct pan_kmod_dev *dev, uint32_t group_handle,
                              uint32_t queue_index, uint64_t stream_addr,
                              uint32_t stream_size);

   /* kbase: the group's per-queue 64-bit sync objects, which the submit path
    * signals with a system-scope SYNC_ADD64 after the CALL.  panthor keeps the
    * same objects but never exposes them (its kernel owns the fence chain).
    * Optional.
    */
   int (*group_queue_sync)(struct pan_kmod_dev *dev, uint32_t group_handle,
                           uint32_t queue_index, uint64_t *gpu_va,
                           void **host_addr);

   /* Create/destroy the tiler heap used by the vertex/tiler queues. */
   int (*tiler_heap_create)(struct pan_kmod_dev *dev,
                            const struct pan_kmod_tiler_heap_create_info *info,
                            struct pan_kmod_tiler_heap_out *out);
   void (*tiler_heap_destroy)(struct pan_kmod_dev *dev, uint32_t handle);

   /* Optional (kbase): map `size` bytes of the BO at `bo_va` `nents` times
    * back-to-back at one contiguous VA, so a ring buffer can be addressed
    * past its end without a branch (MEM_ALIAS).  Backends that can place two
    * mappings themselves leave these NULL.  Returns 0 on failure.
    * Taken from funnymdzz's kbase backend (kbase_kmod.c:1030-1100,
    * panvk_vX_gpu_queue.c:1106-1140; Mesa licensed).
    */
   uint64_t (*alias_create)(struct pan_kmod_dev *dev, uint64_t bo_va,
                            uint64_t size, uint32_t nents);
   void (*alias_destroy)(struct pan_kmod_dev *dev, uint64_t va, uint64_t size,
                         uint32_t nents);

#ifdef PANVK_KBASE_DIAG
   /* (diagnostic builds only): is `va` inside a BO that is live right now?
    * The frame capture uses it to answer "does the address in this descriptor
    * (or this plane) belong to a BO we still own?", which is the difference
    * between "the GPU was given a stale VA" and "the descriptor is fine".
    * Guarded so the non-diagnostic.so stays byte-identical (PITFALLS 113/115).
    */
   bool (*bo_va_is_live)(struct pan_kmod_dev *dev, uint64_t va);
#endif

   /* Label the BO */
   void (*bo_set_label)(struct pan_kmod_dev *dev, struct pan_kmod_bo *bo, const char *label);

   /* Initialize a perf session. */
   struct pan_kmod_perf_session *(*perf_create)(struct pan_kmod_dev *dev);

   /* Enable perf counters. */
   int (*perf_enable)(struct pan_kmod_perf_session *session,
                      const struct pan_kmod_perf_config *cfg);

   /* Disable perf counters. */
   int (*perf_disable)(struct pan_kmod_perf_session *session);

   /* Sample perf counters. */
   void (*perf_dump)(struct pan_kmod_perf_session *session,
                     struct mali_perf_dump_info *info);

   /* Destroy a perf session. */
   void (*perf_destroy)(struct pan_kmod_perf_session *session);
};

static inline bool
pan_kmod_driver_version_at_least(const struct pan_kmod_driver *driver,
                                 uint32_t major, uint32_t minor)
{
   if (driver->version.major < major)
      return false;

   if (driver->version.major > major)
      return true;

   return driver->version.minor >= minor;
}

enum pan_kmod_bo_sync_type {
   PAN_KMOD_BO_SYNC_CPU_CACHE_FLUSH,
   PAN_KMOD_BO_SYNC_CPU_CACHE_FLUSH_AND_INVALIDATE,
};

/* Used to queue BO sync operations. */
struct pan_kmod_deferred_bo_sync {
   struct pan_kmod_bo *bo;
   uint64_t start;
   uint64_t size;
   enum pan_kmod_bo_sync_type type;
};

/* Device object. */
struct pan_kmod_dev {
   /* FD attached to the device. */
   int fd;

   /* Device flags. */
   uint32_t flags;

   /* KMD backing this device. */
   struct pan_kmod_driver driver;

   /* KMD-agnostic device properties. */
   struct pan_kmod_dev_props props;

   /* kmod backend ops assigned at device creation. */
   const struct pan_kmod_ops *ops;

   /* DRM prime import returns the handle of a pre-existing GEM if we are
    * importing an object that was created by us or previously imported.
    * We need to make sure we return the same pan_kmod_bo in that case,
    * otherwise freeing one pan_kmod_bo will make all other BOs sharing
    * the same handle invalid.
    */
   struct {
      struct util_sparse_array array;
      simple_mtx_t lock;
   } handle_to_bo;

   /* Pending BO syncs. */
   struct {
      bool user_cache_ops_pending;
      struct util_dynarray array;
      simple_mtx_t lock;
   } pending_bo_syncs;

   /* Allocator attached to the device. */
   const struct pan_kmod_allocator *allocator;

   /* User private data. Use pan_kmod_dev_{set,get}_user_priv() to access it. */
   void *user_priv;
};

#define pan_kmod_ioctl(fd, op, arg)                                          \
   ({                                                                        \
      PAN_TRACE_SCOPE(PAN_TRACE_LIB_KMOD, "pan_kmod_ioctl op=" #op);         \
      drmIoctl(fd, op, arg);                                                 \
   })

struct pan_kmod_dev *
pan_kmod_dev_create(int fd, uint32_t flags,
                    const struct pan_kmod_allocator *allocator);

void pan_kmod_dev_destroy(struct pan_kmod_dev *dev);

static inline const struct drm_panthor_csif_info *
pan_kmod_dev_query_csif_info(const struct pan_kmod_dev *dev)
{
   assert(dev->ops->dev_query_csif_info);
   return dev->ops->dev_query_csif_info(dev);
}

static inline uint32_t
pan_kmod_dev_query_flush_id(const struct pan_kmod_dev *dev)
{
   assert(dev->ops->dev_query_flush_id);
   return dev->ops->dev_query_flush_id(dev);
}

static inline int
pan_kmod_group_create(struct pan_kmod_dev *dev,
                      const struct pan_kmod_group_create_info *info,
                      uint32_t *group_handle)
{
   assert(dev->ops->group_create);
   return dev->ops->group_create(dev, info, group_handle);
}

static inline void
pan_kmod_group_destroy(struct pan_kmod_dev *dev, uint32_t group_handle)
{
   assert(dev->ops->group_destroy);
   dev->ops->group_destroy(dev, group_handle);
}

/* kbase: decode and account every pending CSF notification.  The wait path must
 * NOT read() the event fd directly: a raw read() consumes a notification without
 * decoding it, so a group FATAL error is lost and the case looks like a plain
 * timeout (W65 reported "27 crashes, 0 faults" for exactly this reason).
 */
void
pan_kmod_dev_drain_notifications(struct pan_kmod_dev *dev);

/* kbase (W66): at a completion stall, dump the ring state of every queue, prove
 * whether CS_EXTRACT stopped *before* the last published stream, and then try the
 * two cheap wakeups in order -- KBASE_IOCTL_CS_EVENT_SIGNAL, then one more
 * KBASE_IOCTL_CS_QUEUE_KICK -- observing CS_EXTRACT for 1 s after each.  Returns
 * 1 if the event signal moved it, 2 if the re-KICK did, 0 if neither did.
 * Touches no command stream and no counter.
 */
int
pan_kmod_kbase_stall_probe(struct pan_kmod_dev *dev);

/* kbase: the KICK_ONE falsification arm's stall probe. When
 * PANVK_KBASE_KICK_ONE=1 the submit path may publish a queue's CS_INSERT
 * without kicking it; this reads each such queue's user-io output page and logs
 * one `STALL{queue, INSERT, EXTRACT, since_last_kick_ns}` line per episode in
 * which CS_EXTRACT makes no progress for 5 ms. DIAGNOSTIC ONLY: it never
 * kicks, signals or writes, so it cannot rescue the arm it measures. A no-op
 * when the arm is off; safe (and cheap) to call from a wait loop.
 */
void
pan_kmod_kbase_kick_one_probe(struct pan_kmod_dev *dev);

/* (1c): PANVK_KBASE_TRACE, read once and cached. Gates the per-submission
 * instrumentation of the kbase submit path and, in panvk, the four remaining
 * per-submission/per-wait lines (kbase sync wait x2, subqueue CALL target, W67
 * wrapper generated). Not related to GPU behaviour: only logging.
 */
bool
pan_kmod_trace(void);

/* kbase: the safety net of the hybrid doorbell policy
 * (PANVK_KBASE_DOORBELL=1). A doorbell ring is not a scheduling request the
 * kernel has to honour, so a stalled group gets one more
 * KBASE_IOCTL_CS_QUEUE_KICK for its first lagging queue, logged as
 * `RESCUE{group_stall_ns, kicked_queue, lagging=[qN:INSERT=/EXTRACT=...]}`.
 *
 * the decision is GROUP level. The group's last-progress moment is
 * refreshed by any queue's CS_EXTRACT advance and by any subqueue's completion
 * cell change; the rescue fires only when something is behind AND that moment is
 * at least T old (PANVK_KBASE_RESCUE_MS, default 2). One rescue per group-level
 * stall event; any progress ends the event. This replaces per-queue
 * "1 ms without movement" rule, which could not tell a real stall from one
 * subqueue waiting on another one's fence (SYNC_WAIT) and therefore rescued
 * dependency waits (observed as 2.5-3.8 KICKs per submission at inflight=1).
 * A no-op unless the hybrid arm is on; safe to call from a wait loop.
 */
void
pan_kmod_kbase_doorbell_rescue(struct pan_kmod_dev *dev);

static inline int
pan_kmod_group_submit(struct pan_kmod_dev *dev,
                      const struct pan_kmod_group_submit *submit)
{
   assert(dev->ops->group_submit);
   return dev->ops->group_submit(dev, submit);
}

static inline int
pan_kmod_group_queue_preload(struct pan_kmod_dev *dev, uint32_t group_handle,
                             uint32_t queue_index, uint64_t stream_addr,
                             uint32_t stream_size)
{
   if (!dev->ops->group_queue_preload)
      return 0;

   return dev->ops->group_queue_preload(dev, group_handle, queue_index,
                                        stream_addr, stream_size);
}

static inline int
pan_kmod_group_queue_sync(struct pan_kmod_dev *dev, uint32_t group_handle,
                          uint32_t queue_index, uint64_t *gpu_va,
                          void **host_addr)
{
   if (!dev->ops->group_queue_sync)
      return -1;

   return dev->ops->group_queue_sync(dev, group_handle, queue_index, gpu_va,
                                     host_addr);
}

static inline int
pan_kmod_dev_cs_event_signal(struct pan_kmod_dev *dev)
{
   if (!dev->ops->cs_event_signal)
      return -1;

   return dev->ops->cs_event_signal(dev);
}

static inline int
pan_kmod_group_get_state(struct pan_kmod_dev *dev, uint32_t group_handle,
                         uint32_t *state, struct pan_kmod_group_error *error)
{
   assert(dev->ops->group_get_state);

   if (error)
      memset(error, 0xff, sizeof(*error));

   return dev->ops->group_get_state(dev, group_handle, state, error);
}

static inline int
pan_kmod_tiler_heap_create(struct pan_kmod_dev *dev,
                           const struct pan_kmod_tiler_heap_create_info *info,
                           struct pan_kmod_tiler_heap_out *out)
{
   assert(dev->ops->tiler_heap_create);
   return dev->ops->tiler_heap_create(dev, info, out);
}

static inline void
pan_kmod_tiler_heap_destroy(struct pan_kmod_dev *dev, uint32_t handle)
{
   assert(dev->ops->tiler_heap_destroy);
   dev->ops->tiler_heap_destroy(dev, handle);
}

static inline bool
pan_kmod_has_alias(struct pan_kmod_dev *dev)
{
   return dev->ops->alias_create != NULL;
}

#ifdef PANVK_KBASE_DIAG
static inline bool
pan_kmod_bo_va_is_live(struct pan_kmod_dev *dev, uint64_t va)
{
   return dev->ops->bo_va_is_live ? dev->ops->bo_va_is_live(dev, va) : false;
}

/* Read-only VA -> CPU translation for the frame capture; defined in
 * kbase_kmod.c, same diagnostic build.  Returns the mapping base (NULL when no
 * live BO covers the range, MAP_FAILED when the mapping failed) and the offset
 * and length the caller needs to read at `va` and to release the mapping. */
void *kbase_kmod_bo_map_va(struct pan_kmod_dev *dev, uint64_t va, uint64_t size,
                           uint64_t *off, uint64_t *map_size);
#endif

static inline uint64_t
pan_kmod_alias_create(struct pan_kmod_dev *dev, uint64_t bo_va, uint64_t size,
                      uint32_t nents)
{
   return dev->ops->alias_create(dev, bo_va, size, nents);
}

static inline void
pan_kmod_alias_destroy(struct pan_kmod_dev *dev, uint64_t va, uint64_t size,
                        uint32_t nents)
{
   if (dev->ops->alias_destroy)
      dev->ops->alias_destroy(dev, va, size, nents);
}

static inline struct pan_kmod_va_range
pan_kmod_dev_query_user_va_range(const struct pan_kmod_dev *dev)
{
   if (dev->ops->dev_query_user_va_range)
      return dev->ops->dev_query_user_va_range(dev);

   return (struct pan_kmod_va_range){
      .start = 0,
      .size = 1ull << MMU_FEATURES_VA_BITS(dev->props.mmu_features),
   };
}

static inline void
pan_kmod_dev_set_user_priv(struct pan_kmod_dev *dev, void *data)
{
   dev->user_priv = data;
}

static inline void *
pan_kmod_dev_get_user_priv(struct pan_kmod_dev *dev)
{
   return dev->user_priv;
}

struct pan_kmod_bo *pan_kmod_bo_alloc(struct pan_kmod_dev *dev,
                                      struct pan_kmod_vm *exclusive_vm,
                                      uint64_t size, uint32_t flags);

static inline struct pan_kmod_bo *
pan_kmod_bo_get(struct pan_kmod_bo *bo)
{
   if (!bo)
      return NULL;

   ASSERTED int32_t refcnt = p_atomic_inc_return(&bo->refcnt);

   /* If refcnt was zero before our increment, we're in trouble. */
   assert(refcnt > 1);

   return bo;
}

void pan_kmod_bo_put(struct pan_kmod_bo *bo);

static inline void *
pan_kmod_bo_cmdxchg_user_priv(struct pan_kmod_bo *bo, void *old_data,
                              void *new_data)
{
   return (void *)p_atomic_cmpxchg((uintptr_t *)&bo->user_priv,
                                   (uintptr_t)old_data, (uintptr_t)new_data);
}

static inline void
pan_kmod_bo_set_user_priv(struct pan_kmod_bo *bo, void *data)
{
   bo->user_priv = data;
}

static inline void *
pan_kmod_bo_get_user_priv(const struct pan_kmod_bo *bo)
{
   return bo->user_priv;
}

struct pan_kmod_bo *pan_kmod_bo_import(struct pan_kmod_dev *dev, int fd);

static inline int
pan_kmod_bo_export(struct pan_kmod_bo *bo)
{
   PAN_TRACE_FUNC(PAN_TRACE_LIB_KMOD);

   int fd;

   if (drmPrimeHandleToFD(bo->dev->fd, bo->handle, DRM_CLOEXEC | DRM_RDWR,
                          &fd)) {
      mesa_loge("drmPrimeHandleToFD() failed (err=%d)", errno);
      return -1;
   }

   if (bo->dev->ops->bo_export && bo->dev->ops->bo_export(bo, fd)) {
      close(fd);
      return -1;
   }

   bo->flags |= PAN_KMOD_BO_FLAG_EXPORTED;
   return fd;
}

static inline bool
pan_kmod_bo_wait(struct pan_kmod_bo *bo, int64_t timeout_ns,
                 bool for_read_only_access)
{
   PAN_TRACE_FUNC(PAN_TRACE_LIB_KMOD);

   return bo->dev->ops->bo_wait(bo, timeout_ns, for_read_only_access);
}

static inline void
pan_kmod_bo_make_evictable(struct pan_kmod_bo *bo)
{
   if (bo->dev->ops->bo_make_evictable)
      bo->dev->ops->bo_make_evictable(bo);
}

static inline bool
pan_kmod_bo_make_unevictable(struct pan_kmod_bo *bo)
{
   if (bo->dev->ops->bo_make_unevictable)
      return bo->dev->ops->bo_make_unevictable(bo);

   return true;
}

static inline void *
pan_kmod_bo_mmap(struct pan_kmod_bo *bo, int prot, int flags, void *host_addr)
{
   PAN_TRACE_FUNC(PAN_TRACE_LIB_KMOD);

   off_t mmap_offset;

   /* Don't bother trying an mmap() if it's not allowed. */
   if (bo->flags & PAN_KMOD_BO_FLAG_NO_MMAP)
      return MAP_FAILED;

   if (bo->dev->ops->bo_mmap)
      return bo->dev->ops->bo_mmap(bo, prot, flags, host_addr);

   mmap_offset = bo->dev->ops->bo_get_mmap_offset(bo);
   if (mmap_offset < 0)
      return MAP_FAILED;

   host_addr =
      os_mmap(host_addr, bo->size, prot, flags, bo->dev->fd, mmap_offset);
   if (host_addr == MAP_FAILED)
      mesa_loge("mmap(..., size=%" PRIu64 ", prot=%d, flags=0x%x) failed: %s",
                bo->size, prot, flags, strerror(errno));

   return host_addr;
}

static inline void
pan_kmod_bo_munmap(struct pan_kmod_bo *bo)
{
   PAN_TRACE_FUNC(PAN_TRACE_LIB_KMOD);

   if (bo->dev->ops->bo_munmap)
      bo->dev->ops->bo_munmap(bo);
}

static inline bool
pan_kmod_can_sync_bo_map_from_userland(struct pan_kmod_dev *dev)
{
   return util_has_cache_ops() &&
          !(dev->flags & PAN_KMOD_DEV_FLAG_MMAP_SYNC_THROUGH_KERNEL);
}

void pan_kmod_queue_bo_map_sync(struct pan_kmod_bo *bo, uint64_t bo_offset,
                                void *cpu_ptr, uint64_t range,
                                enum pan_kmod_bo_sync_type type);

void pan_kmod_flush_bo_map_syncs(struct pan_kmod_dev *dev);

/* W100: register a CQS wait with the kernel so the CSG SYNC_UPDATE interrupt has
 * something of ours to wake.  Returns 0 on success, -1 if the KCPU queue could
 * not be created or the command could not be enqueued.  kbase-only. */
int pan_kmod_kbase_cqs_wait_operation(struct pan_kmod_dev *dev,
                                      uint64_t obj_addr, uint64_t target);

/* W133: 取一条队列 user-io 的 CS_EXTRACT / CS_INSERT 宿主地址（输出页 / 输入页），
 * 供 panvk 的观察仪器忙轮询采样（纯 CPU 读，不动指令流）。kbase-only。 */

int pan_kmod_kbase_group_queue_user_io_regs(struct pan_kmod_dev *dev,
                                            uint32_t group_handle,
                                            uint32_t queue_index,
                                            const volatile uint64_t **extract,
                                            const volatile uint64_t **insert);

/* W165: has a CSF fatal been decoded, when, and what was it (pure CPU). */
bool pan_kmod_kbase_csf_fault_seen(struct pan_kmod_dev *dev);
uint64_t pan_kmod_kbase_csf_fault_time(struct pan_kmod_dev *dev);
uint32_t pan_kmod_kbase_csf_fault_status(struct pan_kmod_dev *dev);
void pan_kmod_kbase_csf_fault_info(struct pan_kmod_dev *dev, uint32_t *type,
                                   uint32_t *queue, uint32_t *status,
                                   uint64_t *sideband);

/* W165 step 3: BO attribution + safe read for the address-provenance trace. */
bool pan_kmod_kbase_w165_probe_va(struct pan_kmod_dev *dev, uint64_t va,
                                  uint64_t *bo_base, uint64_t *bo_size,
                                  const char **label, const void **host8);
static inline void
pan_kmod_set_bo_label(struct pan_kmod_dev *dev, struct pan_kmod_bo *bo, const char *label)
{
   PAN_TRACE_FUNC(PAN_TRACE_LIB_KMOD);

   if (dev->ops->bo_set_label)
      dev->ops->bo_set_label(dev, bo, label);
}

static inline uint64_t
pan_kmod_bo_size(struct pan_kmod_bo *bo)
{
   return bo->size;
}

static inline uint32_t
pan_kmod_bo_handle(struct pan_kmod_bo *bo)
{
   return bo->handle;
}

static inline struct pan_kmod_vm *
pan_kmod_vm_create(struct pan_kmod_dev *dev, uint32_t flags, uint64_t va_start,
                   uint64_t va_range)
{
   PAN_TRACE_FUNC(PAN_TRACE_LIB_KMOD);

   return dev->ops->vm_create(dev, flags, va_start, va_range);
}

static inline void
pan_kmod_vm_destroy(struct pan_kmod_vm *vm)
{
   PAN_TRACE_FUNC(PAN_TRACE_LIB_KMOD);

   vm->dev->ops->vm_destroy(vm);
}

static inline enum pan_kmod_vm_state
pan_kmod_vm_query_state(struct pan_kmod_vm *vm)
{
   if (vm->dev->ops->vm_query_state)
      return vm->dev->ops->vm_query_state(vm);

   return PAN_KMOD_VM_USABLE;
}

static inline uint32_t
pan_kmod_vm_handle(struct pan_kmod_vm *vm)
{
   return vm->handle;
}

static inline uint64_t
pan_kmod_query_timestamp(const struct pan_kmod_dev *dev)
{
   return dev->ops->query_timestamp(dev);
}

static inline bool
pan_kmod_vm_supports_native_sparse(struct pan_kmod_vm *vm)
{
   return vm->dev->props.supported_vm_op_flags & PAN_KMOD_VM_OP_OP_MAP_SPARSE;
}

static inline struct pan_kmod_bo *
pan_kmod_get_dummy_object(struct pan_kmod_vm *vm)
{
   assert(!pan_kmod_vm_supports_native_sparse(vm));

   simple_mtx_lock(&vm->sparse_dummy.lock);

   if (!vm->sparse_dummy.bo) {
      struct pan_kmod_bo *bo = pan_kmod_bo_alloc(vm->dev, vm, PAN_PGSIZE_2M,
                                                 PAN_KMOD_BO_FLAG_NO_MMAP);
      if (!bo)
         goto dummy_exit;
      vm->sparse_dummy.bo = bo;
   }

dummy_exit:
   simple_mtx_unlock(&vm->sparse_dummy.lock);
   return vm->sparse_dummy.bo;
}

struct pan_kmod_vm_multi_op_ctx {
   struct pan_kmod_vm *vm;
   enum pan_kmod_vm_op_mode mode;
   struct {
      struct pan_kmod_vm_op *array;
      uint32_t capacity;
      uint32_t count;
   } ops;
};

static inline void
pan_kmod_vm_multi_op_init(struct pan_kmod_vm_multi_op_ctx *ctx,
                          struct pan_kmod_vm *vm, enum pan_kmod_vm_op_mode mode,
                          struct pan_kmod_vm_op *storage,
                          uint32_t storage_capacity, struct pan_kmod_vm_op *ops)
{
   *ctx = (struct pan_kmod_vm_multi_op_ctx){
      .vm = vm,
      .mode = mode,
      .ops = {
            .array = storage,
            .capacity = storage_capacity,
            .count = 0,
      },
   };
}

static inline int
pan_kmod_vm_multi_op_flush(struct pan_kmod_vm_multi_op_ctx *ctx)
{
   uint32_t count = ctx->ops.count;

   if (!count)
      return 0;

   ctx->ops.count = 0;
   return ctx->vm->dev->ops->vm_bind(ctx->vm, ctx->mode, ctx->ops.array, count);
}

static inline int
pan_kmod_vm_multi_op_emulate_sparse(struct pan_kmod_vm_multi_op_ctx *ctx,
                                    const struct pan_kmod_vm_op *op);

static inline int
pan_kmod_vm_multi_op_push(struct pan_kmod_vm_multi_op_ctx *ctx,
                          const struct pan_kmod_vm_op *op)
{
   if (op->type == PAN_KMOD_VM_OP_TYPE_MAP &&
       (op->flags & PAN_KMOD_VM_OP_OP_MAP_SPARSE) &&
       !pan_kmod_vm_supports_native_sparse(ctx->vm))
      return pan_kmod_vm_multi_op_emulate_sparse(ctx, op);

   if (ctx->ops.count == ctx->ops.capacity) {
      int ret = pan_kmod_vm_multi_op_flush(ctx);
      if (ret)
         return ret;
   }

   assert(ctx->ops.count < ctx->ops.capacity);
   ctx->ops.array[ctx->ops.count++] = *op;

   return 0;
}

static inline int
pan_kmod_vm_multi_op_emulate_sparse(struct pan_kmod_vm_multi_op_ctx *ctx,
                                    const struct pan_kmod_vm_op *op)
{
   /* Break it down */
   struct pan_kmod_bo *dummy = pan_kmod_get_dummy_object(ctx->vm);
   if (!dummy)
      return -1;

   uint64_t dummy_size = dummy->size;
   uint64_t size = op->va.size;
   uint64_t off = 0;
   uint64_t base_va = op->va.start;

   while (off < size) {
      uint64_t va = base_va + off;
      off_t bo_offset = va & (dummy_size - 1);
      uint64_t va_range = MIN2(dummy_size - bo_offset, size - off);

      struct pan_kmod_vm_op bhop = {
         .type = PAN_KMOD_VM_OP_TYPE_MAP,
         .va = {
            .start = va,
            .size = va_range,
         },
         .map = {
            .bo = dummy,
            .bo_offset = bo_offset,
         },
         .flags = op->flags & ~PAN_KMOD_VM_OP_OP_MAP_SPARSE,
      };

      if (off == 0)
         bhop.wait = op->wait;

      if ((off + va_range) >= size)
         bhop.signal = op->signal;

      int ret = pan_kmod_vm_multi_op_push(ctx, &bhop);
      if (ret)
         return ret;

      off += va_range;
   }

   return 0;
}

static inline bool
pan_kmod_vm_bind_needs_split(struct pan_kmod_vm *vm, struct pan_kmod_vm_op *ops,
                             uint32_t op_count)
{
   for (uint32_t i = 0; i < op_count; i++) {
      if (ops[i].flags & PAN_KMOD_VM_OP_OP_MAP_SPARSE &&
          !pan_kmod_vm_supports_native_sparse(vm))
         return true;
   }

   return false;
}

static inline int
pan_kmod_vm_bind(struct pan_kmod_vm *vm, enum pan_kmod_vm_op_mode mode,
                 struct pan_kmod_vm_op *ops, uint32_t op_count)
{
   PAN_TRACE_FUNC(PAN_TRACE_LIB_KMOD);

   if (!pan_kmod_vm_bind_needs_split(vm, ops, op_count))
      return vm->dev->ops->vm_bind(vm, mode, ops, op_count);

   struct pan_kmod_vm_op storage[16];
   struct pan_kmod_vm_multi_op_ctx ctx;

   pan_kmod_vm_multi_op_init(&ctx, vm, mode, storage, ARRAY_SIZE(storage), ops);

   for (uint32_t i = 0; i < op_count; i++) {
      /* VA propagation doesn't work well with the automatic flushing done by
       * multi_op. Make sure the flag is never set if we enter that path.
       */
      assert(ops[i].va.start != PAN_KMOD_VM_MAP_AUTO_VA);
      int ret = pan_kmod_vm_multi_op_push(&ctx, &ops[i]);
      if (ret)
         return ret;
   }

   return pan_kmod_vm_multi_op_flush(&ctx);
}

static inline uint64_t
pan_kmod_timestamp_cycles_to_ns(const struct pan_kmod_dev *dev,
                                uint64_t cycles)
{
   return (uint64_t)(dev->props.timestamp_cycles_to_ns_factor * cycles);
}

static inline struct pan_kmod_perf_session *
pan_kmod_perf_create(struct pan_kmod_dev *dev)
{
   return dev->ops->perf_create(dev);
}

static inline int
pan_kmod_perf_enable(struct pan_kmod_perf_session *session,
                     const struct pan_kmod_perf_config *cfg)
{
   return session->dev->ops->perf_enable(session, cfg);
}

static inline int
pan_kmod_perf_disable(struct pan_kmod_perf_session *session)
{
   return session->dev->ops->perf_disable(session);
}

static inline void
pan_kmod_perf_dump(struct pan_kmod_perf_session *session,
                   struct mali_perf_dump_info *info)
{
   session->dev->ops->perf_dump(session, info);
}

static inline void
pan_kmod_perf_destroy(struct pan_kmod_perf_session *session)
{
   session->dev->ops->perf_destroy(session);
}

#if defined(__cplusplus)
} // extern "C"
#endif
