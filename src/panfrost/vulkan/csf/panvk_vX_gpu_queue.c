/*
 * Copyright © 2024 Collabora Ltd.
 * Copyright © 2026 NXP
 * SPDX-License-Identifier: MIT
 */

#include "drm-uapi/panthor_drm.h"

#include "c11/threads.h"

#include <errno.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "genxml/cs_builder.h"



#include "genxml/decode.h"

#include "lib/kmod/kbase_kmod.h"

#include "panvk_buffer.h"
#include "panvk_cmd_buffer.h"
#include "panvk_device_memory.h"
#include "panvk_macros.h"
#include "panvk_queue.h"
#include "panvk_utrace.h"

#include "pan_trace.h"

#include "util/bitscan.h"
#include "util/log.h"
#include "util/stack_array.h"

/* the two debug switches below are read ONCE per process and then cached.
 *
 * debug_get_bool_option() is not free on Android. os_get_option() finds nothing
 * in the environment (the process comes from the zygote), so Mesa falls back to
 * os_get_android_option() -> __system_property_get("debug.|vendor.|mesa.<name>"),
 * and for the app domain every one of those lookups is
 * (a) a full property-area walk in shared memory, and
 * (b) an "Access denied finding property" line on the logd socket through
 * async_safe_format_log()/async_safe_write_log().
 * PANVK_KBASE_WRAPPER_HEX used to be read once per subqueue per submission
 * (3x/frame under the w179 shading load) and PANVK_KBASE_DUMP_STREAMS once per
 * command buffer, i.e. they cost ~4 denied property reads plus 4 log writes per
 * frame. The profile has 29% of all samples inside debug_get_bool_option
 * with the whole chain os_get_option_internal <- SystemProperties::Get <- Find
 * underneath it, so both are cached here.
 *
 * PANVK_KBASE_OPTION_CENSUS=1 prints the (reads, calls) counter of every cached
 * option accessor at the moment it really reads the option, which is how the
 * "one property read per process" claim is proved on the device.
 */
static unsigned kbase_opt_reads;

static bool
kbase_debug_option(const char *name, int *cache, unsigned *calls, bool dfault)
{
   (*calls)++;
   if (*cache < 0) {
      *cache = debug_get_bool_option(name, dfault) ? 1 : 0;
      if (false) /* PANVK_KBASE_OPTION_CENSUS is deleted */
         fprintf(stderr, "M317 OPTIONCENSUS name=%s read=%u calls=%u value=%d\n",
                 name, ++kbase_opt_reads, *calls, *cache);
   }
   return *cache > 0;
}

static bool
panvk_kbase_wrapper_hex(void)
{
   /* PANVK_KBASE_WRAPPER_HEX is deleted; the wrapper-byte hex dump was a
    * W38 forensic arm. */
   return false;
}

/* W38 forensics (defined next to the completion path). */
static bool panvk_kbase_dump_streams(void);
static void panvk_kbase_dump_streams_now(struct panvk_gpu_queue *queue);
#include "vk_drm_syncobj.h"
#include "vk_log.h"

#define MIN_DESC_TRACEBUF_SIZE (128 * 1024)
#define DEFAULT_DESC_TRACEBUF_SIZE (2 * 1024 * 1024)
#define MIN_CS_TRACEBUF_SIZE (512 * 1024)
#define DEFAULT_CS_TRACEBUF_SIZE (2 * 1024 * 1024)

static void
finish_render_desc_ringbuf(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const bool tracing_enabled = PANVK_DEBUG(TRACE);
   struct panvk_desc_ringbuf *ringbuf = &queue->render_desc_ringbuf;
   const bool auto_va = dev->kmod.vm->flags & PAN_KMOD_VM_FLAG_AUTO_VA;

   panvk_pool_free_mem(&ringbuf->syncobj);

   if (dev->debug.decode_ctx && ringbuf->addr.dev) {
      pandecode_inject_free(dev->debug.decode_ctx, ringbuf->addr.dev,
                            ringbuf->size);
      if (!tracing_enabled && !auto_va)
         pandecode_inject_free(dev->debug.decode_ctx,
                               ringbuf->addr.dev + ringbuf->size,
                               ringbuf->size);
   }

   if (ringbuf->alias_nents) {
      /* W159: the alias region is the only mapping to tear down; the BO's own
       * mapping goes away with the BO. */
      panvk_address_binding_report(dev, NULL, ringbuf->addr.dev, ringbuf->size,
                                   VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
      pan_kmod_alias_destroy(dev->kmod.dev, ringbuf->addr.dev, ringbuf->size,
                             ringbuf->alias_nents);
      ringbuf->alias_nents = 0;
   } else if (ringbuf->addr.dev) {
      panvk_address_binding_report(dev, NULL, ringbuf->addr.dev, ringbuf->size,
                                   VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);

      struct pan_kmod_vm_op op = {
         .type = PAN_KMOD_VM_OP_TYPE_UNMAP,
         .va = {
            .start = ringbuf->addr.dev,
            .size = auto_va ? ringbuf->size
                            : ringbuf->size * (tracing_enabled ? 2 : 1),
         },
      };

      ASSERTED int ret =
         pan_kmod_vm_bind(dev->kmod.vm, PAN_KMOD_VM_OP_MODE_IMMEDIATE, &op, 1);
      assert(!ret);

      if (!auto_va)
         panvk_as_free(dev, dev->as.priv_heap, ringbuf->addr.dev,
                       ringbuf->size * 2);
   }

   if (ringbuf->addr.host) {
      ASSERTED int ret =
         os_munmap(ringbuf->addr.host, ringbuf->size);
      assert(!ret);
   }

   pan_kmod_bo_put(ringbuf->bo);
}

static VkResult
init_render_desc_ringbuf(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const bool tracing_enabled = PANVK_DEBUG(TRACE);
   uint32_t flags = panvk_device_adjust_bo_flags(dev, PAN_KMOD_BO_FLAG_NO_MMAP);
   struct panvk_desc_ringbuf *ringbuf = &queue->render_desc_ringbuf;
   uint64_t dev_addr = 0;
   int ret;

   if (tracing_enabled) {
      ringbuf->size = debug_get_num_option("PANVK_DESC_TRACEBUF_SIZE",
                                           DEFAULT_DESC_TRACEBUF_SIZE);
      flags |= PAN_KMOD_BO_FLAG_GPU_UNCACHED;
      assert(ringbuf->size > MIN_DESC_TRACEBUF_SIZE &&
             util_is_power_of_two_nonzero(ringbuf->size));
   } else {
      ringbuf->size = RENDER_DESC_RINGBUF_SIZE;
   }

   ringbuf->bo =
      pan_kmod_bo_alloc(dev->kmod.dev, dev->kmod.vm, ringbuf->size, flags);
   if (!ringbuf->bo)
      return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to create a descriptor ring buffer context");

   if (!(flags & PAN_KMOD_BO_FLAG_NO_MMAP)) {
      ringbuf->addr.host = pan_kmod_bo_mmap(ringbuf->bo, PROT_READ | PROT_WRITE,
                                            MAP_SHARED, NULL);
      if (ringbuf->addr.host == MAP_FAILED)
         return panvk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                             "Failed to CPU map ringbuf BO");
   }

   /* Caller-placed VAs are what makes the two mappings below adjacent, and the
    * adjacency is what lets the wraparound be encoded with 32-bit operations
    * without ever crossing a 4G boundary.  A backend that picks VAs itself
    * (kbase's SAME_VA: the VA is whatever mmap() returned) cannot offer that,
    * so it gets a single mapping and the alias simply does not exist there.
    * Same convention as panvk_priv_bo.c / panvk_device_memory.c.
    */
   const bool auto_va = dev->kmod.vm->flags & PAN_KMOD_VM_FLAG_AUTO_VA;

   dev_addr = PAN_KMOD_VM_MAP_AUTO_VA;

   if (!auto_va) {
      dev_addr = panvk_as_alloc(dev, dev->as.priv_heap, ringbuf->size * 2,
                                ringbuf->size * 2);

      if (!dev_addr)
         return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "Failed to allocate virtual address for ringbuf BO");
   }

   struct pan_kmod_vm_op vm_ops[] = {
      {
         .type = PAN_KMOD_VM_OP_TYPE_MAP,
         .va = {
            .start = dev_addr,
            .size = ringbuf->size,
         },
         .map = {
            .bo = ringbuf->bo,
            .bo_offset = 0,
         },
      },
      {
         .type = PAN_KMOD_VM_OP_TYPE_MAP,
         .va = {
            .start = auto_va ? PAN_KMOD_VM_MAP_AUTO_VA
                             : dev_addr + ringbuf->size,
            .size = ringbuf->size,
         },
         .map = {
            .bo = ringbuf->bo,
            .bo_offset = 0,
         },
      },
   };

   /* If tracing is enabled, we keep the second part of the mapping unmapped
    * to serve as a guard region; with auto VA there is no second mapping. */
   ret = pan_kmod_vm_bind(dev->kmod.vm, PAN_KMOD_VM_OP_MODE_IMMEDIATE, vm_ops,
                          (tracing_enabled || auto_va) ? 1
                                                       : ARRAY_SIZE(vm_ops));
   if (ret) {
      if (!auto_va)
         panvk_as_free(dev, dev->as.priv_heap, dev_addr, ringbuf->size * 2);
      return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to GPU map ringbuf BO");
   }

   /* The backend fills the VA back in when it chose it. */
   ringbuf->addr.dev = vm_ops[0].va.start;

   /* W159: on a backend that picks the VA itself (kbase SAME_VA) the two
    * mappings above cannot be made adjacent, so the wraparound mirror is a
    * MEM_ALIAS region packing the BO twice; the firmware then reads past the
    * end of the ring into the same pages instead of off the end of the
    * mapping.  Adapted from funnymdzz (panvk_vX_gpu_queue.c:1106-1140). */
   if (auto_va && !tracing_enabled && pan_kmod_has_alias(dev->kmod.dev)) {
      const uint64_t bo_dev = ringbuf->addr.dev;
      uint64_t alias = pan_kmod_alias_create(dev->kmod.dev, bo_dev,
                                             ringbuf->size, 2);

      if (!alias)
         return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "Failed to GPU map ringbuf BO (alias)");
      ringbuf->alias_nents = 2;
      ringbuf->addr.dev = alias;
      mesa_logi("panvk: render desc ringbuf: BO @0x%" PRIx64 " mirrored by "
                "alias @0x%" PRIx64 " (%" PRIu64 " B x2)", bo_dev, alias,
                ringbuf->size);
   }

   panvk_address_binding_report(dev, NULL, ringbuf->addr.dev, ringbuf->size,
                                VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);

   if (dev->debug.decode_ctx) {
      pandecode_inject_mmap(dev->debug.decode_ctx, ringbuf->addr.dev,
                            ringbuf->addr.host, ringbuf->size, NULL);
      if (ringbuf->alias_nents)
         pandecode_inject_mmap(dev->debug.decode_ctx,
                               ringbuf->addr.dev + ringbuf->size,
                               ringbuf->addr.host, ringbuf->size, NULL);
      if (!tracing_enabled && !auto_va)
         pandecode_inject_mmap(dev->debug.decode_ctx,
                               ringbuf->addr.dev + ringbuf->size,
                               ringbuf->addr.host, ringbuf->size, NULL);
   }

   struct panvk_pool_alloc_info alloc_info = {
      .size = sizeof(struct panvk_cs_sync32),
      .alignment = 64,
   };

   ringbuf->syncobj = panvk_pool_alloc_mem(&dev->mempools.rw, alloc_info);
   if (!panvk_priv_mem_check_alloc(ringbuf->syncobj))
      return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to create the render desc ringbuf context");

   panvk_priv_mem_write(ringbuf->syncobj, 0, struct panvk_cs_sync32, syncobj) {
      *syncobj = (struct panvk_cs_sync32){
         .seqno = RENDER_DESC_RINGBUF_SIZE,
      };
   }

   return VK_SUCCESS;
}

static void
finish_subqueue_tracing(struct panvk_gpu_queue *queue,
                        enum panvk_subqueue_id subqueue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_subqueue *subq = &queue->subqueues[subqueue];

   if (subq->tracebuf.addr.dev) {
      uint64_t pgsize = panvk_get_gpu_page_size(dev);

      panvk_address_binding_report(dev, NULL, subq->tracebuf.addr.dev,
                                   subq->tracebuf.size,
                                   VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);

      pandecode_inject_free(dev->debug.decode_ctx, subq->tracebuf.addr.dev,
                            subq->tracebuf.size);

      struct pan_kmod_vm_op op = {
         .type = PAN_KMOD_VM_OP_TYPE_UNMAP,
         .va = {
            .start = subq->tracebuf.addr.dev,
            .size = subq->tracebuf.size,
         },
      };

      ASSERTED int ret =
         pan_kmod_vm_bind(dev->kmod.vm, PAN_KMOD_VM_OP_MODE_IMMEDIATE, &op, 1);
      assert(!ret);

      if (!(dev->kmod.vm->flags & PAN_KMOD_VM_FLAG_AUTO_VA)) {
         panvk_as_free(dev, dev->as.priv_heap, subq->tracebuf.addr.dev,
                       subq->tracebuf.size + pgsize);
      }
   }

   if (subq->tracebuf.addr.host) {
      ASSERTED int ret =
         os_munmap(subq->tracebuf.addr.host, subq->tracebuf.size);
      assert(!ret);
   }

   pan_kmod_bo_put(subq->tracebuf.bo);

   vk_free(&dev->vk.alloc, subq->reg_file);
}

static VkResult
init_subqueue_tracing(struct panvk_gpu_queue *queue,
                      enum panvk_subqueue_id subqueue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_subqueue *subq = &queue->subqueues[subqueue];
   uint64_t dev_addr;

   if (!PANVK_DEBUG(TRACE))
      return VK_SUCCESS;

   subq->reg_file =
      vk_zalloc(&dev->vk.alloc, sizeof(uint32_t) * 256, sizeof(uint64_t),
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!subq->reg_file)
      return panvk_errorf(dev->vk.physical, VK_ERROR_OUT_OF_HOST_MEMORY,
                          "Failed to allocate reg file cache");

   subq->tracebuf.size = debug_get_num_option("PANVK_CS_TRACEBUF_SIZE",
                                              DEFAULT_CS_TRACEBUF_SIZE);
   assert(subq->tracebuf.size > MIN_CS_TRACEBUF_SIZE &&
          util_is_power_of_two_nonzero(subq->tracebuf.size));

   subq->tracebuf.bo =
      pan_kmod_bo_alloc(dev->kmod.dev, dev->kmod.vm, subq->tracebuf.size,
                        PAN_KMOD_BO_FLAG_GPU_UNCACHED);
   if (!subq->tracebuf.bo)
      return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to create a CS tracebuf");

   subq->tracebuf.addr.host = pan_kmod_bo_mmap(
      subq->tracebuf.bo, PROT_READ | PROT_WRITE, MAP_SHARED, NULL);
   if (subq->tracebuf.addr.host == MAP_FAILED) {
      subq->tracebuf.addr.host = NULL;
      return panvk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                          "Failed to CPU map tracebuf");
   }

   /* Add a guard page.  A backend that picks the VA itself (kbase's SAME_VA)
    * cannot reserve the page *after* the mapping, so the guard only exists
    * where the caller places the mapping.  Same convention as
    * panvk_priv_bo.c / panvk_device_memory.c.
    */
   const bool auto_va = dev->kmod.vm->flags & PAN_KMOD_VM_FLAG_AUTO_VA;
   uint64_t pgsize = panvk_get_gpu_page_size(dev);

   dev_addr = PAN_KMOD_VM_MAP_AUTO_VA;

   if (!auto_va) {
      dev_addr = panvk_as_alloc(dev, dev->as.priv_heap,
                                subq->tracebuf.size + pgsize, pgsize);

      if (!dev_addr)
         return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "Failed to allocate virtual address for tracebuf");
   }

   struct pan_kmod_vm_op vm_op = {
      .type = PAN_KMOD_VM_OP_TYPE_MAP,
      .va = {
         .start = dev_addr,
         .size = subq->tracebuf.size,
      },
      .map = {
         .bo = subq->tracebuf.bo,
         .bo_offset = 0,
      },
   };

   /* If tracing is enabled, we keep the second part of the mapping unmapped
    * to serve as a guard region. */
   int ret =
      pan_kmod_vm_bind(dev->kmod.vm, PAN_KMOD_VM_OP_MODE_IMMEDIATE, &vm_op, 1);
   if (ret) {
      if (!auto_va)
         panvk_as_free(dev, dev->as.priv_heap, dev_addr,
                       subq->tracebuf.size + pgsize);
      return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to GPU map tracebuf BO");
   }

   /* The backend fills the VA back in when it chose it. */
   subq->tracebuf.addr.dev = vm_op.va.start;

   panvk_address_binding_report(dev, NULL, subq->tracebuf.addr.dev,
                                subq->tracebuf.size,
                                VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);

   if (dev->debug.decode_ctx) {
      pandecode_inject_mmap(dev->debug.decode_ctx, subq->tracebuf.addr.dev,
                            subq->tracebuf.addr.host, subq->tracebuf.size,
                            NULL);
   }

   return VK_SUCCESS;
}

static void
finish_subqueue(struct panvk_gpu_queue *queue, enum panvk_subqueue_id subqueue)
{
   panvk_pool_free_mem(&queue->subqueues[subqueue].context);
   panvk_pool_free_mem(&queue->subqueues[subqueue].req_resource.buf);
   panvk_pool_free_mem(&queue->subqueues[subqueue].regs_save);
   finish_subqueue_tracing(queue, subqueue);
}

static VkResult
init_utrace(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);
   VkResult result;

   const struct vk_sync_type *sync_type = phys_dev->sync_types[0];

   if (!sync_type) {
      /* kbase: no DRM syncobj and no kbase vk_sync type yet, so there is
       * nothing to build a utrace timeline on.  utrace is a debugging extra;
       * the queue itself does not need it.  (a later step adds the vk_sync type;
       * this stays as the guard for backends without one.)
       */
      mesa_logi("panvk: no sync type on this KMD, skipping the utrace timeline");
      return VK_SUCCESS;
   }

   /* panthor's type is a DRM syncobj; kbase's is a CSF 64-bit object. All the
    * utrace timeline needs is timeline semantics.
    *
    * W154: with the decoupled submit the device's primary sync type is the
    * *binary* kbase_cpu_sync (the type applications see), which has no
    * TIMELINE. The runtime's emulated timeline type is registered alongside
    * it, so use that for this internal timeline instead of asserting.
    *
    * with PANVK_KBASE_NATIVE_TIMELINE=1 that second entry is the native
    * cell type instead of the emulated wrapper (which is then left zeroed), so
    * look for the TIMELINE feature rather than naming the wrapper.
    */
   if (!(sync_type->features & VK_SYNC_FEATURE_TIMELINE)) {
      sync_type = NULL;
      for (const struct vk_sync_type *const *t = phys_dev->sync_types; *t; t++) {
         if ((*t)->features & VK_SYNC_FEATURE_TIMELINE) {
            sync_type = *t;
            break;
         }
      }
   }
   if (!sync_type) {
      mesa_logi("panvk: no timeline sync type on this KMD, skipping the utrace timeline");
      return VK_SUCCESS;
   }
   assert(sync_type->features & VK_SYNC_FEATURE_TIMELINE);

   result = vk_sync_create(&dev->vk, sync_type, VK_SYNC_IS_TIMELINE, 0,
                           &queue->utrace.sync);
   if (result != VK_SUCCESS)
      return result;

   queue->utrace.next_value = 1;

   return VK_SUCCESS;
}

static uint32_t
get_resource_mask(enum panvk_subqueue_id subqueue)
{
   switch (subqueue) {
   case PANVK_SUBQUEUE_VERTEX_TILER:
      return CS_IDVS_RES | CS_TILER_RES;
   case PANVK_SUBQUEUE_FRAGMENT:
      return CS_FRAG_RES;
   case PANVK_SUBQUEUE_COMPUTE:
      return CS_COMPUTE_RES;
   default:
      UNREACHABLE("Unknown subqueue");
   }
}

static int
submit_group(struct panvk_device *dev, uint32_t group_handle,
             uint32_t qsubmit_count,
             const struct drm_panthor_queue_submit *qsubmits);

/* defined further down with the W98/W161 submit timing switch; the
 * sub-segment helper below needs it before its definition. */
static bool
panvk_kbase_submit_timing(void);


/* kbase: wrap a recorded command stream in the CALL that starts it.
 *
 * panthor hands the root chunk to the kernel and the kernel writes
 * MOVE64 r(a), <stream addr>; MOVE32 r(b), <stream size>; CALL r(a), r(b)
 * into the ring buffer.  kbase's backend only copies bytes into the ring, so
 * this produces exactly that chunk with the same cs_builder and the same
 * register window panvk reserves for kernel registers.
 *
 * Returns the address/size to hand to the KMD in *out_addr / *out_size.
 */
/* W67: one wrapper slot per (subqueue, cmdbuf-in-this-submit).  Until W67 there
 * was a single 256 B call_buf per subqueue and panvk_cs_builder_kbase_flush()
 * rebuilt it for every cmdbuf of a submit, so every qsubmits[] entry of that
 * subqueue carried the SAME address: the backend then copied the last cmdbuf's
 * wrapper once per entry -- the earlier cmdbufs' CALLs were never executed and
 * the completion values were wrong.  Slots are reused across submits, which is
 * safe because the backend copies each stream into the ring synchronously
 * during group_submit, before the next submit can rewrite the slot.
 */
#define PANVK_KBASE_WRAPPER_SLOT_SIZE 256

/* the five GPU timestamp stores add 10 instructions (5 x MOVE48 +
 * STORE_STATE, 8 B each) to the 11-instruction wrapper. Measured from the ring
 * snapshot: 21 instructions = 168 B, which fits HEAD's 256 B slot with room to
 * spare -- so the slot is NOT enlarged. Enlarging it moved the call_buf pool
 * allocations and changed addresses embedded in the recorded chunks, which broke
 * the "TIMING arm's chunks are byte-identical to HEAD" property.
 */
#ifndef PANVK_KBASE_WRAPPER_SLOTS
#define PANVK_KBASE_WRAPPER_SLOTS 16
#endif
/* W75: with the root chunk inlined the wrapper slot has to hold the chunk bytes
 * too.  Chunks recorded here are ~1 KiB; 16 KiB leaves room and keeps the pool
 * allocation bounded (16 slots per subqueue).  A chunk that does not fit falls
 * back to the CALL form (logged) instead of asserting.
 */
#define PANVK_KBASE_INLINE_SLOT_SIZE (16 * 1024)

static inline uint32_t
kbase_wrapper_slot_size(const struct panvk_device *dev)
{
   /* under PANVK_KBASE_NATIVE_TIMELINE the wrapper carries the timeline
    * instructions (a SYNC_WAIT64 per waiting timeline, one SYNC_WAIT64 per other
    * touched subqueue plus a SYNC_SET64 per signalled timeline, 32 B each) on
    * top of the timestamps, which does not fit the historical 256 B slot.
    * The switch is default-off, so the default build keeps exactly 256 B and the
    * call_buf pool layout -- and with it every recorded chunk -- is unchanged.
    *
    * the switch now lives in the physical device (read once per physical
    * device), so this asks the device's own answer instead of a process-wide
    * cached one.
    */
   if (panvk_kbase_native_timeline(to_panvk_physical_device(dev->vk.physical)))
      return 2 * PANVK_KBASE_WRAPPER_SLOT_SIZE;

   return PANVK_KBASE_WRAPPER_SLOT_SIZE;
}

/* PANVK_KBASE_NATIVE_TIMELINE now lives in the physical device (read once
 * per physical device so the runner can switch it between cells of one process),
 * so every submit-path question about it goes through the device. */
static inline bool
kbase_native_timeline(const struct panvk_device *dev)
{
   return panvk_kbase_native_timeline(to_panvk_physical_device(dev->vk.physical));
}

/* Defined with the other progress-cell accessors further down. */
static inline bool kbase_progress_armed(const struct panvk_gpu_queue *queue,
                                        unsigned i);

/* (p) step 2a: the arch-side half of the loss report (panvk_kbase_lost_log
 * is the generic half). Adds the per-subqueue completion cells against the
 * targets the driver last published, and the most recent group-state query the
 * backend made. Error paths only. */
static struct {
   bool valid;
   int ret;
   uint32_t state;
   uint32_t fault_type;
   uint32_t fault_queue;
   uint32_t fault_status;
   uint64_t fault_sideband;
   uint64_t when_ns;
} g_m403_group_state;

static uint64_t g_m403_csf_lost_logs;

/* (p2): the arch half's extra lines (CELL / GROUP) must reach the same
 * file channel as the generic half -- see panvk_physical_device.c. */
#define M403_CSF_LOGE(...)                                                     \
   do {                                                                       \
      mesa_loge(__VA_ARGS__);                                                 \
      panvk_m403_file_log(__VA_ARGS__);                                       \
   } while (0)

static void
panvk_csf_lost_log(struct panvk_gpu_queue *queue, const char *file, int line,
                   VkResult result, const char *fmt, ...)
{
   char msg[512];
   va_list ap;

   va_start(ap, fmt);
   vsnprintf(msg, sizeof(msg), fmt, ap);
   va_end(ap);

   panvk_kbase_lost_log(queue ? queue->vk.base.device : NULL, file, line,
                        result, "%s", msg);

   if (g_m403_csf_lost_logs++ >= 64)
      return;

   if (queue == NULL) {
      M403_CSF_LOGE("LOST CELL: no queue at this site");
      return;
   }

   for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      const uint64_t target = queue->progress[i].seqno;
      const uint64_t value =
         kbase_progress_armed(queue, i)
            ? *(const volatile uint64_t *)queue->progress[i].host
            : 0;

      M403_CSF_LOGE("LOST CELL: subqueue %u value=%" PRIu64 " target=%" PRIu64
                " %s", i, value, target, value >= target ? "reached" : "BEHIND");
   }

#ifdef PANVK_KBASE_DIAG
   /* did the in-stream tiler-OOM (incremental rendering) handler run?
    * Its first act is to bump tiler_oom_ctx.counter, and it then reads
    * ir_descs[]/layer_fbd_ptr out of this same context. A non-zero counter
    * together with a translation fault is what says "the fault is inside the
    * IR path, not in the regular render". */
   {
      struct panvk_subqueue *subq = &queue->subqueues[PANVK_SUBQUEUE_FRAGMENT];
      uint32_t toom = 0;
      uint64_t fbd = 0, ir_first = 0, ir_last = 0;

      panvk_priv_mem_readback(
         subq->context, TILER_OOM_CTX_FIELD_OFFSET(counter), uint32_t, c) {
         toom = c[0];
      }
      panvk_priv_mem_readback(
         subq->context, TILER_OOM_CTX_FIELD_OFFSET(layer_fbd_ptr), uint64_t, v) {
         fbd = v[0];
      }
      panvk_priv_mem_readback(
         subq->context, TILER_OOM_CTX_FIELD_OFFSET(ir_descs[0]), uint64_t, v) {
         ir_first = v[0];
      }
      panvk_priv_mem_readback(
         subq->context, TILER_OOM_CTX_FIELD_OFFSET(ir_descs[PANVK_IR_LAST_PASS]),
         uint64_t, v) {
         ir_last = v[0];
      }

      M403_CSF_LOGE("LOST IR: fragment tiler_oom_counter=%u layer_fbd_ptr=0x%"
                    PRIx64 " ir_descs[0]=0x%" PRIx64 " ir_descs[last]=0x%" PRIx64
                    " (%s)",
                    toom, fbd, ir_first, ir_last,
                    toom ? "the IR handler RAN" : "the IR handler did not run");
   }
#endif

   if (g_m403_group_state.valid) {
      M403_CSF_LOGE("LOST GROUP: ret=%d state=0x%x fault_type=%u fault_queue=%u "
                "status=0x%08x sideband=0x%016" PRIx64 " seen %" PRIu64 " us ago",
                g_m403_group_state.ret, g_m403_group_state.state,
                g_m403_group_state.fault_type, g_m403_group_state.fault_queue,
                g_m403_group_state.fault_status, g_m403_group_state.fault_sideband,
                (os_time_get_nano() - g_m403_group_state.when_ns) / 1000);
   } else {
      M403_CSF_LOGE("LOST GROUP: no group-state query recorded yet");
   }
}

/* step 1: submit-internal ("gen" window) sub-segment timers.
 *
 * The gen window is t_pre -> t_gen, i.e. the whole of
 * panvk_queue_submit_init_cmdbufs(). It is tiled as
 *
 * s1 every pan_kmod_dev_query_flush_id() call made by this submission:
 * each one is a full KBASE_IOCTL_READ_USER_PAGE ioctl plus a log line,
 * and panvk asks for it once per wrapper slot plus once per utrace
 * batch. Timed per call; s1_n is the call count, s1_max the worst one.
 * s2 wrapper-slot reuse guard wait -- already counted by the existing
 * queue->w161_slot_waits / w161_slot_wait_ns, not duplicated here.
 * s3 [wrapper entry -> group_queue_sync() succeeded], which contains
 * cs_builder_init() and the call-slot address setup.
 * s4 wrapper instruction emission, up to and including the two asserts.
 * s5 [cs_builder_fini() returned -> wrapper returned].
 *
 * cs_builder_fini() itself, the two *out_addr/*out_size stores and everything
 * else are resid = gen - (s1+s2+s3+s4+s5); the fini is additionally reported
 * as s_fini so a large resid can still be attributed without moving it out of
 * the task's definition of s5 ("after cs_builder_fini").
 *
 * Inert unless the merged PANVK_KBASE_TIMING switch is on: same gate as the
 * existing W161 marks, no new getenv. Only the 4 query_flush_id calls on the
 * submit path are routed through w161_query_flush_id(); the two on the queue
 * init/preload paths keep the plain call. Submission is assumed
 * single-threaded, exactly like the existing static w161_submit_n.
 */
struct w161_sub_timing {
   uint64_t s1_ns;
   uint64_t s1_max_ns;
   unsigned s1_n;
   uint64_t s3_ns;
   uint64_t s4_ns;
   uint64_t s5_ns;
   uint64_t fini_ns; /* diagnostic only: sits inside resid */
};

static struct w161_sub_timing w161_sub;

static inline uint32_t
w161_query_flush_id(struct pan_kmod_dev *dev)
{
   if (!panvk_kbase_submit_timing())
      return pan_kmod_dev_query_flush_id(dev);

   const uint64_t t0 = os_time_get_nano();
   const uint32_t id = pan_kmod_dev_query_flush_id(dev);
   const uint64_t dt = os_time_get_nano() - t0;

   w161_sub.s1_ns += dt;
   w161_sub.s1_n++;
   if (dt > w161_sub.s1_max_ns)
      w161_sub.s1_max_ns = dt;

   return id;
}

/* ---------------------------------------------------------------------------
 * the native timeline work of ONE submission (only ever non-empty under
 * PANVK_KBASE_NATIVE_TIMELINE=1).
 *
 * `waits`/`signals` are the timeline entries of vk_submit->waits[]/signals[]
 * that belong to the native cell type; `targets[]` are this submission's
 * per-subqueue completion markers (the same values panvk_queue_submit_process_signals()
 * arms the binary syncs with) and `touched` is the set of subqueues this
 * submission writes to.
 * ------------------------------------------------------------------------- */
struct panvk_native_tl {
   bool on;
   const struct vk_sync_wait *waits;
   unsigned wait_count;
   const struct vk_sync_signal *signals;
   unsigned signal_count;
   uint64_t targets[PANVK_SUBQUEUE_COUNT];
   unsigned touched;
   /* How many wrappers this submission generates per subqueue.  A submission's
    * first/last wrapper on a subqueue is NOT "command buffer 0 / the last
    * command buffer": a command buffer only contributes to the subqueues its
    * command stream is non-empty for, so both have to be counted per subqueue
    * (a symbol dropped in the wrong place silently loses a wait or a signal). */
   unsigned nwrap[PANVK_SUBQUEUE_COUNT];
   /* Wrappers generated so far per subqueue (only meaningful while
    * panvk_queue_submit_init_cmdbufs() runs). */
   unsigned nwrap_done[PANVK_SUBQUEUE_COUNT];
   /* this submission has timeline waits but no GPU work at all, so the
    * wait/signal pair is carried by a synthesized sync-only wrapper (no CALL)
    * instead of being answered from the CPU. */
   int sync_only_subqueue;
   /* false when the synthesized wrapper only has to publish the signal (the
    * submission's waits are already carried by the touched subqueues). */
   bool sync_only_waits;
   /* the ONE subqueue allowed to write the timeline cells, FIXED for the
    * whole queue. picked "the lowest touched subqueue of this
    * submission", which still regresses when neighbouring submissions touch
    * different sets: submit N (only subqueue 2) writes T=5, submit N+1 (only
    * subqueue 0) writes T=6 without waiting for subqueue 2, and a lagging
    * subqueue 2 then writes 5 over it -- the DXVK/Eden pattern of alternating
    * compute/transfer/graphics submissions sharing one timeline.
    *
    * A fixed writer makes every timeline write come from one subqueue's ring,
    * which is executed in order, so the values are monotone by construction.
    * When a submission does not touch that subqueue, the signal is carried by a
    * synthesized sync-only wrapper on it (which first waits for the other
    * touched subqueues' completion markers, so the signal still happens after
    * the whole submission).
    */
   int signal_subqueue;
};

/* the closed driver's end-of-submission flush (W18/W19 ring decodes; the
 * same shape arm F emitted): `FLUSH_CACHE2.clean_l2.clean_lsc.
 * invalidate_other` with flush id 0, signalling/being waited on through the
 * wrapper's own scoreboard slot. It is placed before the timeline SYNC_SET64 so
 * that the work's dirty lines are written back to memory *before* the semaphore
 * tells the CPU (or another queue) that the data is ready -- the SYNC_SET64's
 * SYSTEM scope orders the cell write, not the chunk's data.
 *
 * Only submissions that carry a timeline signal pay for it; the head flush stays
 * exactly as it is (a global tail flush is a performance question, not a
 * correctness one -- see the report).
 */
static void
panvk_emit_tail_flush(struct cs_builder *b, struct cs_index len,
                      unsigned flush_slot)
{
   cs_move32_to(b, len, 0);
   cs_flush_caches(b, MALI_CS_FLUSH_MODE_CLEAN, MALI_CS_FLUSH_MODE_CLEAN,
                   MALI_CS_OTHER_FLUSH_MODE_INVALIDATE, len,
                   cs_defer(0, flush_slot));
   cs_emit(b, WAIT, I) { I.wait_mask = 1u << flush_slot; }
}

/* Emit the GPU-side timeline instructions of one wrapper.
 *
 * `first` = first wrapper of this (submission, subqueue): the SYNC_WAIT64s go
 * there, because everything else on that subqueue is executed in ring order
 * behind it.  `last` = last wrapper: the SYNC_SET64s go there, after the tail
 * has written this subqueue's own completion marker.
 *
 * PITFALLS 33-35: error_propagate=1 on every SYNC_SET64, even 64-bit operand
 * registers (d124/d126, the submitter window the CALL also uses and reloads),
 * and the cells are 16 B aligned by construction (kmod pool).
 */
static void
panvk_emit_native_timeline(struct cs_builder *b,
                           const struct panvk_native_tl *tl,
                           const struct panvk_gpu_queue *queue,
                           enum panvk_subqueue_id subqueue,
                           struct cs_index addr, struct cs_index val64,
                           struct cs_index len, unsigned flush_slot,
                           bool first, bool last)
{
   if (!tl->on)
      return;

   if (first) {
      for (unsigned i = 0; i < tl->wait_count; i++) {
         const uint64_t va =
            panvk_kbase_timeline_cell_va(tl->waits[i].sync);

         panvk_kbase_timeline_note_op(va, true, tl->waits[i].wait_value);

         if (pan_kmod_trace())
            mesa_logi("TL GEN: subq=%u WAIT cell=0x%" PRIx64
                      " value=%" PRIu64, (unsigned)subqueue, va,
                      tl->waits[i].wait_value);

         cs_move64_to(b, addr, va);
         cs_move64_to(b, val64, tl->waits[i].wait_value);
         cs_emit(b, SYNC_WAIT64, I) {
            I.error_reject = false;
            I.condition = MALI_CS_CONDITION_GEQUAL;
            I.data = cs_src64(b, val64);
            I.address = cs_src64(b, addr);
         }
      }
   }

   if (!last || tl->signal_count == 0)
      return;

   /* exactly one subqueue publishes the timeline value (see the field
    * comment); the others only publish their own completion markers. */
   if ((int)subqueue != tl->signal_subqueue)
      return;

   /* Vulkan requires the signal to be observable only once the whole
    * submission is done.  Every touched subqueue writes its own completion
    * marker unconditionally (the tail above) and only then waits for the
    * others', so the barrier is symmetric and cannot deadlock; whichever
    * subqueue finishes last writes the timeline cells, and since every writer
    * stores the same value the SET64s are idempotent.
    */
   u_foreach_bit(j, tl->touched) {
      if ((unsigned)j == (unsigned)subqueue)
         continue;

      cs_move64_to(b, addr, queue->progress[j].gpu);
      cs_move64_to(b, val64, tl->targets[j]);
      cs_emit(b, SYNC_WAIT64, I) {
         I.error_reject = false;
         I.condition = MALI_CS_CONDITION_GEQUAL;
         I.data = cs_src64(b, val64);
         I.address = cs_src64(b, addr);
      }
   }

   /* (2c): write the work's data back before publishing the semaphore. */
   panvk_emit_tail_flush(b, len, flush_slot);

   for (unsigned i = 0; i < tl->signal_count; i++) {
      const uint64_t va =
         panvk_kbase_timeline_cell_va(tl->signals[i].sync);

      panvk_kbase_timeline_note_op(va, false, tl->signals[i].signal_value);

      if (pan_kmod_trace())
         mesa_logi("TL GEN: subq=%u SIGNAL cell=0x%" PRIx64
                   " value=%" PRIu64, (unsigned)subqueue, va,
                   tl->signals[i].signal_value);

      cs_move64_to(b, addr, va);
      cs_move64_to(b, val64, tl->signals[i].signal_value);
      cs_sync64_set(b, true, MALI_CS_SYNC_SCOPE_SYSTEM, val64, addr, cs_now());
   }
}

static void
panvk_cs_builder_kbase_flush(struct panvk_gpu_queue *queue,
                             enum panvk_subqueue_id subqueue, unsigned slot,
                             unsigned cmdbuf_index, unsigned cmdbuf_count,
                             uint32_t latest_flush,
                             uint64_t stream_addr, uint32_t stream_size,
                             const struct panvk_native_tl *tl,
                             bool tl_first, bool tl_last, bool sync_only,
                             uint64_t track_va,
                             uint64_t *out_addr, uint32_t *out_size)
{
   const bool w161t = panvk_kbase_submit_timing();
   const uint64_t t_w0 = w161t ? os_time_get_nano() : 0;
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const struct drm_panthor_csif_info *csif_info =
      pan_kmod_dev_query_csif_info(dev->kmod.dev);
   struct panvk_subqueue *subq = &queue->subqueues[subqueue];

   struct cs_builder_conf conf = {
      .nr_registers = csif_info->cs_reg_count,
      .nr_kernel_registers = MAX2(csif_info->unpreserved_cs_reg_count, 4),
      .ls_sb_slot = SB_ID(LS),
   };
   struct cs_buffer call_cs = {
      .cpu = (uint64_t *)((uint8_t *)panvk_priv_mem_host_addr(subq->call_buf) +
                          (uint64_t)slot * kbase_wrapper_slot_size(dev)),
      .gpu = panvk_priv_mem_dev_addr(subq->call_buf) +
             (uint64_t)slot * kbase_wrapper_slot_size(dev),
      .capacity = kbase_wrapper_slot_size(dev) / sizeof(uint64_t),
   };
   struct cs_builder b;

   cs_builder_init(&b, &conf, call_cs);

   /* The CALL's operands live in the *top* window that nr_kernel_registers
    * reserves for the submitter -- on v15 that is d124 (r124:r125) for the
    * 64-bit address and r126 for the 32-bit length, i.e. exactly the four
    * registers panvk assumes it may lose between two submissions.
    *
    * cs_reg_tuple() refuses to hand out that window (it asserts
    * reg + size <= nr_registers - nr_kernel_registers), because it is meant
    * for panvk's own builder.  We *are* the submitter here, so the indices are
    * built literally; cs_to_reg_tuple() on the use sites only checks type and
    * size, so the encoding is the normal one.
    */
   const unsigned base = conf.nr_registers - conf.nr_kernel_registers;
   uint64_t sync_va = 0;
   void *sync_host = NULL;

   assert((base % 2) == 0 && base + 2 < conf.nr_registers);

   if (pan_kmod_group_queue_sync(dev->kmod.dev, queue->group_handle, subqueue,
                                 &sync_va, &sync_host)) {
      mesa_loge("panvk: no backend sync object for group %u queue %d",
                queue->group_handle, (int)subqueue);
      *out_addr = stream_addr;
      *out_size = stream_size;
      return;
   }

   const uint64_t t_w1 = w161t ? os_time_get_nano() : 0; /* end of s3 */


   struct cs_index addr = {
      .type = CS_INDEX_REGISTER,
      .size = 2,
      .reg = base,
   };
   struct cs_index len = {
      .type = CS_INDEX_REGISTER,
      .size = 1,
      .reg = base + 2,
   };
   /* SYNC_ADD64's Data operand is 8 bytes wide, so it needs the register
    * *pair* starting at r126 (d126 = r126:r127) -- the same pair the kernel
    * points at with params->val_reg.
    */
   struct cs_index val64 = {
      .type = CS_INDEX_REGISTER,
      .size = 2,
      .reg = base + 2,
   };

   /* the flush id is read ONCE per submission in
    * panvk_queue_submit_init_cmdbufs() and passed in; this call site used to
    * make its own query_flush_id read (an ioctl) for every wrapper.
    */
   const uint64_t t_w1b = w161t ? os_time_get_nano() : 0; /* start of s4 */

   /* Same sequence panthor's kernel builds in queue_run_job() ->
    * prepare_job_instrs(): see probe/docs/kbase-submit-sync-design.md section 9
    * for the full table.  The prologue makes the command stream we just wrote
    * visible to the GPU (clean+invalidate, which is what a COHERENCY_NONE
    * device needs), and the tail is what tells the CPU the job is done.
    */
   /* Ring prologue fixed points.  Values 10/20/30 sit below the command
    * stream's 100 so one surviving slot reads monotonically.  They clobber
    * d124/d126, which is why the CALL operands are loaded after them; the WAIT
    * only waits on the flush's scoreboard slot, so moving it above the loads is
    * harmless.
    */
   /* W71: which scoreboard slot the wrapper's flush signals / the wait watches.
    */
   const unsigned w71_flush_slot = dev->csf.sb.wrapper_sb_slot;
   const unsigned w71_flush_wait = 1u << w71_flush_slot;

   /* GPU-side timestamps of the wrapper itself (PANVK_KBASE_TIMING only).
    *
    * The measurement this round needs is where the ~0.5 ms between "the frame
    * chunk finished" (T3) and "the completion cell reached its target" (T3c)
    * goes. Wall-clock CPU probes cannot separate "the GPU was still working"
    * from "the signal did not propagate", so the wrapper writes its own
    * SYSTEM_TIMESTAMP at five points of its own execution:
    *
    * tw0 wrapper entry (the ring entry starts executing)
    * tw1 the prologue FLUSH_CACHE2 has signalled (before the CALL)
    * ta the CALL returned (the frame chunk is done)
    * tb the tail WAIT(0xffff) was satisfied (async work drained)
    * tc SYNC_SET64 landed (the completion cell is written)
    *
    * so ta-tw1 is the chunk's own GPU time, tb-ta is the drain the tail waits
    * for, and tc-tb is the completion write itself. They are written into the
    * free 4 KiB block of the group sync object the completion cell lives in
    * ([0,48) are the three cells, [2048,2096) the crumb slots; the object is
    * 2 * ALIGN_POT(3*16, 4096) = 8192 B). The CPU reads them back in the wait
    * path (panvk_physical_device.c) and the result goes into the timeline dump.
    *
    * STORE_STATE's address operand is one of the two submitter registers the
    * CALL's operands also use (d124 = r124:r125). That is deliberate: every
    * other register belongs to either the chunk (scratch r66..r115, the driver
    * context r116..r123) or panvk's own builder, and each store reloads d124
    * immediately before use, so nothing else is disturbed. With TIMING off
    * this whole block compiles to nothing and the wrapper is byte-identical to
    * HEAD -- the census self-proof depends on that.
    */
#ifdef PANVK_KBASE_DIAG
   /* step 3: in the diagnostic build the wrapper timestamps are always
    * emitted, because the busy-ratio line needs them and the device run cannot
    * set PANVK_KBASE_TIMING. */
   const bool m411_ts = panvk_kbase_diag_busy_on();
#else
   const bool m411_ts = false;
#endif
#ifdef PANVK_KBASE_DIAG
   /* the five timestamps go to THIS wrapper's own tracker entry, never
    * to the shared per-subqueue block -- that block was overwritten by the next
    * wrapper before the CPU could read it, and the reader then labelled a later
    * wrapper's values with an earlier wrapper's target (PITFALLS 155).
    * `track_va` is 0 when the tracker has no entry for this wrapper. */
   const bool m309_ts = track_va != 0;
   const uint64_t m309_ts_va = track_va;
#else
   /* The non-DIAG build keeps the emitter exactly as it was: the tracker does
    * not exist there, and its command flow must not move (census 18/18). */
   const bool m309_ts = w161t || m411_ts;
   const uint64_t m309_ts_va = sync_va + panvk_kbase_m309_ts_off(subqueue);
#endif
   struct cs_index m309_addr = addr; /* d124; see the note above */

#define M309_STORE_TS(slot)                                                    \
   do {                                                                        \
      if (m309_ts) {                                                           \
         cs_move64_to(&b, m309_addr, m309_ts_va + (uint64_t)(slot) * 8ull);     \
         cs_store_state(&b, m309_addr, 0, MALI_CS_STATE_TIMESTAMP, cs_now());  \
      }                                                                        \
   } while (0)

   M309_STORE_TS(0); /* tw0: wrapper entry */

   cs_move32_to(&b, len, latest_flush);
   /* FLUSH_CACHE2 is a pure async instruction, so it cannot use cs_now();
    * the kernel signals scoreboard slot 0 and the WAIT below waits on it.
    */
   cs_flush_caches(&b, MALI_CS_FLUSH_MODE_CLEAN_AND_INVALIDATE,
                   MALI_CS_FLUSH_MODE_CLEAN_AND_INVALIDATE,
                   MALI_CS_OTHER_FLUSH_MODE_INVALIDATE, len,
                   cs_defer(0, w71_flush_slot));
#ifdef PANVK_KBASE_DIAG
   /* step 3: one wrapper emitted, and this is its (single) FLUSH_CACHE2. */
   panvk_kbase_diag_wrapper_add();
   panvk_kbase_diag_flush2_add();
#endif

   /* W71: wait for the wrapper's FLUSH_CACHE2 on its slot. */
   cs_emit(&b, WAIT, I) { I.wait_mask = w71_flush_wait; }

   M309_STORE_TS(1); /* tw1: the prologue flush has signalled */

   /* the submission's timeline waits, in the first wrapper of this
    * subqueue only. They gate the CALL right below, and every later ring entry
    * of this subqueue is behind this one. */
   panvk_emit_native_timeline(&b, tl, queue, subqueue, addr, val64, len,
                              w71_flush_slot, tl_first, false);

   bool root_inlined = false;

   /* (2b): a synthesized sync-only wrapper has nothing to CALL. */
   if (!root_inlined && !sync_only) {
      cs_move64_to(&b, addr, stream_addr);
      cs_move32_to(&b, len, stream_size);
      cs_call(&b, addr, len);
   }

   M309_STORE_TS(2); /* ta: the CALL returned (frame chunk done) */
   /* Breadcrumb self-check aid: with breadcrumbs on, list the called chunk's
    * instructions with their opcodes so the crumb numbers can be mapped back to
    * instructions without a pandecode dump.
    */

   /* Ring-side fixed point: 250 means "the CALL returned".  Written to the same
    * slot, so the surviving value says how far the stream got: anything below
    * 250 is a crumb inside the chunk, 250 means the chunk finished.  The ring is
    * built at submit time, so here the address really is known.
    */
   /* --- tail: same as the kernel's post-CALL instructions --- */
   /* WAIT(all) before the completion write, as panthor's queue_run_job() tail
    * does: the called chunk may have started asynchronous work (compute, tiler,
    * fragment) and signalling the fence before that drains would be a false
    * fence.
    *
    * CORRECTION: the tail below really does emit
    * `cs_wait_slots(&b, 0xffff)` -- a WAIT on scoreboard slots 0..15 -- before
    * the SYNC_SET64. An earlier version of this comment claimed the WAIT had
    * been removed for level 1 "because panvk's chunk leaves slots in 0xfff8
    * pending"; that text was stale and contradicted the code (the report
    * repeated it, which is also corrected). What actually found is in
    * 00-report.md: the completion cell is written while the transfer job that
    * reads the render target can still see it unrendered, so this WAIT's
    * coverage -- not its presence -- is the open question.
    */
   /* Rewrite every in-chunk breadcrumb to use an immediate slot address.
    *
    * Method note (cost us many rounds): a breadcrumb whose own address has to be
    * loaded from the subqueue context is not an independent observation point --
    * it goes silent exactly when the context or its offset is wrong, and then
    * "the last crumb we can see" gets misread as "where the CS stopped".  The
    * ring's crumbs always used immediates and always worked; here the slot
    * address is known at submit time too, so every in-chunk crumb is rewritten
    * from `LOAD_MULTIPLE d124 <- [ctx + off]` into `MOVE48 d124, <slot>`.  The
    * following two instructions (MOVE48 d126, n and the SYNC_SET64) are already
    * the right shape.
    */

   /* A sync-only wrapper has no CALLed chunk, so nothing sets the scoreboard
    * slots this WAIT(all) waits for -- emitting it would park the CSI forever.
    * The cell waits/signals below are unconditional. */
#if PAN_ARCH >= 11
   /* R-a: the tail waits for every job slot, never for the shared-scoreboard
    * semaphores (a pending count is not a reason to park the CSI). */
   if (!sync_only)
      cs_wait_slots(&b, 0xffff & ~PANVK_SHARED_SB_MASK);
#else
   if (!sync_only)
      cs_wait_slots(&b, 0xffff);
#endif

   M309_STORE_TS(3); /* tb: the tail's WAIT(all) was satisfied */

   cs_move64_to(&b, addr, sync_va);
   /* A fresh value per submission: the completion object must be able to say
    * *which* submission finished, not merely that one did (see the seqno field
    * in panvk_queue.h).
    */
   cs_move64_to(&b, val64, ++queue->progress[subqueue].seqno);
   /* The kernel has another WAIT(all) here; panvk's chunk ends with its own
    * scoreboard bookkeeping, so the WAIT above (cs_wait_slots, mask 0xffff) is
    * the one this driver relies on.  SYNC_SET64 publishes the completion value;
    * note it is a SET, not the kernel's SYNC_ADD64, so the value is the
    * absolute per-subqueue seqno.
    */
   cs_sync64_set(&b, true, MALI_CS_SYNC_SCOPE_SYSTEM, val64, addr, cs_now());

   M309_STORE_TS(4); /* tc: the completion cell has been written */

   /* the submission's timeline signals, in the last wrapper of this
    * subqueue only, and only after this subqueue's completion marker is visible
    * (the SYNC_SET64 above) and the other touched subqueues' markers have been
    * reached (the helper emits those waits first). */
   panvk_emit_native_timeline(&b, tl, queue, subqueue, addr, val64, len,
                              w71_flush_slot, false, tl_last);

   cs_error_barrier(&b);
   cs_end(&b);

   assert(cs_is_valid(&b));
   assert(cs_root_chunk_size(&b) <= call_cs.capacity * sizeof(uint64_t));

   *out_addr = cs_root_chunk_gpu_addr(&b);
   *out_size = cs_root_chunk_size(&b);

   const uint64_t t_w2 = w161t ? os_time_get_nano() : 0; /* end of s4 */
   cs_builder_fini(&b);
   const uint64_t t_w3 = w161t ? os_time_get_nano() : 0; /* start of s5 */
   const uint64_t w161_s1_at_t3 = w161_sub.s1_ns;

   panvk_priv_mem_flush(subq->call_buf,
                        (uint64_t)slot * kbase_wrapper_slot_size(dev),
                        kbase_wrapper_slot_size(dev));

   /* Decode what we are about to hand to the KMD, before it depends on a
    * successful submission.  This is the evidence the submit path needs for the CALL's
    * target address and length.
    */
   /* (1c): one per subqueue per submission -> PANVK_KBASE_TRACE. */
   if (pan_kmod_trace()) {
      mesa_logi("panvk: subqueue %d: CALL target 0x%" PRIx64 " (%u B), tail "
                "SYNC_ADD64.system -> backend sync object 0x%" PRIx64,
                (int)subqueue, stream_addr, stream_size, sync_va);
   }

   /* W67 wrapper cross-check, generated side. The backend logs the same fields
    * after copying the wrapper into the ring ("kbase: W66 copy"); a generation
    * bug and a copy/overwrite bug then look different. Decoding continues past
    * the CALL so the tail's SYNC_SET64 data register gives the completion value.
    * Host-side only: no instruction is added.
    *
    * the decoding loop below exists only to feed the "W67 wrapper
    * generated" log line, and it reads the call stream back byte by byte from a
    * *write-combining* CPU mapping. With tracing off it was pure cost:
    * measured it at 16.7% of the s3 self time, more than the entire
    * remaining CPU gap to the closed driver. Gate it (and not the
    * PANVK_KBASE_WRAPPER_HEX dump, which has its own switch) on the same cached
    * switch as the line it serves.
    */
   if (pan_kmod_trace()) {
      const uint8_t *bytes = (const uint8_t *)call_cs.cpu;
      uint64_t regs[128] = { 0 };
      unsigned dec_flush_seen = 0, dec_flush_slot = 0xff,
               dec_wait0_mask = 0;
      uint64_t dec_target = 0, dec_completion = 0, dec_sync = 0;
      uint32_t dec_len = 0;
      bool dec_call = false;

      for (uint32_t off = 0; off + 8 <= *out_size; off += 8) {
         uint64_t word;
         unsigned op;

         memcpy(&word, bytes + off, sizeof(word));
         op = (unsigned)((word >> 56) & 0xff);

         if (op == 1)
            regs[(word >> 48) & 0xff] = word & 0xffffffffffffull;
         else if (op == 2) {
            regs[(word >> 48) & 0xff] = word & 0xffffffffu;
         }
         else if (op == 32) {
            dec_call = true;
            dec_target = regs[(word >> 40) & 0xff];
            dec_len = (uint32_t)regs[(word >> 32) & 0xff];
         } else if (op == 51 || op == 52) {
            dec_completion = regs[(word >> 32) & 0xff];
            dec_sync = regs[(word >> 40) & 0xff];
         } else if (op == 36) {
            /* FLUSH_CACHE2: the first one in the wrapper is the prologue flush. */
            if (!dec_flush_seen)
               dec_flush_slot = (unsigned)((word >> 48) & 0xf);
            dec_flush_seen++;
         } else if (op == 3 && !dec_wait0_mask) {
            dec_wait0_mask = (uint32_t)((word >> 16) & 0xffff);
         }
      }

      if (panvk_kbase_wrapper_hex()) {
         /* W75: the inline-root mode puts the whole chunk in this buffer, so the
          * dump has to cover the enlarged slot (16 KiB) instead of the old 256 B.
          */
         static char hex[2 * PANVK_KBASE_INLINE_SLOT_SIZE + 1];
         unsigned n = *out_size < sizeof(hex) / 2 ? *out_size : sizeof(hex) / 2;

         for (unsigned i = 0; i < n; i++)
            snprintf(hex + 2 * i, 3, "%02x", bytes[i]);
         hex[2 * n] = '\0';
         mesa_logi("panvk: W71 wrapper hex subq=%d len=%u words=%u %s",
                   (int)subqueue, *out_size, n / 8, hex);
      }

      mesa_logi("panvk: W67 wrapper generated subq=%d slot=%u submit_id=%u "
                   "cmdbuf_index=%u count=%u gpu_va=0x%" PRIx64 " cpu=%p len=%u "
                   "call_target=0x%" PRIx64 " call_len=%u completion_value=%" PRIu64
                   " sync_addr=0x%" PRIx64
                   " latest_flush=0x%08x latest_flush_now=0x%08x"
                   " dec_flush_n=%u dec_flush_slot=%u dec_wait0_mask=0x%x"
                   " decoded[call=0x%" PRIx64 " len=%u completion=%" PRIu64
                   " sync=0x%" PRIx64 " call_seen=%s]",
                   (int)subqueue, slot, subq->wrapper_seq, cmdbuf_index,
                   cmdbuf_count, *out_addr, call_cs.cpu, *out_size, stream_addr,
                   stream_size, queue->progress[subqueue].seqno, sync_va,
                   latest_flush,
                   latest_flush, dec_flush_seen,
                   dec_flush_slot, dec_wait0_mask,
                   dec_target, dec_len, dec_completion, dec_sync,
                   dec_call ? "yes" : "no");
   }

   if (PANVK_DEBUG(TRACE) && dev->debug.decode_ctx) {
      pandecode_user_msg(dev->debug.decode_ctx,
                         "kbase CALL for subqueue %d (target 0x%" PRIx64
                         ", %u bytes at 0x%" PRIx64 ")\n",
                         (int)subqueue, stream_addr, stream_size, *out_addr);
      pandecode_cs_binary(dev->debug.decode_ctx, *out_addr, *out_size,
                          to_panvk_physical_device(dev->vk.physical)
                             ->kmod.dev->props.gpu_id);
   }

   /* accumulate this wrapper call into the submission's sub-segments.
    * s1 is global to the submission, so take the flush-id ioctl of the W67 log
    * line above back out of s5 instead of counting it twice.
    */
   if (w161t) {
      const uint64_t t_w4 = os_time_get_nano();

      w161_sub.s3_ns += t_w1 - t_w0;
      w161_sub.s4_ns += t_w2 - t_w1b;
      w161_sub.fini_ns += t_w3 - t_w2;
      w161_sub.s5_ns += (t_w4 - t_w3) - (w161_sub.s1_ns - w161_s1_at_t3);
   }
}

static VkResult
init_subqueue(struct panvk_gpu_queue *queue, enum panvk_subqueue_id subqueue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_subqueue *subq = &queue->subqueues[subqueue];
   const struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(queue->vk.base.device->physical);

   VkResult result = init_subqueue_tracing(queue, subqueue);
   if (result != VK_SUCCESS)
      return result;

   struct panvk_pool_alloc_info alloc_info;

   if (dev->dump_region_size[subqueue]) {
      alloc_info.size = dev->dump_region_size[subqueue];
      alloc_info.alignment = sizeof(uint32_t);
      subq->regs_save = panvk_pool_alloc_mem(&dev->mempools.rw, alloc_info);
      if (!panvk_priv_mem_check_alloc(subq->regs_save)) {
         return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "Failed to allocate register save area");
      }
   }

   /* When tracing is enabled, we want to use a non-cached pool, so can get
    * up-to-date context even if the CS crashed in the middle. */
   struct panvk_pool *mempool =
      PANVK_DEBUG(TRACE) ? &dev->mempools.rw_nc : &dev->mempools.rw;

   alloc_info.size = sizeof(uint64_t);
   alloc_info.alignment = 64;
   subq->req_resource.buf = panvk_pool_alloc_mem(mempool, alloc_info);
   if (!panvk_priv_mem_check_alloc(subq->req_resource.buf))
      return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to create a req_resource buffer");

   if (!dev->kmod.dev->props.kmd_owns_queue_ringbuf) {
      /* Room for the whole ring sequence: MOVE32/FLUSH_CACHE2/MOVE48/MOVE32/
       * WAIT/CALL/MOVE48/MOVE32/WAIT/SYNC_ADD64/ERROR_BARRIER.
       */
      alloc_info.size = PANVK_KBASE_WRAPPER_SLOTS *
                       kbase_wrapper_slot_size(dev);
      alloc_info.alignment = 8;
      subq->call_buf = panvk_pool_alloc_mem(mempool, alloc_info);
      if (!panvk_priv_mem_check_alloc(subq->call_buf))
         return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "Failed to create a CS call buffer");
      subq->call_buf_slots = PANVK_KBASE_WRAPPER_SLOTS;
   }

   struct cs_builder b;
   const struct drm_panthor_csif_info *csif_info =
      pan_kmod_dev_query_csif_info(dev->kmod.dev);

   struct cs_buffer root_cs = {
      .cpu = panvk_priv_mem_host_addr(subq->req_resource.buf),
      .gpu = panvk_priv_mem_dev_addr(subq->req_resource.buf),
      .capacity = 1,
   };
   struct cs_builder_conf conf = {
      .nr_registers = csif_info->cs_reg_count,
      .nr_kernel_registers = MAX2(csif_info->unpreserved_cs_reg_count, 4),
      .ls_sb_slot = SB_ID(LS),
   };

   cs_builder_init(&b, &conf, root_cs);
   cs_req_res(&b, get_resource_mask(subqueue));
   cs_end(&b);
   assert(cs_is_valid(&b));
   subq->req_resource.cs_buffer_size = cs_root_chunk_size(&b);
   subq->req_resource.cs_buffer_addr = cs_root_chunk_gpu_addr(&b);
   cs_builder_fini(&b);
   panvk_priv_mem_flush(subq->req_resource.buf, 0,
                        subq->req_resource.cs_buffer_size);

   alloc_info.size = sizeof(struct panvk_cs_subqueue_context);
   alloc_info.alignment = 64;

   subq->context = panvk_pool_alloc_mem(mempool, alloc_info);
   if (!panvk_priv_mem_check_alloc(subq->context))
      return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to create a queue context");

   /* sync_va lives in an inner scope above, so ask the backend again: the slot
    * is 2048 bytes into the same BO the sync VA belongs to.
    */
   panvk_priv_mem_write(subq->context, 0, struct panvk_cs_subqueue_context,
                        cs_ctx) {
      *cs_ctx = (struct panvk_cs_subqueue_context){
         .syncobjs = panvk_priv_mem_dev_addr(queue->syncobjs),
         .debug.tracebuf.cs = subq->tracebuf.addr.dev,
#if PAN_ARCH == 10
         /* On the VT/COMPUTE queue, the first iter_sb will skipped since
          * cs_next_iter_sb() is called before the first use, but that's okay,
          * because the next slot will be equally free, and the skipped one will
          * be re-used at some point.
          * On the fragment queue, we increment the iterator when the
          * FINISH_FRAGMENT job is issued, which is why we need this value
          * to point to a valid+free scoreboard from the start.
          */
         .iter_sb = SB_ITER(0),
#else
         /* The mask of the first job's scoreboard entry; replaced by
          * cs_iter_sb_update_end() at every job launch. */
         .job_sb_mask = SB_WAIT_ITER(0),
#endif
         .reg_dump_addr = panvk_priv_mem_dev_addr(subq->regs_save),
      };

      if (subqueue != PANVK_SUBQUEUE_COMPUTE) {
         cs_ctx->render.tiler_heap =
            panvk_priv_mem_dev_addr(queue->tiler_heap.desc);
         /* Our geometry buffer comes 4k after the tiler heap, and we encode the
          * size in the lower 12 bits so the address can be copied directly
          * to the tiler descriptors. */
         cs_ctx->render.geom_buf =
            (cs_ctx->render.tiler_heap + 4096) | ((64 * 1024) >> 12);

         /* Initialize the ringbuf */
         cs_ctx->render.desc_ringbuf = (struct panvk_cs_desc_ringbuf){
            .syncobj =
               panvk_priv_mem_dev_addr(queue->render_desc_ringbuf.syncobj),
            .ptr = queue->render_desc_ringbuf.addr.dev,
            .pos = 0,
         };
      }

      if (subqueue == PANVK_SUBQUEUE_FRAGMENT) {
         /* The tiler OOM exception handler is registered to the fragment
          * queue, so the scratch FBD buffer is only needed there. We leave
          * it to NULL on other queues to make sure any attempt to access it
          * results in a NULL deref that can be caught.
          */
         cs_ctx->tiler_oom_ctx.ir_scratch_fbd_ptr =
            panvk_priv_mem_dev_addr(queue->tiler_heap.oom_fbd);
      }
   }

   /* We use the geometry buffer for our temporary CS buffer. */
   root_cs = (struct cs_buffer){
      .cpu = panvk_priv_mem_host_addr(queue->tiler_heap.desc) + 4096,
      .gpu = panvk_priv_mem_dev_addr(queue->tiler_heap.desc) + 4096,
      .capacity = 64 * 1024 / sizeof(uint64_t),
   };
   conf = (struct cs_builder_conf){
      .nr_registers = csif_info->cs_reg_count,
      .nr_kernel_registers = MAX2(csif_info->unpreserved_cs_reg_count, 4),
      .ls_sb_slot = SB_ID(LS),
   };

   assert(panvk_priv_mem_dev_addr(queue->tiler_heap.desc) != 0);

   cs_builder_init(&b, &conf, root_cs);
   /* Pass the context. */
   cs_move64_to(&b, cs_subqueue_ctx_reg(&b),
                panvk_priv_mem_dev_addr(subq->context));

   /* Intialize scoreboard slots used for asynchronous operations. */
#if PAN_ARCH >= 11
   cs_set_state_imm32(&b, MALI_CS_SET_STATE_TYPE_SB_SEL_ENDPOINT, SB_ITER(0));
   cs_set_state_imm32(&b, MALI_CS_SET_STATE_TYPE_SB_MASK_WAIT, SB_WAIT_ITER(0));
   cs_set_state_imm32(&b, MALI_CS_SET_STATE_TYPE_SB_SEL_OTHER, SB_ID(LS));
   cs_set_state_imm32(&b, MALI_CS_SET_STATE_TYPE_SB_SEL_DEFERRED,
                      SB_ID(DEFERRED_SYNC));
   cs_set_state_imm32(&b, MALI_CS_SET_STATE_TYPE_SB_MASK_STREAM,
                      dev->csf.sb.all_iters_mask & ~SB_WAIT_ITER(0));
#else
   cs_set_scoreboard_entry(&b, SB_ITER(0), SB_ID(LS));
#endif

   /* We do greater than test on sync objects, and given the reference seqno
    * registers are all zero at init time, we need to initialize all syncobjs
    * with a seqno of one. */
   panvk_priv_mem_write(queue->syncobjs,
                        subqueue * sizeof(struct panvk_cs_sync64),
                        struct panvk_cs_sync64, syncobj) {
      syncobj->seqno = 1;
   }

   if (subqueue != PANVK_SUBQUEUE_COMPUTE) {
      struct cs_index heap_ctx_addr = cs_scratch_reg64(&b, 0);

      /* Pre-set the heap context on the vertex-tiler/fragment queues. */
      cs_move64_to(&b, heap_ctx_addr, queue->tiler_heap.context.dev_addr);
      cs_heap_set(&b, heap_ctx_addr);
   }
   cs_end(&b);

   assert(cs_is_valid(&b));

   const uint64_t init_stream_addr = cs_root_chunk_gpu_addr(&b);
   const uint32_t init_stream_size = cs_root_chunk_size(&b);

   panvk_priv_mem_flush(queue->tiler_heap.desc, 4096, init_stream_size);

   if (!dev->kmod.dev->props.kmd_owns_queue_ringbuf) {
      /* kbase: the same initialisation stream, but instead of handing it to a
       * kernel that submits it for us, place it at the start of the ring
       * buffer *without* publishing CS_INSERT.  The first real submission then
       * kicks "init + CALL" in one step, which is what a single submit at
       * queue-creation time achieves on panthor.
       *
       * Not kicking here is what keeps vkCreateDevice free of GPU work.
       */
      cs_builder_fini(&b);

      int ret = pan_kmod_group_queue_preload(
         dev->kmod.dev, queue->group_handle, subqueue,
         init_stream_addr, init_stream_size);

      if (ret)
         return panvk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                             "Failed to preload the subqueue init stream");

      mesa_logi("queue init: subqueue %d init stream preloaded (%u B), "
                "CS_INSERT still 0", (int)subqueue, init_stream_size);

      if (PANVK_DEBUG(TRACE) && dev->debug.decode_ctx) {
         pandecode_user_msg(dev->debug.decode_ctx,
                            "kbase subqueue %d init stream\n\n", (int)subqueue);
         pandecode_cs_binary(dev->debug.decode_ctx, init_stream_addr,
                             init_stream_size,
                             phys_dev->kmod.dev->props.gpu_id);
      }

      return VK_SUCCESS;
   }

   struct drm_panthor_sync_op syncop = {
      .flags =
         DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ | DRM_PANTHOR_SYNC_OP_SIGNAL,
      .handle = queue->syncobj_handle,
      .timeline_value = 0,
   };
   struct drm_panthor_queue_submit qsubmit = {
      .queue_index = subqueue,
      .stream_size = cs_root_chunk_size(&b),
      .stream_addr = cs_root_chunk_gpu_addr(&b),
      .latest_flush = pan_kmod_dev_query_flush_id(dev->kmod.dev),
      .syncs = DRM_PANTHOR_OBJ_ARRAY(1, &syncop),
   };
   cs_builder_fini(&b);

   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

   int ret = submit_group(dev, queue->group_handle, 1, &qsubmit);
   if (ret)
      return panvk_errorf(dev->vk.physical, VK_ERROR_INITIALIZATION_FAILED,
                          "Failed to initialized subqueue: %m");

   ret = drmSyncobjWait(dev->drm_fd, &queue->syncobj_handle, 1, INT64_MAX, 0,
                        NULL);
   if (ret)
      return panvk_errorf(dev->vk.physical, VK_ERROR_INITIALIZATION_FAILED,
                          "SyncobjWait failed: %m");

   drmSyncobjReset(dev->drm_fd, &queue->syncobj_handle, 1);

   if (PANVK_DEBUG(TRACE)) {
      pandecode_user_msg(dev->debug.decode_ctx, "Init subqueue %d binary\n\n",
                         subqueue);
      pandecode_cs_binary(dev->debug.decode_ctx, qsubmit.stream_addr,
                          qsubmit.stream_size,
                          phys_dev->kmod.dev->props.gpu_id);
   }

   return VK_SUCCESS;
}


#ifdef PANVK_KBASE_DIAG
/* a process-level registry of live queues, so the backend's 5 s resource
 * line (kbase_kmod.c) can report the wrapper-slot table and the per-subqueue
 * completion cells. Same discipline as the kmod-device registry and the
 * W165 sync registry: the queue is removed *before* its memory is freed
 * (cleanup_queue), one mutex guards both the registry and the field reads.
 */
static const char *m408_queues_line(void);

static struct {
   bool inited;
   mtx_t lock;
   struct panvk_gpu_queue *queues[8];
   unsigned count;
} g_m408_qreg;

static void
panvk_kbase_diag_queue_register(struct panvk_gpu_queue *queue)
{
   if (!g_m408_qreg.inited) {
      if (mtx_init(&g_m408_qreg.lock, mtx_plain) != thrd_success)
         return;
      g_m408_qreg.inited = true;
   }

   mtx_lock(&g_m408_qreg.lock);
   if (g_m408_qreg.count < ARRAY_SIZE(g_m408_qreg.queues))
      g_m408_qreg.queues[g_m408_qreg.count++] = queue;
   mtx_unlock(&g_m408_qreg.lock);

   /* The line printer lives in this per-arch file; hand it to the non-per-arch
    * accessor the backend's 5 s line calls. */
   panvk_kbase_diag_set_queue_printer(m408_queues_line);
}

static void
panvk_kbase_diag_queue_unregister(struct panvk_gpu_queue *queue)
{
   if (!g_m408_qreg.inited)
      return;

   mtx_lock(&g_m408_qreg.lock);
   for (unsigned i = 0; i < g_m408_qreg.count; i++) {
      if (g_m408_qreg.queues[i] == queue) {
         g_m408_qreg.queues[i] = g_m408_qreg.queues[--g_m408_qreg.count];
         break;
      }
   }
   mtx_unlock(&g_m408_qreg.lock);
}

/* One line: per live queue the slot table cursor and the completion state of
 * every subqueue, plus how often the reuse guard had to wait. */
static const char *
m408_queues_line(void)
{
   static char buf[1024];
   size_t off = 0;

   off += snprintf(buf + off, sizeof(buf) - off, "live=%u", g_m408_qreg.count);

   if (g_m408_qreg.inited)
      mtx_lock(&g_m408_qreg.lock);

   for (unsigned q = 0; q < g_m408_qreg.count && off < sizeof(buf) - 160; q++) {
      struct panvk_gpu_queue *queue = g_m408_qreg.queues[q];

      off += snprintf(buf + off, sizeof(buf) - off,
                      " q%u[group=%u slots=%u next=%u grows=%" PRIu64
                      " waits=%u wait_ms=%llu",
                      q, queue->group_handle, queue->kbase_slot_count,
                      queue->kbase_wrapper_slot_next, queue->kbase_slot_grows,
                      queue->w161_slot_waits,
                      (unsigned long long)(queue->w161_slot_wait_ns / 1000000ull));

      for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         const uint64_t value =
            kbase_progress_armed(queue, i)
               ? *(const volatile uint64_t *)queue->progress[i].host
               : 0;

         off += snprintf(buf + off, sizeof(buf) - off,
                         " c%u=%" PRIu64 "/%" PRIu64 "%s", i, value,
                         queue->progress[i].seqno,
                         value >= queue->progress[i].seqno ? "" : "!");
      }

      off += snprintf(buf + off, sizeof(buf) - off, "]");
   }
   if (g_m408_qreg.inited)
      mtx_unlock(&g_m408_qreg.lock);

   return buf;
}
#endif

static void
cleanup_queue(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

#ifdef PANVK_KBASE_DIAG
   /* leave the 5 s registry BEFORE anything is freed (PITFALLS 46). */
   panvk_kbase_diag_queue_unregister(queue);
#endif

   free(queue->kbase_slot_seqno);
   free(queue->kbase_slot_used);
   queue->kbase_slot_seqno = NULL;
   queue->kbase_slot_used = NULL;

   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++)
      finish_subqueue(queue, i);

   if (queue->utrace.sync)
      vk_sync_destroy(&dev->vk, queue->utrace.sync);

   finish_render_desc_ringbuf(queue);

   panvk_pool_free_mem(&queue->syncobjs);
}

static VkResult
init_queue(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   VkResult result;

   struct panvk_pool_alloc_info alloc_info = {
      .size =
         ALIGN_POT(sizeof(struct panvk_cs_sync64), 64) * PANVK_SUBQUEUE_COUNT,
      .alignment = 64,
   };

   struct panvk_pool *syncobjs_pool = &dev->mempools.rw;

   /* the wrapper-slot guard arrays start at the historical 16 slots per
    * subqueue and are grown on demand by kbase_wrapper_slots_ensure(). */
   queue->kbase_slot_count = PANVK_KBASE_WRAPPER_SLOTS;
   queue->kbase_slot_seqno =
      calloc((size_t)PANVK_SUBQUEUE_COUNT * queue->kbase_slot_count,
             sizeof(*queue->kbase_slot_seqno));
   queue->kbase_slot_used =
      calloc((size_t)PANVK_SUBQUEUE_COUNT * queue->kbase_slot_count,
             sizeof(*queue->kbase_slot_used));
   if (!queue->kbase_slot_seqno || !queue->kbase_slot_used)
      return panvk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   queue->syncobjs = panvk_pool_alloc_mem(syncobjs_pool, alloc_info);
   mesa_logi("kbase: W61 syncobjs BO from the %s pool (%zu bytes)",
             syncobjs_pool == &dev->mempools.rw_nc ? "uncached" : "cached",
             (size_t)alloc_info.size);
   if (!panvk_priv_mem_check_alloc(queue->syncobjs))
      return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to allocate subqueue sync objects");

   result = init_render_desc_ringbuf(queue);
   if (result != VK_SUCCESS)
      goto err_cleanup_queue;

   result = init_utrace(queue);
   if (result != VK_SUCCESS)
      goto err_cleanup_queue;

   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      result = init_subqueue(queue, i);
      if (result != VK_SUCCESS)
         goto err_cleanup_queue;
   }

   if (PANVK_DEBUG(TRACE))
      pandecode_next_frame(dev->debug.decode_ctx);

   return VK_SUCCESS;

err_cleanup_queue:
   cleanup_queue(queue);
   return result;
}

static VkResult
create_group(struct panvk_gpu_queue *queue,
             enum drm_panthor_group_priority group_priority,
             uint32_t shader_core_count)
{
   const struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(queue->vk.base.device->physical);

   const struct drm_panthor_csif_info *csif =
      pan_kmod_dev_query_csif_info(dev->kmod.dev);

   struct pan_kmod_group_queue_info qc[] = {
      [PANVK_SUBQUEUE_VERTEX_TILER] =
         {
            .priority = 1,
            .ringbuf_size = 64 * 1024,
            .cs_reg_count = csif ? csif->cs_reg_count : 0,
         },
      [PANVK_SUBQUEUE_FRAGMENT] =
         {
            .priority = 1,
            .ringbuf_size = 64 * 1024,
            .cs_reg_count = csif ? csif->cs_reg_count : 0,
         },
      [PANVK_SUBQUEUE_COMPUTE] =
         {
            .priority = 1,
            .ringbuf_size = 64 * 1024,
            .cs_reg_count = csif ? csif->cs_reg_count : 0,
         },
   };

   uint8_t max_compute_cores = util_bitcount64(phys_dev->compute_core_mask);
   uint8_t max_fragment_cores = util_bitcount64(phys_dev->fragment_core_mask);

   if (shader_core_count) {
      max_compute_cores = MIN2(shader_core_count, max_compute_cores);
      max_fragment_cores = MIN2(shader_core_count, max_fragment_cores);
   }

   struct pan_kmod_group_create_info gc = {
      .compute_core_mask = phys_dev->compute_core_mask,
      .fragment_core_mask = phys_dev->fragment_core_mask,
      .tiler_core_mask = 1,
      .max_compute_cores = max_compute_cores,
      .max_fragment_cores = max_fragment_cores,
      .max_tiler_cores = 1,
      .priority = group_priority,
      .queue_count = ARRAY_SIZE(qc),
      .queues = qc,
      .vm_id = pan_kmod_vm_handle(dev->kmod.vm),

      /* panvk installs a tiler-OOM exception handler in every tiler job
       * (panvk_per_arch(init_tiler_oom)() allocates it, setup_tiler_oom_ctx()
       * points the CS context at it and the draw path enables it right before
       * asking for the vertex/tiler work), so the group must be created with
       * the matching csi_handlers bit. Without it the kernel treats a
       * tiler-heap OOM as unrecoverable and terminates the group
       * (kbase: kbase_csf_cs_prepare_pending_oom_tiler_heap_chunk() takes the
       * incremental-rendering branch only when this flag is set), which turned
       * dEQP-VK.api.command_buffers.record_many_draws_{primary,secondary}_2 --
       * 262144 draws in one 512x256 render pass, far past the 128 MiB the heap
       * can grow to -- into a device loss.
       *
       * kbase-only: panthor's group-create ioctl has no such field and its
       * kernel owns the tiler heap.
       */
      .csi_handlers = !dev->kmod.dev->props.kmd_owns_queue_ringbuf
                         ? PAN_KMOD_GROUP_CSI_HANDLER_TILER_OOM
                         : 0,
   };

   /* The backend decides who allocates the queue ring buffers: panthor has
    * the kernel do it, kbase allocates/registers/binds them itself.
    */
   uint32_t group_handle = 0;
   if (pan_kmod_group_create(dev->kmod.dev, &gc, &group_handle))
      return panvk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                          "Failed to create a scheduling group");

   queue->group_handle = group_handle;
   return VK_SUCCESS;
}

static void
destroy_group(struct panvk_gpu_queue *queue)
{
   const struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   pan_kmod_group_destroy(dev->kmod.dev, queue->group_handle);
}

/* Create the KMD-side tiler heap, once, on demand.
 *
 * panthor does this at queue-creation time and then uses the result to build
 * the per-subqueue CS.  On kbase the ring buffers (and therefore the CS that
 * references the heap) are built by our own submit path, so nothing needs the
 * heap until a fragment queue is actually submitted to: deferring it keeps the
 * heap -- and its current failure on this device -- out of vkCreateDevice.
 */
static VkResult
ensure_tiler_heap(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);
   struct panvk_tiler_heap *tiler_heap = &queue->tiler_heap;

   if (tiler_heap->created)
      return VK_SUCCESS;

   struct pan_kmod_tiler_heap_create_info thc = {
      .vm_id = pan_kmod_vm_handle(dev->kmod.vm),
      .chunk_size = tiler_heap->chunk_size,
      .initial_chunk_count = phys_dev->csf.tiler.initial_chunks,
      .max_chunks = phys_dev->csf.tiler.max_chunks,
      /* W59: 65535 disables the in-flight backpressure the FW implements
       * (kbase's validate_allocation_request() returns -EBUSY once
       * nr_in_flight > target_in_flight, panthor's panthor_heap_grow() the
       * same).
       */
      .target_in_flight = 65535,
      /* kbase's CS_TILER_HEAP_INIT_1_13 wants the GPU VA of the buffer
       * descriptor used for tiler heap reclaims; the descriptor allocation
       * below is exactly that.  panthor ignores the field.
       */
      .buf_desc_va = panvk_priv_mem_dev_addr(tiler_heap->desc),
   };
   struct pan_kmod_tiler_heap_out thc_out;

   int ret = pan_kmod_tiler_heap_create(dev->kmod.dev, &thc, &thc_out);
   if (ret) {
      return panvk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                          "Failed to create a tiler heap context");
   }

   /* W158 step 1: the values actually handed to CS_TILER_HEAP_INIT and the
    * VAs it returned, so "did the knob take effect" is answerable from the
    * run log (raw fprintf so it survives MESA_LOG=null). */
   fprintf(stderr, "PANVK_KBASE HEAP PARAMS: vm_id=%u chunk_size=%u initial=%u "
                   "max=%u target_in_flight=%u buf_desc_va=0x%" PRIx64 " -> "
                   "handle=%u heap_ctx_va=0x%" PRIx64 " first_chunk_va=0x%" PRIx64
                   "\n",
           thc.vm_id, thc.chunk_size, thc.initial_chunk_count, thc.max_chunks,
           thc.target_in_flight, thc.buf_desc_va, thc_out.handle,
           thc_out.heap_ctx_va, thc_out.first_chunk_va);
   tiler_heap->context.handle = thc_out.handle;
   tiler_heap->context.dev_addr = thc_out.heap_ctx_va;
   tiler_heap->created = true;

   panvk_priv_mem_write_desc(tiler_heap->desc, 0, TILER_HEAP, cfg) {
      cfg.size = tiler_heap->chunk_size;
      cfg.base = thc_out.first_chunk_va;
      cfg.bottom = cfg.base + 64;
      cfg.top = cfg.base + cfg.size;
   }

   return VK_SUCCESS;
}

static VkResult
init_tiler(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);
   struct panvk_tiler_heap *tiler_heap = &queue->tiler_heap;
   VkResult result;

   /* We allocate the tiler heap descriptor and geometry buffer in one go,
    * so we can pass it through a single 64-bit register to the VERTEX_TILER
    * command streams. */
   struct panvk_pool_alloc_info alloc_info = {
      .size = (64 * 1024) + 4096,
      .alignment = 4096,
   };

   tiler_heap->desc = panvk_pool_alloc_mem(&dev->mempools.rw, alloc_info);
   if (!panvk_priv_mem_check_alloc(tiler_heap->desc)) {
      result = panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                            "Failed to create a tiler heap context");
      goto err_free_desc;
   }

   tiler_heap->chunk_size = phys_dev->csf.tiler.chunk_size;

   alloc_info.size = get_fbd_size(true, MAX_RTS);
#if PAN_ARCH >= 14
   const unsigned fbds_alignment = alignof(struct panvk_fb_layer_state);
#else
   const unsigned fbds_alignment = pan_alignment(FRAMEBUFFER);
#endif
   alloc_info.alignment = fbds_alignment;
   tiler_heap->oom_fbd = panvk_pool_alloc_mem(&dev->mempools.rw, alloc_info);
   if (!panvk_priv_mem_check_alloc(tiler_heap->oom_fbd)) {
      result = panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                            "Failed to create a scratch FBD");
      goto err_free_desc;
   }

   /* Same creation time as panthor.  This was briefly deferred on kbase while
    * CS_TILER_HEAP_INIT was failing; now that the JIT zone exists it is no
    * longer needed, and creating it here keeps one code path for both
    * backends.
    */
   result = ensure_tiler_heap(queue);
   if (result != VK_SUCCESS)
      goto err_free_desc;

   return VK_SUCCESS;

err_free_desc:
   panvk_pool_free_mem(&tiler_heap->desc);
   panvk_pool_free_mem(&tiler_heap->oom_fbd);
   return result;
}

static void
cleanup_tiler(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_tiler_heap *tiler_heap = &queue->tiler_heap;

   if (tiler_heap->created)
      pan_kmod_tiler_heap_destroy(dev->kmod.dev, tiler_heap->context.handle);

   panvk_pool_free_mem(&tiler_heap->desc);
   panvk_pool_free_mem(&tiler_heap->oom_fbd);
}

struct panvk_queue_submit {
   const struct panvk_physical_device *phys_dev;
   struct panvk_device *dev;
   struct panvk_gpu_queue *queue;

   bool process_utrace;
   bool force_sync;

   uint32_t qsubmit_count;
   uint32_t wait_queue_mask;
   uint32_t signal_queue_mask;
   uint32_t req_resource_subqueue_mask;
   /* subqueues this submission actually built a wrapper for, i.e. the
    * subqueues whose GPU work will carry its native-timeline waits/signals.
    * 0 means "no GPU work at all", and then a timeline signal has to be made
    * from the CPU (a legal submit with zero command buffers must still advance
    * the semaphore). */
   uint32_t native_tl_touched;

   struct drm_panthor_queue_submit *qsubmits;
   struct drm_panthor_sync_op *wait_ops;
   struct drm_panthor_sync_op *signal_ops;

   struct {
      uint32_t queue_mask;
      enum panvk_subqueue_id first_subqueue;
      enum panvk_subqueue_id last_subqueue;
      bool needs_clone;
      const struct u_trace *last_ut;
      struct panvk_utrace_flush_data *data_storage;

      struct panvk_utrace_flush_data *data[PANVK_SUBQUEUE_COUNT];
   } utrace;
};

struct panvk_queue_submit_stack_storage {
   struct drm_panthor_queue_submit qsubmits[8];
   struct drm_panthor_sync_op syncops[8];
};

static void
panvk_queue_submit_init(struct panvk_queue_submit *submit,
                        struct vk_queue *vk_queue)
{
   PAN_TRACE_FUNC(PAN_TRACE_VK_CSF);
   struct vk_device *vk_dev = vk_queue->base.device;

   *submit = (struct panvk_queue_submit){
      .phys_dev = to_panvk_physical_device(vk_dev->physical),
      .dev = to_panvk_device(vk_dev),
      .queue = container_of(vk_queue, struct panvk_gpu_queue, vk),
   };

   submit->process_utrace =
      u_trace_should_process(&submit->dev->utrace.utctx) &&
      submit->phys_dev->kmod.dev->props.timestamp_frequency;

   submit->force_sync = PANVK_DEBUG(TRACE) || PANVK_DEBUG(SYNC);
}

static void
panvk_queue_submit_init_storage(
   struct panvk_queue_submit *submit, const struct vk_queue_submit *vk_submit,
   struct panvk_queue_submit_stack_storage *stack_storage)
{
   PAN_TRACE_FUNC(PAN_TRACE_VK_CSF);
   submit->utrace.first_subqueue = PANVK_SUBQUEUE_COUNT;
   VkPipelineStageFlags2 cmd_stage_mask = VK_PIPELINE_STAGE_2_NONE;
   for (uint32_t i = 0; i < vk_submit->command_buffer_count; i++) {
      struct panvk_cmd_buffer *cmdbuf = container_of(
         vk_submit->command_buffers[i], struct panvk_cmd_buffer, vk);

      for (uint32_t j = 0; j < ARRAY_SIZE(cmdbuf->state.cs); j++) {
         struct cs_builder *b = panvk_get_cs_builder(cmdbuf, j);
         assert(cs_is_valid(b));
         if (cs_is_empty(b))
            continue;

         cmd_stage_mask |= panvk_get_subqueue_stages(j);
         submit->qsubmit_count++;

         struct panvk_subqueue *subq = &submit->queue->subqueues[j];
         /* If we need a resource the subqueue has not requested yet. */
         if (b->req_resource_mask & (~subq->req_resource.mask)) {
            /* Ensure we do not need a resource not expected for this subqueue. */
            assert(!(b->req_resource_mask & (~get_resource_mask(j))));
            submit->qsubmit_count++;
            submit->req_resource_subqueue_mask |= BITFIELD_BIT(j);
            subq->req_resource.mask = get_resource_mask(j);
         }

         struct u_trace *ut = &cmdbuf->utrace.uts[j];
         if (submit->process_utrace && u_trace_has_points(ut)) {
            submit->utrace.queue_mask |= BITFIELD_BIT(j);
            if (submit->utrace.first_subqueue == PANVK_SUBQUEUE_COUNT)
               submit->utrace.first_subqueue = j;
            submit->utrace.last_subqueue = j;
            submit->utrace.last_ut = ut;

            if (!(cmdbuf->flags &
                  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)) {
               /* we will follow the user cs with a timestamp copy cs */
               submit->qsubmit_count++;
               submit->utrace.needs_clone = true;
            }
         }
      }
   }

   /* wait_stages_mask is pipeline stages which limit
    * the second synchronization scope of a semaphore wait operation */
   VkPipelineStageFlags2 wait_stages_mask = cmd_stage_mask;
   for (uint32_t i = 0; i < vk_submit->wait_count; i++) {
      wait_stages_mask |= vk_submit->waits[i].stage_mask;
   }

   /* signal_stages_mask is pipeline stages which limit
    * the first synchronization scope of a semaphore signal operation */
   VkPipelineStageFlags2 signal_stages_mask = cmd_stage_mask;
   for (uint32_t i = 0; i < vk_submit->signal_count; i++) {
      signal_stages_mask |= vk_submit->signals[i].stage_mask;
   }

   /* if there is no cs in any subqueue */
   if (cmd_stage_mask == VK_PIPELINE_STAGE_2_NONE) {
      /* signal stage mask is TOP_OF_PIPE/NONE, signal immediately */
      if (signal_stages_mask == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT ||
          signal_stages_mask == VK_PIPELINE_STAGE_2_NONE) {
         signal_stages_mask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      }

      /* wait stage mask is BOTTOM_OF_PIPE/NONE, wait deferred */
      if (wait_stages_mask == VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT ||
          wait_stages_mask == VK_PIPELINE_STAGE_2_NONE) {
         wait_stages_mask = panvk_get_subqueue_stages(PANVK_SUBQUEUE_FRAGMENT) |
                            panvk_get_subqueue_stages(PANVK_SUBQUEUE_COMPUTE);
      }
   }

   submit->wait_queue_mask =
      vk_stages_to_subqueue_mask(wait_stages_mask, SYNC_SCOPE_SECOND);

   submit->signal_queue_mask =
      vk_stages_to_subqueue_mask(signal_stages_mask, SYNC_SCOPE_FIRST) |
      submit->utrace.queue_mask;

   /* Signal all subqueues if force_sync */
   if (submit->force_sync) {
      submit->signal_queue_mask |= BITFIELD_MASK(PANVK_SUBQUEUE_COUNT);
   }

   uint32_t syncop_count = 0;

   /* We add sync-only queue submits to place our wait/signal operations. */
   submit->qsubmit_count += util_bitcount(submit->wait_queue_mask);
   syncop_count += vk_submit->wait_count;

   submit->qsubmit_count += util_bitcount(submit->signal_queue_mask);
   syncop_count += util_bitcount(submit->signal_queue_mask);

   /* (2b): room for the synthesized sync-only wrapper of a submission that
    * has timeline waits but no GPU work at all (the reservation is capacity
    * only; nothing is written for a submission that does not need it). */
   if (kbase_native_timeline(to_panvk_device(submit->queue->vk.base.device)) &&
       vk_submit->wait_count > 0 &&
       cmd_stage_mask == VK_PIPELINE_STAGE_2_NONE)
      submit->qsubmit_count++;

   submit->qsubmits =
      submit->qsubmit_count <= ARRAY_SIZE(stack_storage->qsubmits)
         ? stack_storage->qsubmits
         : malloc(sizeof(*submit->qsubmits) * submit->qsubmit_count);

   submit->wait_ops = syncop_count <= ARRAY_SIZE(stack_storage->syncops)
                         ? stack_storage->syncops
                         : malloc(sizeof(*submit->wait_ops) * syncop_count);
   submit->signal_ops = submit->wait_ops + vk_submit->wait_count;

   /* reset so that we can initialize submit->qsubmits incrementally */
   submit->qsubmit_count = 0;

   if (submit->utrace.queue_mask) {
      submit->utrace.data_storage =
         malloc(sizeof(*submit->utrace.data_storage) *
                util_bitcount(submit->utrace.queue_mask));
   }
}

static void
panvk_queue_submit_cleanup_storage(
   struct panvk_queue_submit *submit,
   const struct panvk_queue_submit_stack_storage *stack_storage)
{
   if (submit->qsubmits != stack_storage->qsubmits)
      free(submit->qsubmits);
   if (submit->wait_ops != stack_storage->syncops)
      free(submit->wait_ops);

   /* either no utrace flush data or the data has been transferred to u_trace */
   assert(!submit->utrace.data_storage);
}

static void
panvk_queue_submit_init_utrace(struct panvk_queue_submit *submit,
                               const struct vk_queue_submit *vk_submit)
{
   PAN_TRACE_FUNC(PAN_TRACE_VK_CSF);

   if (!submit->utrace.queue_mask)
      return;

   /* u_trace_context processes trace events in order.  We want to make sure
    * it waits for the timestamp writes before processing the first event and
    * it can free the flush data after processing the last event.
    */
   struct panvk_utrace_flush_data *next = submit->utrace.data_storage;
   submit->utrace.data[submit->utrace.last_subqueue] = next++;
   submit->utrace.data[submit->utrace.last_subqueue]->free_self = true;

   u_foreach_bit(i, submit->utrace.queue_mask) {
      if (i != submit->utrace.last_subqueue)
         submit->utrace.data[i] = next++;

      const bool wait = i == submit->utrace.first_subqueue;
      *submit->utrace.data[i] = (struct panvk_utrace_flush_data){
         .subqueue = i,
         .sync = wait ? submit->queue->utrace.sync : NULL,
         .wait_value = wait ? submit->queue->utrace.next_value : 0,
         .free_self = false,
      };
   }
}

static void
panvk_queue_submit_init_req_resource(struct panvk_queue_submit *submit)
{
   if (!submit->req_resource_subqueue_mask)
      return;

   struct panvk_device *dev = submit->dev;
   uint32_t flush_id = pan_kmod_dev_query_flush_id(dev->kmod.dev);

   u_foreach_bit(i, submit->req_resource_subqueue_mask) {
      struct panvk_subqueue *subq = &submit->queue->subqueues[i];
      submit->qsubmits[submit->qsubmit_count++] =
         (struct drm_panthor_queue_submit){
            .queue_index = i,
            .stream_size = subq->req_resource.cs_buffer_size,
            .stream_addr = subq->req_resource.cs_buffer_addr,
            .latest_flush = flush_id,
         };
   }
}

static void
panvk_queue_submit_init_waits(struct panvk_queue_submit *submit,
                              const struct vk_queue_submit *vk_submit)
{
   PAN_TRACE_FUNC(PAN_TRACE_VK_CSF);
   if (!submit->wait_queue_mask)
      return;

   /* kbase has no DRM syncobj: /dev/mali0 is not a DRM device, so a submit wait
    * cannot be expressed as a drm_panthor_sync_op.  On this backend the waits
    * are carried by panvk_kbase_sync (a GPU-visible 64-bit seqno the CPU can
    * poll) and are applied by the submitting thread before GROUP_SUBMIT -- see
    * panvk_queue_submit_kbase_wait() below.  Nothing to fill in here.
    */
   if (submit->phys_dev->is_kbase)
      return;

   for (uint32_t i = 0; i < vk_submit->wait_count; i++) {
      const struct vk_sync_wait *wait = &vk_submit->waits[i];
      const struct vk_drm_syncobj *syncobj = vk_sync_as_drm_syncobj(wait->sync);
      assert(syncobj);

      submit->wait_ops[i] = (struct drm_panthor_sync_op){
         .flags = (syncobj->base.flags & VK_SYNC_IS_TIMELINE
                      ? DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ
                      : DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ) |
                  DRM_PANTHOR_SYNC_OP_WAIT,
         .handle = syncobj->syncobj,
         .timeline_value = wait->wait_value,
      };
   }

   u_foreach_bit(i, submit->wait_queue_mask) {
      submit->qsubmits[submit->qsubmit_count++] =
         (struct drm_panthor_queue_submit){
            .queue_index = i,
            .syncs =
               DRM_PANTHOR_OBJ_ARRAY(vk_submit->wait_count, submit->wait_ops),
         };
   }
}

/* is this sync one the *GPU* should wait on / signal?
 *
 * kbase_timeline_cell instances qualify, except the queue's own utrace timeline:
 * that one is never signalled on this backend (only the panthor path transfers
 * it to the queue syncobj), so putting a SYNC_WAIT64 for it in the ring would
 * block the ring instead of parking the submit the way today's emulated
 * timeline does. Leaving it out keeps its (debug-only) behaviour unchanged.
 */
static inline bool
panvk_native_timeline_sync(const struct panvk_gpu_queue *queue,
                           const struct vk_sync *sync)
{
   return panvk_kbase_is_timeline_cell(sync) && sync != queue->utrace.sync;
}

/* kbase: apply one submit's waits on the submitting thread.
 *
 * Vulkan only requires the waited-on work to be complete before the submitted
 * work starts; with the UMD owning the ring, doing that on the CPU before
 * GROUP_SUBMIT is equivalent, and it is what the kbase vk_sync type is built
 * for: panvk_kbase_sync_wait() polls the object's seqno and is woken by the
 * firmware's CS_EVENT_SIGNAL notification.  Binary and timeline semaphores both
 * reduce to "seqno >= wait_value" (a binary sync is the 0/1 case), which is the
 * comparison that function performs, so no separate path is needed.
 *
 * wait_flags = 0: an already-satisfied sync returns immediately, so the
 * VK_SYNC_WAIT_PENDING case needs no special handling in this first version.
 */
static VkResult
panvk_queue_submit_kbase_wait(struct panvk_queue_submit *submit,
                              const struct vk_queue_submit *vk_submit)
{
   if (vk_submit->wait_count == 0)
      return VK_SUCCESS;

   /* which kind of sync object this CPU wait is spent on. One
    * vk_sync_wait_many() covers the whole set, so the elapsed time can only be
    * attributed to a kind when every wait of this submit is of that kind; the
    * per-kind object counts are always exact. */
   unsigned wk_n[PANVK_M419_WAIT_KIND_COUNT] = {0};
   unsigned wk_kinds = 0;

   for (uint32_t i = 0; i < vk_submit->wait_count; i++)
      wk_n[M419_CLASSIFY_SYNC(vk_submit->waits[i].sync)]++;
   for (unsigned k = 0; k < PANVK_M419_WAIT_KIND_COUNT; k++) {
      if (wk_n[k])
         wk_kinds++;
   }
   const uint64_t wk_t0 = M419_NOW();
   M421_TL(PANVK_M421_TL_WAIT_BEGIN, (uint64_t)vk_submit->wait_count,
          vk_submit->wait_count ? (uint64_t)(uintptr_t)vk_submit->waits[0].sync : 0,
          (uint32_t)wk_kinds);

   /* with the native timeline the GPU carries the timeline waits (the
    * SYNC_WAIT64 the wrapper emits), so the CPU must not also block on them --
    * and, more importantly, must not park a wait-before-signal submission here:
    * the semaphore's cell exists from creation, so a value that has not been
    * signalled yet is exactly the case the GPU is there to wait for. Binary
    * syncs (semaphores, fences) keep the CPU wait below, unchanged, which is
    * also what leaves the release fast path untouched. */
   uint32_t cpu_wait_count = vk_submit->wait_count;

   if (kbase_native_timeline(to_panvk_device(submit->queue->vk.base.device))) {
      cpu_wait_count = 0;
      for (uint32_t i = 0; i < vk_submit->wait_count; i++) {
         if (!panvk_native_timeline_sync(submit->queue, vk_submit->waits[i].sync))
            cpu_wait_count++;
      }

      if (cpu_wait_count == 0) {
         M419_WAIT_NOTE(M419_NOW() - wk_t0, wk_kinds, wk_n);
         return VK_SUCCESS;
      }
   }

   /* W110: wait on the whole fence/semaphore set with one poll.  The previous
    * loop registered and waited on each object in turn; on kbase the kernel
    * notification is coalesced, so a later object's wakeup could be consumed
    * by the earlier object's drain.  The wait_many backend re-reads every
    * object after each drain.
    */
   VkResult result;

   if (cpu_wait_count == vk_submit->wait_count) {
      result = vk_sync_wait_many(&submit->dev->vk, vk_submit->wait_count,
                                 vk_submit->waits, VK_SYNC_WAIT_COMPLETE,
                                 UINT64_MAX);
   } else {
      STACK_ARRAY(struct vk_sync_wait, cpu_waits, cpu_wait_count);
      uint32_t n = 0;

      for (uint32_t i = 0; i < vk_submit->wait_count; i++) {
         if (!panvk_native_timeline_sync(submit->queue, vk_submit->waits[i].sync))
            cpu_waits[n++] = vk_submit->waits[i];
      }

      result = vk_sync_wait_many(&submit->dev->vk, n, cpu_waits,
                                 VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      STACK_ARRAY_FINISH(cpu_waits);
   }

   if (result != VK_SUCCESS) {
      /* Find the first object that did not reach its wait value. */
      uint64_t value = 0;

      for (uint32_t i = 0; i < vk_submit->wait_count; i++) {
         const struct vk_sync_wait *wait = &vk_submit->waits[i];

         if (panvk_native_timeline_sync(submit->queue, wait->sync))
            continue;

         /* W176: only timeline syncs have a value to read; asking a binary one
          * asserts in vk_sync_get_value() and turns a wait failure into a
          * process abort.  Binary syncs are handled by the "value < 1" test
          * below with value == 0. */
         if (!(wait->sync->flags & VK_SYNC_IS_TIMELINE)) {
            if (result != VK_SUCCESS) {
               panvk_csf_lost_log(submit->queue, __FILE__, __LINE__,
                                  VK_ERROR_DEVICE_LOST,
                                  "kbase submit wait: binary sync not signalled "
                                  "(VkResult %d)", (int)result);
               return vk_queue_set_lost(&submit->queue->vk,
                                        "kbase submit wait: binary sync not "
                                        "signalled (VkResult %d)",
                                        (int)result);
            }
            continue;
         }
         if (vk_sync_get_value(&submit->dev->vk, wait->sync, &value) !=
             VK_SUCCESS)
            continue;
         if ((wait->sync->flags & VK_SYNC_IS_TIMELINE) ? value < wait->wait_value
                                                       : value < 1)
         {
            panvk_csf_lost_log(submit->queue, __FILE__, __LINE__,
                               VK_ERROR_DEVICE_LOST,
                               "kbase submit wait: seqno %" PRIu64
                               " not reached (VkResult %d)",
                               wait->wait_value, (int)result);
            return vk_queue_set_lost(&submit->queue->vk,
                                     "kbase submit wait: seqno %" PRIu64
                                     " not reached (VkResult %d)",
                                     wait->wait_value, (int)result);
         }
      }

      panvk_csf_lost_log(submit->queue, __FILE__, __LINE__,
                         VK_ERROR_DEVICE_LOST,
                         "kbase submit wait failed (VkResult %d)", (int)result);
      return vk_queue_set_lost(&submit->queue->vk,
                               "kbase submit wait failed (VkResult %d)",
                               (int)result);
   }

   M419_WAIT_NOTE(M419_NOW() - wk_t0, wk_kinds, wk_n);
   M421_TL(PANVK_M421_TL_WAIT_END, (uint64_t)vk_submit->wait_count,
           (uint64_t)(M419_NOW() - wk_t0), (uint32_t)result);
   return VK_SUCCESS;
}

/* W154: the queue's per-subqueue completion object.  Two shapes have to work:
 * - blocking submit (default 0): a kbase vk_sync bound to the backend cell;
 * - decoupled submit (1): the bare cell itself, no vk_sync (see the queue
 * creation code).
 * Both are the same memory, so the address/read helpers below differ only in
 * which of the two the mode installed.
 */
static inline bool
kbase_progress_armed(const struct panvk_gpu_queue *queue, unsigned i)
{
   return queue->progress[i].host != NULL && queue->progress[i].gpu != 0;
}

/* Wait for subqueue i to reach `target`.  With the decoupled submit this is a
 * plain read of the cell the GPU writes (funnymdzz's model); with the blocking
 * submit it goes through the vk_sync the runtime sees. */
static VkResult
kbase_progress_wait(struct panvk_gpu_queue *queue, unsigned i, uint64_t target,
                    uint64_t abs_timeout_ns, const char *src)
{
   VkResult ret;

   /* attribute the wait's instants to this subqueue (measurement only). */
   panvk_kbase_wait_set_subqueue((int)i);
      M412_PW_PROLOGUE(queue->vk.base.device, queue->progress[i].sync, queue->progress[i].host, target);

   if (queue->progress[i].sync)
      ret = vk_sync_wait(queue->vk.base.device, queue->progress[i].sync, target,
                         VK_SYNC_WAIT_COMPLETE, abs_timeout_ns);
   else
      ret = panvk_kbase_wait_cell(queue->vk.base.device,
                                  (const volatile uint64_t *)queue->progress[i].host,
                                  target, abs_timeout_ns, src);

   if (ret == VK_ERROR_DEVICE_LOST && !vk_queue_is_lost(&queue->vk)) {
      /* W165: the wait already propagated the fault; make the queue say so. */
      panvk_csf_lost_log(queue, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                         "kbase: CSF fault (W165, cell wait), subqueue %u", i);
      vk_queue_set_lost(&queue->vk, "kbase: CSF fault (W165, cell wait)");
   }
   return ret;
}

/* element [subqueue][slot] of the growable guard array. */
static inline uint64_t *
kbase_slot_seqno_at(struct panvk_gpu_queue *queue, unsigned subqueue,
                    unsigned slot)
{
   assert(subqueue < PANVK_SUBQUEUE_COUNT);
   assert(slot < queue->kbase_slot_count);

   return &queue->kbase_slot_seqno[(size_t)subqueue * queue->kbase_slot_count +
                                   slot];
}

/* "this submission already handed out that slot" flag. */
static inline uint8_t *
kbase_slot_used_at(struct panvk_gpu_queue *queue, unsigned subqueue,
                   unsigned slot)
{
   return &queue->kbase_slot_used[(size_t)subqueue * queue->kbase_slot_count +
                                  slot];
}

/* start a fresh submission's slot set. A slot handed out for THIS
 * submission must never be handed out again for it -- the KMD copies every
 * stream of the submission into the ring buffer inside one group_submit ioctl,
 * so two qsubmits of one submission that point at the same slot would both copy
 * the slot's final contents (this is exactly W67's bug, and the reason the slot
 * array exists at all).
 */
static inline void
kbase_wrapper_slot_submit_begin(struct panvk_gpu_queue *queue)
{
   memset(queue->kbase_slot_used, 0,
          (size_t)PANVK_SUBQUEUE_COUNT * queue->kbase_slot_count);
}

/* make room for `need` distinct wrapper slots per subqueue.
 *
 * Until the slot array was fixed at PANVK_KBASE_WRAPPER_SLOTS (16) and a
 * submission with more command buffers than that simply rotated back onto a
 * slot the same submission was still using. With the decoupled submit the
 * reuse guard then waited for a wrapper that had not even been kicked yet, so
 * dEQP-VK.api.command_buffers.trim_command_pool (100 command buffers in one
 * vkQueueSubmit) stalled for the full 5 s guard deadline and the queue was
 * marked lost: "wrapper slot reuse timed out... subqueue 0/1/2 value=0
 * target=16 BEHIND", with the GPU never having run anything (ring_accepted=0).
 *
 * The call_buf allocations are per queue and happen at queue creation, so the
 * default path (a submission of <= 16 command buffers) allocates exactly what
 * it did before and every recorded chunk -- and therefore the census streams --
 * is unchanged. Only a submission that really needs more slots grows them.
 */
static bool
kbase_wrapper_slots_ensure(struct panvk_gpu_queue *queue, unsigned need)
{
   if (need <= queue->kbase_slot_count)
      return true;

   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const uint32_t slot_size = kbase_wrapper_slot_size(dev);
   /* One re-allocation per submission at most: round up (to a power of two, at
    * least 4x the historical 16) so a workload that grows once does not grow
    * again on the next command buffer. */
   const unsigned want =
      MAX2(4 * PANVK_KBASE_WRAPPER_SLOTS, util_next_power_of_two(need));

   uint64_t *seqno = calloc((size_t)PANVK_SUBQUEUE_COUNT * want,
                            sizeof(*seqno));
   uint8_t *used = calloc((size_t)PANVK_SUBQUEUE_COUNT * want, sizeof(*used));
   if (!seqno || !used) {
      mesa_loge("panvk: out of host memory for %u wrapper slots", want);
      free(seqno);
      free(used);
      return false;
   }

   /* rw_nc when tracing is on: the wrapper is written and read back (the KMD
    * copies it, and the W67 cross-check decodes it), so it wants a cached
    * mapping in the normal case, exactly like init_subqueue() chose. */
   struct panvk_pool *mempool =
      PANVK_DEBUG(TRACE) ? &dev->mempools.rw_nc : &dev->mempools.rw;

   for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      struct panvk_subqueue *subq = &queue->subqueues[i];
      struct panvk_pool_alloc_info alloc_info = {
         .size = (uint64_t)want * slot_size,
         .alignment = 8,
      };
      struct panvk_priv_mem mem = panvk_pool_alloc_mem(mempool, alloc_info);

      if (!panvk_priv_mem_check_alloc(mem)) {
         mesa_loge("panvk: failed to grow the wrapper slot array to %u slots",
                   want);
         free(seqno);
         free(used);
         return false;
      }

      /* The previous allocation is pool memory: it stays owned by the pool and
       * is returned with it.  The submit that is about to use the new slots has
       * not been built yet, so no in-flight wrapper lives in the old one. */
      subq->call_buf = mem;
      subq->call_buf_slots = want;
   }

   /* The guard values of the old slots are still meaningful: the next reuse of
    * slot s must still wait for the seqno its last occupant will write, and the
    * slot numbers themselves are unchanged (only the row stride moved).  The
    * same goes for the "already handed out in this submission" flags -- losing
    * them would let the rotation hand out a slot this submission is still
    * using, whose guard value is non-zero precisely because it belongs to this
    * submission, and the reuse wait would then block until the guard deadline. */
   for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      for (unsigned s = 0; s < queue->kbase_slot_count; s++) {
         seqno[(size_t)i * want + s] = *kbase_slot_seqno_at(queue, i, s);
         used[(size_t)i * want + s] = *kbase_slot_used_at(queue, i, s);
      }
   }

   free(queue->kbase_slot_seqno);
   free(queue->kbase_slot_used);
   queue->kbase_slot_seqno = seqno;
   queue->kbase_slot_used = used;
   queue->kbase_slot_count = want;
   queue->kbase_slot_grows++;

   mesa_logi("panvk: wrapper slot array grown to %u slots/subqueue (%u B each); "
             "%u slots of this submission were already in use",
             want, slot_size, need - 1);
   return true;
}

/* the wrapper slot for this (submission, subqueue). Rotates over the
 * per-subqueue slots and, in the decoupled submit, waits for the GPU to pass the
 * seqno the previous occupant of that slot will write before reusing it.
 * `fallback` is the command-buffer index the non-decoupled path uses. Returns
 * false when the reuse guard timed out -- the queue has been marked lost and the
 * caller must stop.
 *
 * the rotation is only a preference. A slot this submission already
 * used is never handed out again; if the rotation lands on one, the lowest free
 * slot is taken instead, and if there is no free slot the array is grown. The
 * guard wait only applies to a slot whose previous occupant belongs to an
 * earlier submission -- a slot used by the submission being built has not been
 * copied by the KMD yet, so waiting for it would wait forever.
 */
static bool
kbase_wrapper_slot_alloc(struct panvk_gpu_queue *queue, unsigned subqueue,
                         unsigned fallback, unsigned *out_slot)
{
   unsigned slot;

   if (panvk_kbase_deferred_sync()) {
      slot = queue->kbase_wrapper_slot_next % queue->kbase_slot_count;
      queue->kbase_wrapper_slot_next++;
   } else {
      slot = fallback < queue->kbase_slot_count ? fallback
                                                : queue->kbase_slot_count - 1;
   }

   if (*kbase_slot_used_at(queue, subqueue, slot)) {
      /* Prefer the lowest unused slot; then the rotation order above is not
       * disturbed for the submissions that do not need this path. */
      unsigned free_slot = queue->kbase_slot_count;

      for (unsigned s = 0; s < queue->kbase_slot_count; s++) {
         if (!*kbase_slot_used_at(queue, subqueue, s)) {
            free_slot = s;
            break;
         }
      }

      if (free_slot == queue->kbase_slot_count) {
         unsigned need = queue->kbase_slot_count + 1;

         /* Rounding inside kbase_wrapper_slots_ensure() makes one call enough
          * for any submission that fits in the rounded size; loop anyway so a
          * pathological submission still terminates with a correct slot. */
         if (!kbase_wrapper_slots_ensure(queue, need))
            return false;

         free_slot = queue->kbase_slot_count;
         for (unsigned s = 0; s < queue->kbase_slot_count; s++) {
            if (!*kbase_slot_used_at(queue, subqueue, s)) {
               free_slot = s;
               break;
            }
         }
         if (free_slot == queue->kbase_slot_count) {
            mesa_loge("panvk: no free wrapper slot for subqueue %u after growing "
                      "to %u slots", subqueue, queue->kbase_slot_count);
            return false;
         }
      }

      slot = free_slot;
   }

   *kbase_slot_used_at(queue, subqueue, slot) = 1;

   if (panvk_kbase_deferred_sync()) {
      const uint64_t need = *kbase_slot_seqno_at(queue, subqueue, slot);

      if (need != 0 && kbase_progress_armed(queue, subqueue)) {
         const uint64_t deadline = os_time_get_absolute_timeout(5000000000ull);
         const uint64_t w161_guard0 = os_time_get_nano();
         VkResult sres = kbase_progress_wait(queue, subqueue, need, deadline,
                                             "slot");

         queue->w161_slot_waits++;
         queue->w161_slot_wait_ns += os_time_get_nano() - w161_guard0;
#ifdef PANVK_KBASE_DIAG
         panvk_kbase_diag_slot_wait_add(1, os_time_get_nano() - w161_guard0);
         M419_SEG(PANVK_M419_SEG_SLOT, os_time_get_nano() - w161_guard0);
#endif

         if (sres != VK_SUCCESS) {
            panvk_csf_lost_log(queue, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                               "kbase: wrapper slot reuse timed out");
            vk_queue_set_lost(&queue->vk,
                              "kbase: wrapper slot reuse timed out");
            return false;
         }
      }
   }

   *out_slot = slot;
   return true;
}

static void
panvk_queue_submit_init_cmdbufs(struct panvk_queue_submit *submit,
                                const struct vk_queue_submit *vk_submit)
{
   PAN_TRACE_FUNC(PAN_TRACE_VK_CSF);
   struct panvk_device *dev = submit->dev;
   bool recorded_chunk = false;

   /* this submission gets its own set of wrapper slots; no slot may be
    * handed out twice within it (see kbase_wrapper_slot_submit_begin). */
   if (!dev->kmod.dev->props.kmd_owns_queue_ringbuf)
      kbase_wrapper_slot_submit_begin(submit->queue);

   /* ONE query_flush_id (KBASE_IOCTL_READ_USER_PAGE ioctl) per
    * submission. Every use below -- the per-command-buffer qsubmits, the
    * wrapper's FLUSH_CACHE2 operand, the W67 self-check and the utrace batch --
    * reuses this value. It used to be 7 reads per submission (2 per wrapper +
    * 1 per command buffer + the utrace batch); measured each read at
    * ~73-92 us, i.e. 92-93% of the whole gen window. A single snapshot is what
    * panthor does (one latest_flush per queue_run_job), and within a submission
    * the value only moves when another GPU client flushes concurrently.
    */
   const uint32_t submit_flush_id = w161_query_flush_id(dev->kmod.dev);

   /* collect this submission's native timeline work and its per-subqueue
    * completion markers. `touched` and `targets[]` are only exact for kbase
    * (mkd_owns_queue_ringbuf == false), which is the only backend that has the
    * native cell type at all.
    */
   struct panvk_native_tl tl = { 0 };
#ifdef PANVK_KBASE_DIAG
   /* one tracker entry and one WRAPPER record per wrapper, so a reader
    * can take exactly the timestamps that wrapper wrote. */
   unsigned m421_wrap_idx = 0;
#endif
   STACK_ARRAY(struct vk_sync_wait, tl_waits,
               vk_submit->wait_count ? vk_submit->wait_count : 1);
   STACK_ARRAY(struct vk_sync_signal, tl_signals,
               vk_submit->signal_count ? vk_submit->signal_count : 1);

   submit->native_tl_touched = 0;

   if (kbase_native_timeline(dev) &&
       !dev->kmod.dev->props.kmd_owns_queue_ringbuf) {
      for (uint32_t i = 0; i < vk_submit->wait_count; i++) {
         if (panvk_native_timeline_sync(submit->queue, vk_submit->waits[i].sync))
            tl_waits[tl.wait_count++] = vk_submit->waits[i];
      }
      for (uint32_t i = 0; i < vk_submit->signal_count; i++) {
         if (panvk_native_timeline_sync(submit->queue, vk_submit->signals[i].sync)) {
            /* Record the value the GPU is about to write, so an export_sync_file()
             * on this semaphore (which gets no wait value from the runtime) knows
             * what to wait for. */
            panvk_kbase_timeline_cell_arm(vk_submit->signals[i].sync,
                                          vk_submit->signals[i].signal_value);
            tl_signals[tl.signal_count++] = vk_submit->signals[i];
         }
      }

      if (tl.wait_count || tl.signal_count) {
         tl.on = true;
         tl.sync_only_subqueue = -1;
         tl.signal_subqueue = -1;
         tl.sync_only_waits = true;
         tl.waits = tl_waits;
         tl.signals = tl_signals;

         /* The value the last wrapper of a touched subqueue will write.  One
          * increment per (subqueue, cmdbuf-with-work) below, and wrappers are
          * only generated for the subqueues this loop touches, so a plain
          * prepass over the same condition gives the exact targets. */
         for (uint32_t j = 0; j < PANVK_SUBQUEUE_COUNT; j++) {
            unsigned n = 0;

            for (uint32_t i = 0; i < vk_submit->command_buffer_count; i++) {
               struct panvk_cmd_buffer *cmdbuf = container_of(
                  vk_submit->command_buffers[i], struct panvk_cmd_buffer, vk);

               if (!cs_is_empty(panvk_get_cs_builder(cmdbuf, j)))
                  n++;
            }

            if (!n)
               continue;

            tl.touched |= 1u << j;
            submit->native_tl_touched |= 1u << j;
            tl.nwrap[j] = n;
            tl.targets[j] = submit->queue->progress[j].seqno + n;
         }

         /* the writer is always the same subqueue, for every submission
          * of this queue (see the field comment). */
         tl.signal_subqueue = (int)PANVK_SUBQUEUE_COMPUTE;

         /* (2b): timeline waits but no command buffer contributed a
          * stream, so there is no wrapper to carry them. Synthesize a sync-only
          * one further down instead of signalling from the CPU. */
         if (tl.wait_count > 0 && tl.touched == 0) {
            tl.sync_only_subqueue = tl.signal_subqueue;
         } else if (tl.signal_count > 0 &&
                    !(tl.touched & BITFIELD_BIT(tl.signal_subqueue))) {
            /* GPU work, but none of it on the writer subqueue: give the
             * signal its own sync-only wrapper there (no timeline waits -- those
             * are already in the touched subqueues). */
            tl.sync_only_subqueue = tl.signal_subqueue;
            tl.sync_only_waits = false;
         }
      }
   }

   for (uint32_t i = 0; i < vk_submit->command_buffer_count; i++) {
      struct panvk_cmd_buffer *cmdbuf = container_of(
         vk_submit->command_buffers[i], struct panvk_cmd_buffer, vk);

      uint32_t flush_id = submit_flush_id;

      for (uint32_t j = 0; j < ARRAY_SIZE(cmdbuf->state.cs); j++) {
         struct cs_builder *b = panvk_get_cs_builder(cmdbuf, j);
         if (cs_is_empty(b))
            continue;

         uint64_t stream_addr = cs_root_chunk_gpu_addr(b);
         uint32_t stream_size = cs_root_chunk_size(b);

         if (!dev->kmod.dev->props.kmd_owns_queue_ringbuf) {
            /* kbase: the KMD copies this stream into the ring buffer verbatim,
             * so it has to be the CALL, not the chunk itself.
             */
            /* Remember the chunk itself (before flush turns it into a CALL):
             * if the completion object never signals, this is the code the GPU
             * is stuck in.  W38 forensics, see panvk_kbase_dump_streams().
             */
            if (panvk_kbase_dump_streams()) {
               /* The whole chunk buffer, not just the root chunk: the CALLed
                * sub-chunks (where the barrier waits live) are inside it too.
                */
               submit->queue->dbg_chunk[j].host = b->root_chunk.buffer.cpu;
               submit->queue->dbg_chunk[j].va = b->root_chunk.buffer.gpu;
               submit->queue->dbg_chunk[j].size =
                  b->root_chunk.buffer.capacity * sizeof(uint64_t);
               submit->queue->dbg_chunk[j].root_offset =
                  stream_addr - b->root_chunk.buffer.gpu;
               recorded_chunk = true;
            }
            /* W153: with the decoupled submit the CPU can run ahead, so the
             * wrapper slot must rotate over all slots (not restart at 0 every
             * submission) and a slot may only be reused once the GPU has
             * passed the seqno its previous wrapper will write.
             */
            unsigned slot;

            if (!kbase_wrapper_slot_alloc(submit->queue, j, i, &slot))
               return;

            const bool tl_first = tl.on && tl.nwrap_done[j] == 0;
            const bool tl_last = tl.on && tl.nwrap_done[j] + 1 == tl.nwrap[j];

            submit->queue->subqueues[j].wrapper_seq++;
            uint64_t m421_track_va = 0;
#ifdef PANVK_KBASE_DIAG
            m421_track_va = M421_TRACK_WRAPPER(
               dev, j, m421_wrap_idx, submit->queue->progress[j].seqno + 1,
               false);
            m421_wrap_idx++;
#endif
            panvk_cs_builder_kbase_flush(submit->queue, j, slot, i,
                                         vk_submit->command_buffer_count,
                                         submit_flush_id,
                                         stream_addr, stream_size, &tl,
                                         tl_first, tl_last, false,
                                         m421_track_va,
                                         &stream_addr, &stream_size);
            tl.nwrap_done[j]++;

            /* W153: remember which seqno this slot's wrapper will write, for
             * the reuse guard above. */
            if (panvk_kbase_deferred_sync())
               *kbase_slot_seqno_at(submit->queue, j, slot) =
                  submit->queue->progress[j].seqno;
         }

         submit->qsubmits[submit->qsubmit_count++] =
            (struct drm_panthor_queue_submit){
               .queue_index = j,
               .stream_size = stream_size,
               .stream_addr = stream_addr,
               .latest_flush = flush_id,
            };
      }

      if (util_bitcount(submit->utrace.queue_mask) > 0)
         flush_id = submit_flush_id;

      u_foreach_bit(j, submit->utrace.queue_mask) {
         struct u_trace *ut = &cmdbuf->utrace.uts[j];

         if (!u_trace_has_points(ut))
            continue;

         /* The last subqueue frees the flush data itself. */
         bool free_data = ut == submit->utrace.last_ut;

         struct u_trace clone_ut;
         if (!(cmdbuf->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)) {
            u_trace_init(&clone_ut, &dev->utrace.utctx);
            /* For every sq, the cs buffer needs to be freed. */
            free_data = true;

            /* The clone CS builder allocates all of its chunks (including the
             * root) from the utrace copy heap via alloc_clone_cs_buffer(). */
            struct panvk_utrace_clone_cs_ctx clone_ctx = {
               .dev = dev,
            };
            util_dynarray_init(&clone_ctx.cs_bufs, NULL);
            struct cs_builder clone_builder;
            panvk_per_arch(utrace_clone_init_builder)(&clone_builder, dev,
                                                      &clone_ctx);

            u_trace_clone_append(
               u_trace_begin_iterator(ut), u_trace_end_iterator(ut), &clone_ut,
               &clone_builder, panvk_per_arch(utrace_copy_buffer));

            panvk_per_arch(utrace_clone_finish_builder)(&clone_builder);

            submit->utrace.data[j]->clone_cs_bufs = clone_ctx.cs_bufs;

            /* A mid-build overflow allocation failure leaves the builder
             * invalid; flush the original instead of submitting a broken CS. */
            if (!cs_is_valid(&clone_builder)) {
               mesa_loge("utrace: clone CS builder invalid (allocation failed "
                         "mid-build); dropping trace for this submit");
               u_trace_fini(&clone_ut);
            } else {
               submit->qsubmits[submit->qsubmit_count++] =
                  (struct drm_panthor_queue_submit){
                     .queue_index = j,
                     .stream_size = cs_root_chunk_size(&clone_builder),
                     .stream_addr = cs_root_chunk_gpu_addr(&clone_builder),
                     .latest_flush = flush_id,
                  };

               ut = &clone_ut;
            }
         }

         u_trace_flush(ut, submit->utrace.data[j], dev->vk.current_frame,
                       free_data);
      }
   }

   /* (2b): build the sync-only wrapper decided above. It carries the
    * submission's timeline SYNC_WAIT64s and SYNC_SET64s and no work at all, so a
    * legal zero-command-buffer submission still advances its semaphore in the
    * right order (dEQP synchronization2 wait.host_wait_before_signal chains
    * several of these and expects them to resolve in ring order). */
   if (tl.on && tl.sync_only_subqueue >= 0) {
      const unsigned subq = (unsigned)tl.sync_only_subqueue;
      unsigned slot;
      uint64_t stream_addr = 0;
      uint32_t stream_size = 0;

      if (!kbase_wrapper_slot_alloc(submit->queue, subq, 0, &slot))
         return;

      submit->queue->subqueues[subq].wrapper_seq++;
      uint64_t m421_track_va = 0;
#ifdef PANVK_KBASE_DIAG
      /* The synthesized wrapper has no CALL; it is the one record that has to
       * say so (`empty`), and it gets its own tracker entry like every other. */
      m421_track_va = M421_TRACK_WRAPPER(
         dev, subq, m421_wrap_idx, submit->queue->progress[subq].seqno + 1,
         true);
      m421_wrap_idx++;
#endif
      panvk_cs_builder_kbase_flush(submit->queue, subq, slot, 0, 1,
                                   submit_flush_id, 0, 0, &tl,
                                   tl.sync_only_waits, true, true,
                                   m421_track_va,
                                   &stream_addr, &stream_size);

      submit->qsubmits[submit->qsubmit_count++] =
         (struct drm_panthor_queue_submit){
            .queue_index = subq,
            .stream_size = stream_size,
            .stream_addr = stream_addr,
            .latest_flush = submit_flush_id,
         };

      if (panvk_kbase_deferred_sync())
         *kbase_slot_seqno_at(submit->queue, subq, slot) =
            submit->queue->progress[subq].seqno;

      submit->native_tl_touched |= BITFIELD_BIT(subq);

      if (pan_kmod_trace())
         mesa_logi("panvk:  sync-only wrapper subq=%u stream=0x%" PRIx64
                   " size=%u", subq, stream_addr, stream_size);
   }

   /* we've transferred the data ownership to utrace, if any */
   submit->utrace.data_storage = NULL;

   STACK_ARRAY_FINISH(tl_waits);
   STACK_ARRAY_FINISH(tl_signals);

   if (recorded_chunk && panvk_kbase_dump_streams())
      panvk_kbase_dump_streams_now(submit->queue);
}

static void
panvk_queue_submit_init_signals(struct panvk_queue_submit *submit,
                                const struct vk_queue_submit *vk_submit)
{
   PAN_TRACE_FUNC(PAN_TRACE_VK_CSF);
   struct panvk_gpu_queue *queue = submit->queue;

   uint32_t signal_op = 0;
   u_foreach_bit(i, submit->signal_queue_mask) {
      submit->signal_ops[signal_op] = (struct drm_panthor_sync_op){
         .flags = DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ |
                  DRM_PANTHOR_SYNC_OP_SIGNAL,
         .handle = queue->syncobj_handle,
         .timeline_value = signal_op + 1,
      };

      submit->qsubmits[submit->qsubmit_count++] =
         (struct drm_panthor_queue_submit){
            .queue_index = i,
            .syncs = DRM_PANTHOR_OBJ_ARRAY(1, &submit->signal_ops[signal_op++]),
         };
   }
}


/* Marshal a panthor-shaped queue-submit array into the backend-agnostic form.
 *
 * PROVISIONAL: this conversion is only here so that the panthor path can go
 * through pan_kmod_group_submit() unchanged while the submit path decides the final
 * submit/sync interface (probe/docs/kbase-submit-sync-design.md).
 */
static int
submit_group(struct panvk_device *dev, uint32_t group_handle,
             uint32_t qsubmit_count,
             const struct drm_panthor_queue_submit *qsubmits)
{
   /* A *submission* can carry more queue submits than a group has queues: one
    * per (command buffer, subqueue) with a recorded stream, plus sync-only
    * submits that panvk adds to place its wait/signal operations. Sizing this
    * by PAN_KMOD_MAX_QUEUES_PER_GROUP (the queue count of a group) was wrong.
    *
    * and a fixed 64 was wrong too. One vkQueueSubmit may carry more than
    * 64 streams -- dEQP-VK.api.command_buffers.trim_command_pool submits 100
    * command buffers in one call, i.e. up to 3 x 100 = 300 queue submits -- and
    * the old fixed array made that submission fail with "too many queue
    * submits". Keep the on-stack arrays for the common case and spill to the
    * heap beyond them.
    */
#define PANVK_MAX_QUEUE_SUBMITS 64
   struct pan_kmod_group_submit_queue queues_stack[PANVK_MAX_QUEUE_SUBMITS];
   struct pan_kmod_group_sync_op syncs_stack[64];
   struct pan_kmod_group_submit_queue *queues = queues_stack;
   struct pan_kmod_group_sync_op *syncs = syncs_stack;
   unsigned sync_idx = 0;
   unsigned sync_capacity = ARRAY_SIZE(syncs_stack);

   if (qsubmit_count > ARRAY_SIZE(queues_stack)) {
      queues = malloc(sizeof(*queues) * qsubmit_count);
      if (!queues) {
         mesa_loge("out of host memory for %u queue submits", qsubmit_count);
         return -1;
      }
   }

   for (unsigned i = 0; i < qsubmit_count; i++) {
      const struct drm_panthor_sync_op *ops =
         (const struct drm_panthor_sync_op *)(uintptr_t)qsubmits[i].syncs.array;

      if (sync_idx + qsubmits[i].syncs.count > sync_capacity) {
         /* First overflow: switch to a heap array big enough for everything
          * this submission can still add. */
         unsigned want = sync_idx;
         for (unsigned k = i; k < qsubmit_count; k++)
            want += qsubmits[k].syncs.count;
         want = MAX2(want, sync_capacity * 2);

         struct pan_kmod_group_sync_op *big = malloc(sizeof(*big) * want);
         if (!big) {
            mesa_loge("too many sync operations in one submit");
            goto fail;
         }
         memcpy(big, syncs, sync_idx * sizeof(*big));
         if (syncs != syncs_stack)
            free(syncs);
         syncs = big;
         sync_capacity = want;
      }

      queues[i] = (struct pan_kmod_group_submit_queue){
         .index = qsubmits[i].queue_index,
         .stream_addr = qsubmits[i].stream_addr,
         .stream_size = qsubmits[i].stream_size,
         .latest_flush = qsubmits[i].latest_flush,
         .sync_count = qsubmits[i].syncs.count,
         .syncs = &syncs[sync_idx],
      };

      for (unsigned j = 0; j < qsubmits[i].syncs.count; j++) {
         syncs[sync_idx++] = (struct pan_kmod_group_sync_op){
            .flags = ops[j].flags,
            .handle = ops[j].handle,
            .point = ops[j].timeline_value,
         };
      }
   }

   const struct pan_kmod_group_submit submit = {
      .group_handle = group_handle,
      .queue_count = qsubmit_count,
      .queues = queues,
   };

   const int ret = pan_kmod_group_submit(dev->kmod.dev, &submit);

   if (queues != queues_stack)
      free(queues);
   if (syncs != syncs_stack)
      free(syncs);

   return ret;

fail:
   if (queues != queues_stack)
      free(queues);
   if (syncs != syncs_stack)
      free(syncs);
   return -1;
}

/* W98: the backend's PANVK_KBASE_TIMING switch, read on this side too so
 * one submit produces one pair of lines (vk-side stages + backend stages).
 *
 * PANVK_KBASE_TIMING is the merged name; the two older ones
 * (PANVK_KBASE_SUBMIT_TIMING, PANVK_KBASE_W161_TIMING) are still accepted so
 * existing run recipes keep working.
 */
static bool
panvk_kbase_submit_timing(void)
{
   /* PANVK_KBASE_TIMING and its two aliases are deleted. */
   return false;
}

static VkResult
panvk_queue_submit_ioctl(struct panvk_queue_submit *submit,
                         const struct vk_queue_submit *vk_submit)
{
   const struct panvk_device *dev = submit->dev;
   struct panvk_gpu_queue *queue = submit->queue;
   int ret;

   /* W98: same switch as the backend's PANVK_KBASE_TIMING; the two
    * halves of one submit are timed on their own side of the boundary.
    */
   const bool timing = panvk_kbase_submit_timing();
   const uint64_t t_vk0 = timing ? os_time_get_nano() : 0;
   uint64_t t_wait = 0, t_flush = 0;



   if (submit->phys_dev->is_kbase) {
      const uint64_t m419_wait0 = M419_NOW();
      VkResult wait_result = panvk_queue_submit_kbase_wait(submit, vk_submit);

      M419_SEG_FROM(PANVK_M419_SEG_WAIT, m419_wait0);
      if (wait_result != VK_SUCCESS)
         return wait_result;
   }
   if (timing)
      t_wait = os_time_get_nano() - t_vk0;

   if (PANVK_DEBUG(TRACE)) {
      /* If we're tracing, we need to reset the desc ringbufs and the CS
       * tracebuf. */
      for (uint32_t i = 0; i < ARRAY_SIZE(queue->subqueues); i++) {
         panvk_priv_mem_rmw(queue->subqueues[i].context, 0,
                            struct panvk_cs_subqueue_context, ctx) {
            if (ctx->render.desc_ringbuf.ptr) {
               ctx->render.desc_ringbuf.ptr =
                  queue->render_desc_ringbuf.addr.dev;
               ctx->render.desc_ringbuf.pos = 0;
            }

            if (ctx->debug.tracebuf.cs)
               ctx->debug.tracebuf.cs = queue->subqueues[i].tracebuf.addr.dev;
         }
      }
   }

   /* Flush pending synchronization requests before submitting the job, to
    * make sure things are GPU-visible. */
   const uint64_t t_flush0 = timing ? os_time_get_nano() : 0;

   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

   if (timing)
      t_flush = os_time_get_nano() - t_flush0;


   ret = submit_group((struct panvk_device *)dev, queue->group_handle,
                      submit->qsubmit_count, submit->qsubmits);

   if (timing) {
      const uint64_t t_end = os_time_get_nano();

      fprintf(stderr, "PANVK_KBASE SUBMIT TIMING: vk-side wait=%" PRIu64
              " us flush_bo_map_syncs=%" PRIu64 " us group_submit=%" PRIu64
              " us ioctl_total=%" PRIu64 " us\n",
              t_wait / 1000, t_flush / 1000, (t_end - t_flush0) / 1000,
              (t_end - t_vk0) / 1000);
   }
   if (ret) {
      panvk_csf_lost_log(queue, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                         "GROUP_SUBMIT failed: ret=%d errno=%d", ret, errno);
      return vk_queue_set_lost(&queue->vk, "GROUP_SUBMIT: %m");
   }

   return VK_SUCCESS;
}

/* W38 forensics: dump what the GPU was executing when the completion object
 * never signalled -- the three chunks, the CALL stubs and the subqueue contexts
 * (which hold panvk's syncobjs[] that the in-chunk SYNC_WAIT64s poll).  Off
 * unless PANVK_KBASE_DUMP_STREAMS=1.
 */
static bool
panvk_kbase_dump_streams(void)
{
   static int v = -1;
   static unsigned calls;

   return kbase_debug_option("PANVK_KBASE_DUMP_STREAMS", &v, &calls, false);
}

static uint64_t
panvk_dbg_mem_size(struct panvk_priv_mem mem)
{
   struct panvk_priv_bo *bo = panvk_priv_mem_bo(mem);

   return bo ? pan_kmod_bo_size(bo->bo) - mem.offset : 0;
}

/* W69: read the three probe marks of every subqueue and print the RAW value of
 * each slot plus the (barrier_seq, step) it encodes, and the furthest pair
 * reached.  Host-side read of the subqueue context (uncached pool).
 */
static void
panvk_w69_report_marks(struct panvk_gpu_queue *queue, const char *where)
{
   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      struct panvk_subqueue *subq = &queue->subqueues[i];
      uint64_t marks[3] = { 0, 0, 0 };
      uint32_t best_seq = 0, best_k = 0;
      bool any = false;

      panvk_priv_mem_readback(subq->context,
                              offsetof(struct panvk_cs_subqueue_context,
                                       w69_mark),
                              uint64_t, m) {
         for (unsigned k = 0; k < 3; k++) {
            const uint64_t v = m[k];
            uint32_t seq, step;

            marks[k] = v;
            if ((v & PANVK_W69_MAGIC) != PANVK_W69_MAGIC)
               continue;

            seq = (uint32_t)((v >> 8) & 0xffffffu);
            step = (uint32_t)(v & 0xffu);
            if (!any || seq > best_seq || (seq == best_seq && step >= best_k)) {
               any = true;
               best_seq = seq;
               best_k = step;
            }
         }
      }

      mesa_logi("panvk: W69 %s subqueue %u: raw[0]=0x%016" PRIx64
                " raw[1]=0x%016" PRIx64 " raw[2]=0x%016" PRIx64
                " -> dec[0]=(seq=%u,step=%u) dec[1]=(seq=%u,step=%u) "
                "dec[2]=(seq=%u,step=%u) furthest=(seq=%u,step=%u) any=%s",
                where, i, marks[0], marks[1], marks[2],
                (uint32_t)((marks[0] >> 8) & 0xffffffu), (uint32_t)(marks[0] & 0xffu),
                (uint32_t)((marks[1] >> 8) & 0xffffffu), (uint32_t)(marks[1] & 0xffu),
                (uint32_t)((marks[2] >> 8) & 0xffffffu), (uint32_t)(marks[2] & 0xffu),
                best_seq, best_k, any ? "yes" : "no");
   }
}

static void
panvk_kbase_dump_streams_now(struct panvk_gpu_queue *queue)
{
   static unsigned seq;
   char path[128], txt[128];

   const char *dump_dir = "/tmp/kbase-streams";
   os_mkdir(dump_dir, 0700);
   snprintf(txt, sizeof(txt), "%s/dump%u.txt", dump_dir, seq);
   FILE *meta = fopen(txt, "w");
   if (meta)
      fprintf(meta, "# W38 dump %u: chunks, call stubs and subqueue contexts\n", seq);

   for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      struct panvk_subqueue *subq = &queue->subqueues[i];
      struct {
         const char *name;
         const void *host;
         uint64_t va;
         uint64_t size;
      } items[] = {
         {"chunk", queue->dbg_chunk[i].host, queue->dbg_chunk[i].va,
          queue->dbg_chunk[i].size},
         {"call", panvk_priv_mem_host_addr(subq->call_buf),
          panvk_priv_mem_dev_addr(subq->call_buf),
          panvk_dbg_mem_size(subq->call_buf)},
         {"ctx", panvk_priv_mem_host_addr(subq->context),
          panvk_priv_mem_dev_addr(subq->context),
          panvk_dbg_mem_size(subq->context)},
      };

      for (unsigned k = 0; k < ARRAY_SIZE(items); k++) {
         if (!items[k].host || !items[k].size)
            continue;
         snprintf(path, sizeof(path), "%s/dump%u-sq%u-%s.bin", dump_dir,
                  seq, i, items[k].name);
         FILE *f = fopen(path, "wb");
         if (f) {
            fwrite(items[k].host, 1, items[k].size, f);
            fclose(f);
            if (meta)
               fprintf(meta, "subqueue %u %s: va=0x%" PRIx64 " size=%" PRIu64
                             " file=%s\n", i, items[k].name, items[k].va,
                       items[k].size, path);
         }
      }
   }
   if (meta) {
      fprintf(meta, "# offsetof(syncobjs)=%zu sizeof(panvk_cs_sync64)=%zu\n",
              offsetof(struct panvk_cs_subqueue_context, syncobjs),
              sizeof(struct panvk_cs_sync64));
      /* W56: did the tiler-heap OOM path fire?  The tiler OOM exception handler
       * increments tiler_oom_ctx.counter (panvk_vX_cmd_draw.c) and kbase's
       * kernel-side OOM tracking only kicks in when the heap cannot grow
       * (mali_kbase_csf_tiler_heap.c:validate_allocation_request()).  Heap
       * geometry we ask for: chunk_size/initial/max_chunks/target_in_flight.
       */
      for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         const uint8_t *ctx = panvk_priv_mem_host_addr(queue->subqueues[i].context);

         if (!ctx)
            continue;
         uint32_t toom_counter;
         uint64_t heap_ptr = 0, geom = 0;

         memcpy(&toom_counter,
                ctx + offsetof(struct panvk_cs_subqueue_context,
                               tiler_oom_ctx.counter), sizeof(toom_counter));
         memcpy(&heap_ptr, ctx + offsetof(struct panvk_cs_subqueue_context,
                                          render.tiler_heap), sizeof(heap_ptr));
         memcpy(&geom, ctx + offsetof(struct panvk_cs_subqueue_context,
                                      render.geom_buf), sizeof(geom));
         fprintf(meta, "heap[%u] tiler_oom_counter=%u render.tiler_heap=0x%" PRIx64
                       " geom_buf=0x%" PRIx64 "\n", i, toom_counter, heap_ptr, geom);
      }
      /* W58: highest landed mark inside flush_tiling()'s tiler-finish region. */
      for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         const uint8_t *ctx = panvk_priv_mem_host_addr(queue->subqueues[i].context);
         int highest = -1;

         if (!ctx)
            continue;
         for (unsigned k = 0; k < 6; k++) {
            uint64_t v;

            memcpy(&v, ctx + offsetof(struct panvk_cs_subqueue_context,
                                      w58_mark[k]), sizeof(v));
            if (v != 0 && v != PANVK_W58_MARK_MAGIC + k)
               fprintf(meta, "w58mark[%u] slot %u unexpected 0x%" PRIx64 "\n",
                       i, k, v);
            else if (v)
               highest = (int)k;
         }
         fprintf(meta, "w58mark[%u] highest_landed=%d (6 slots)\n", i, highest);
      }
      fprintf(meta, "# heap geometry asked for: chunk_size=%u initial=%u max=%u"
                    " target_in_flight=65535\n",
              queue->tiler_heap.chunk_size, 5u, 64u);
      /* The context's syncobjs field is a *pointer* to the array; the array
       * itself lives in queue->syncobjs.  Both are reported: the pointer so the
       * disassembly's load can be followed, the array for the actual values.
       */
      const uint8_t *so = panvk_priv_mem_host_addr(queue->syncobjs);
      fprintf(meta, "# syncobjs array @0x%" PRIx64 " (queue->syncobjs)\n",
              panvk_priv_mem_dev_addr(queue->syncobjs));
      for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         struct panvk_subqueue *subq = &queue->subqueues[i];
         const uint8_t *ctx = panvk_priv_mem_host_addr(subq->context);
         const uint64_t ptr = ctx ? *(const uint64_t *)(ctx +
            offsetof(struct panvk_cs_subqueue_context, syncobjs)) : 0;
         uint64_t seqno = 0, error = 0;
         if (so) {
            seqno = ((const uint64_t *)so)[i * 2];
            error = ((const uint64_t *)so)[i * 2 + 1];
         }
         fprintf(meta, "syncobjs[%u] seqno=%" PRIu64 " error=0x%" PRIx64
                       " (ctx field ptr=0x%" PRIx64 ")\n", i, seqno, error, ptr);

         /* The wait target is PROGRESS_SEQNO[j] + relative, and those are CS
          * registers (116/118/120, 64-bit pairs) whose host mirror is
          * subq->reg_file.  Without this column the table cannot be judged.
          */
         if (subq->reg_file) {
            fprintf(meta, "reg_file[%u] r116=%u r117=%u r118=%u r119=%u "
                          "r120=%u r121=%u\n", i,
                    subq->reg_file[116], subq->reg_file[117],
                    subq->reg_file[118], subq->reg_file[119],
                    subq->reg_file[120], subq->reg_file[121]);
         }

      }
      fclose(meta);
   }
   mesa_loge("panvk: W38 stream dump written to /tmp/kbase-streams (dump%u)", seq);
   seq++;
}

/* --- W65: completion-latency measurement -----------------------------------
 * "The completion object has not moved after 2 s" used to be a verdict (the
 * queue is declared lost).  W63A showed the same case family passing or
 * aborting depending on when it ran, so the wait path now *measures* instead:
 * it polls for the whole budget and records, per completion object, the submit
 * ordinal, the subqueue and the arrival delay in milliseconds.  One CTS case
 * runs in one process, so the case's maximum delay is one number, printed at
 * process exit (and parsed by probe/tools/cts-session.sh).
 */
static uint64_t w65_submit_seq;
static uint64_t w65_max_ms;
static uint64_t w65_wait_count;
static uint64_t w65_slow_count;
static uint64_t w65_timeout_count;
static bool w65_atexit_registered;

static void
w65_note_completion(uint64_t submit, unsigned subq, uint64_t arrival_ms)
{
   /* Definition of "slow": any completion that would have failed the old
    * hard-coded 2 s budget.  Cluster those and the DVFS story can be read off
    * the curve; see W65A-report.md.
    */
   w65_wait_count++;
   if (arrival_ms > w65_max_ms)
      w65_max_ms = arrival_ms;
   if (arrival_ms > 2000)
      w65_slow_count++;

   mesa_logi("panvk: kbase completion arrival: submit=%" PRIu64 " subq=%u "
             "after %" PRIu64 " ms%s",
             submit, subq, arrival_ms, arrival_ms > 2000 ? " (>2 s)" : "");
}

static void
w65_print_case_latency(void)
{
   fprintf(stderr,
           "PANVK_KBASE CASE MAX COMPLETION LATENCY: %" PRIu64 " ms "
           "(%" PRIu64 " completion wait(s), %" PRIu64 " over 2 s, "
           "%" PRIu64 " over budget)\n",
           w65_max_ms, w65_wait_count, w65_slow_count, w65_timeout_count);
}

/* W153/W154: the wait the pending syncs carry.  `data` is the queue, `targets[i]`
 * is the completion seqno subqueue i will write for that submission.
 */
static VkResult
kbase_wait_sync_targets(void *data,
                        const uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT],
                        uint64_t abs_timeout_ns)
{
   struct panvk_gpu_queue *queue = data;


   STATIC_ASSERT(PANVK_KBASE_SYNC_TARGET_COUNT >= PANVK_SUBQUEUE_COUNT);
   for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      if (!targets[i] || !kbase_progress_armed(queue, i))
         continue;

      VkResult result =
         kbase_progress_wait(queue, i, targets[i], abs_timeout_ns, "pending");
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

/* read-only: a pending submission's (cell, target) pairs as real
 * sync_file fds, for the Android release fast path (panvk_android.c reaches
 * this through panvk_kbase_export_func because the progress cells are
 * per-arch). `data` is the queue that panvk_kbase_sync_set_pending() stored,
 * `targets[i]` the seqno subqueue i will write, and queue->progress[i].gpu that
 * subqueue's completion cell -- the address the wrapper's tail SYNC_ADD64
 * targets, and the one kbase_kmod_export_sync_file() has to be given (kbase is
 * SAME_VA, so it is the host address too).
 *
 * Nothing here waits: the KCPU queue does the waiting, which is the point.
 */
static int
kbase_pending_export(void *data,
                     const uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT],
                     int fds[PANVK_KBASE_SYNC_TARGET_COUNT],
                     const volatile uint64_t *hosts[PANVK_KBASE_SYNC_TARGET_COUNT])
{
   struct panvk_gpu_queue *queue = data;
   struct panvk_device *dev =
      container_of(queue->vk.base.device, struct panvk_device, vk);

   for (unsigned i = 0; i < PANVK_KBASE_SYNC_TARGET_COUNT; i++) {
      fds[i] = -1;
      if (hosts)
         hosts[i] = NULL;
   }

   for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT &&
                        i < PANVK_KBASE_SYNC_TARGET_COUNT; i++) {
      if (!targets[i] || !kbase_progress_armed(queue, i))
         continue;

      int fd = -1;
      const int ret = kbase_kmod_export_sync_file(dev->kmod.dev,
                                                  queue->progress[i].gpu,
                                                  targets[i], &fd);
      if (ret || fd < 0) {
         for (unsigned j = 0; j < i; j++) {
            if (fds[j] >= 0) {
               close(fds[j]);
               fds[j] = -1;
            }
         }
         return ret ? ret : -EIO;
      }
      fds[i] = fd;
      if (hosts)
         hosts[i] = (const volatile uint64_t *)queue->progress[i].host;
   }

   return 0;
}

static void
panvk_queue_submit_process_signals(struct panvk_queue_submit *submit,
                                   const struct vk_queue_submit *vk_submit)
{
   struct panvk_device *dev = submit->dev;
   struct panvk_gpu_queue *queue = submit->queue;
   ASSERTED int ret;

   if (!submit->signal_queue_mask)
      return;

   if (panvk_kbase_deferred_sync() && !dev->kmod.dev->props.kmd_has_drm_syncobj &&
       vk_submit->signal_count) {
      uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT] = {0};

      for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         if (!kbase_progress_armed(queue, i))
            continue;

         targets[i] = queue->progress[i].seqno;
      }
      for (unsigned i = 0; i < vk_submit->signal_count; i++) {
         const struct vk_sync_signal *signal = &vk_submit->signals[i];

         if (panvk_native_timeline_sync(queue, signal->sync)) {
            /* the timeline signal normally rides in the wrapper the GPU
             * executes. A submission with no GPU work at all (no command
             * buffer contributed a non-empty stream, so no wrapper was built)
             * has nothing to order against, so signalling it here is exact --
             * and without this a legal "signal only" submit would never
             * advance the semaphore. */
            if (submit->native_tl_touched == 0)
               ret = vk_sync_signal(&dev->vk, signal->sync,
                                    signal->signal_value);
            continue;
         }

         if (signal->sync->type->wait_many != kbase_cpu_sync_wait_many)
            continue;
         panvk_kbase_sync_set_pending(signal->sync, queue,
                                      kbase_wait_sync_targets,
                                      kbase_pending_export, targets);
      }
      return;
   }

   if (!dev->kmod.dev->props.kmd_has_drm_syncobj) {
      /* kbase: there is no drm syncobj to transfer from.  The completion
       * object is the backend's per-queue 64-bit object, which the submission
       * tail signalled with a system-scope SYNC_ADD64, and queue->progress[0].sync
       * is bound to it.  Wait for it (bounded) and then signal whatever the
       * caller asked for -- the same split panthor does in the kernel, only
       * here the wait happens on the CPU side.
       */
      /* Every subqueue this submission touched must complete.  Waiting on VT
       * alone lets the fence report success while COMPUTE never ran.
       */
      /* W65: this wait is a MEASUREMENT, not a verdict.  We do not know yet
       * whether "the completion object has not moved" means the GPU is stuck or
       * merely slow (the W63A runs showed the same 30 cases passing or aborting
       * depending on when they ran), so the wait polls for the whole budget and
       * records when each completion object actually arrived.  Only a wait that
       * exceeds the whole budget is a lost queue; the case's maximum delay is
       * printed at process exit, i.e. one number per CTS case.
       */
      const uint64_t timeout_ms = 30000;
      const uint64_t deadline =
         os_time_get_absolute_timeout(timeout_ms * 1000000ull);
      const uint64_t submit_ord = w65_submit_seq++;
      VkResult wait_res = VK_SUCCESS;
      unsigned waited = 0, timed_out = 0;
      uint64_t value = 0;

      if (!w65_atexit_registered) {
         w65_atexit_registered = true;
         atexit(w65_print_case_latency);
      }

      struct vk_sync_wait progress_waits[PANVK_SUBQUEUE_COUNT];
      uint32_t progress_wait_count = 0;

      for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         if (!queue->progress[i].sync)
            continue;

         progress_waits[progress_wait_count++] = (struct vk_sync_wait){
            .sync = queue->progress[i].sync,
            .wait_value = queue->progress[i].seqno,
         };
         waited++;
      }

      if (progress_wait_count > 0) {
         const uint64_t t_start = os_time_get_nano();
         VkResult wr;

         /* W110: wait on the whole progress object set with one poll.  Old
          * code waited on q0, drained the context-level notification, and
          * only then registered q1/q2; a notification that covered more than
          * one queue was consumed before the later wait was registered.  The
          * backend's wait_many registers every pending object before blocking
          * and re-reads all objects after each drain.
          */
         wr = vk_sync_wait_many(&dev->vk, progress_wait_count, progress_waits,
                                VK_SYNC_WAIT_COMPLETE, deadline);

         const uint64_t arrival_ms =
            (os_time_get_nano() - t_start) / 1000000ull;

         for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
            uint64_t pv = 0;

            if (!queue->progress[i].sync)
               continue;

            if (vk_sync_get_value(&dev->vk, queue->progress[i].sync, &pv) !=
                VK_SUCCESS)
               continue;

            if (pv >= queue->progress[i].seqno) {
               w65_note_completion(submit_ord, i, arrival_ms);
            } else {
               w65_timeout_count++;
               mesa_logw("panvk: kbase completion TIMEOUT: submit=%" PRIu64
                         " subq=%u did not reach %" PRIu64 " within %" PRIu64
                         " ms (budget %" PRIu64 " ms; case max so far %" PRIu64
                         " ms) -- cases that abort() never reach the atexit line, "
                         "so this is the per-case number for them",
                         submit_ord, i, queue->progress[i].seqno, arrival_ms,
                         timeout_ms, w65_max_ms);
               timed_out++;
               if (wait_res == VK_SUCCESS)
                  wait_res = wr;
            }
         }
      }
      mesa_logi("panvk: kbase completion: waited on %u subqueue progress "
                "objects, %u not complete", waited, timed_out);

      for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         uint64_t pv = 0;

         if (!queue->progress[i].sync)
            continue;
         vk_sync_get_value(&dev->vk, queue->progress[i].sync, &pv);
         /* W52: report observed against expected.  The expected value is the
          * per-subqueue seqno the ring tail of the last submission that touched
          * this subqueue encoded into its stream; a subqueue that never ran
          * leaves it behind, and that is what a wait-idle timeout means.
          * The previous `value = MIN2(value, pv)` started from 0 and therefore
          * always reported 0 -- do not use it as evidence.
          */
         mesa_logi("panvk: subqueue %u progress = %" PRIu64
                   " (expected %" PRIu64 ", %s)", i, pv,
                   queue->progress[i].seqno,
                   pv >= queue->progress[i].seqno ? "reached" : "BEHIND");
         if (pv > value)
            value = pv;
      }

      /* Control reads, all after the GPU has had its chance to run:
       * - queue->syncobjs[i].seqno   : panvk's own per-subqueue sync object.
       * init_subqueue() sets it to 1 and the recorded CS does
       * SYNC_ADD64 [d122]+0/+16, so 2 means a GPU write *did* reach a
       * panvk BO.  (This BO lives in the cached rw pool and kbase does not
       * advertise PAN_KMOD_BO_FLAG_WB_MMAP, so it is CPU write-combine --
       * the read cannot come back as a stale cached line.)
       * - ctx->last_error (offset 12): what the recorded CS stores from the
       * sync object's error word; 0 means "no error recorded".
       */
      for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         struct panvk_subqueue *subq = &queue->subqueues[i];
         uint64_t seqno = 0;
         uint32_t last_error = 0;

         panvk_priv_mem_readback(queue->syncobjs,
                                 i * sizeof(struct panvk_cs_sync64),
                                 struct panvk_cs_sync64, so) {
            seqno = so->seqno;
         }

         panvk_priv_mem_readback(subq->context, 12, uint32_t, err) {
            last_error = *err;
         }

         mesa_logi("panvk: control read subqueue %u: syncobjs.seqno=%" PRIu64
                   " (init 1, +1 per job) ctx.last_error=%u (ctx @0x%" PRIx64 ")",
                   i, seqno, last_error, panvk_priv_mem_dev_addr(subq->context));
      }

      mesa_logi("panvk: kbase completion: progress object=%" PRIu64
                " (wait -> %d, %s), %u signal(s) to forward",
                value, (int)wait_res,
                wait_res == VK_SUCCESS ? "GPU signalled it"
                                       : "GPU did NOT signal it",
                vk_submit->signal_count);

      if (wait_res != VK_SUCCESS) {
         /* W80: what does ctx+0 really hold, next to the address panvk put
          * there?  The chunk does `LOAD_MULTIPLE r66:r67,[d122]` and uses the
          * result as the SYNC address, so ctx+0 must equal
          * syncobjs_dev + subqueue * sizeof(struct panvk_cs_sync64).  CPU-only
          * reads: no GPU instruction is added by this block.
          */
         for (unsigned j = 0; j < PANVK_SUBQUEUE_COUNT; j++) {
            const struct panvk_subqueue *sq = &queue->subqueues[j];
            const uint64_t *ctxh = panvk_priv_mem_host_addr(sq->context);
            const uint64_t expect =
               panvk_priv_mem_dev_addr(queue->syncobjs) +
               j * sizeof(struct panvk_cs_sync64);

            if (!ctxh) {
               mesa_loge("W80 ctx sq%u: no host mapping", j);
               continue;
            }
            mesa_loge("W80 ctx sq%u: ctx@0x%" PRIx64 " ctx+0=0x%016" PRIx64
                      " expected_syncobj=0x%016" PRIx64 " match=%d", j,
                      (uint64_t)panvk_priv_mem_dev_addr(sq->context),
                      (uint64_t)ctxh[0], expect, (int)(ctxh[0] == expect));
            for (unsigned w = 0; w < 16; w += 4)
               mesa_loge("W80 ctx sq%u [+%2u]: %016" PRIx64 " %016" PRIx64
                         " %016" PRIx64 " %016" PRIx64, j, w * 8,
                         (uint64_t)ctxh[w], (uint64_t)ctxh[w + 1],
                         (uint64_t)ctxh[w + 2], (uint64_t)ctxh[w + 3]);
         }
         if (panvk_kbase_dump_streams())
         panvk_w69_report_marks(queue, "at completion timeout");
            panvk_kbase_dump_streams_now(queue);
         /* Do not pretend.  The runtime marks a fence complete as soon as the
          * driver returns VK_SUCCESS from the submit, so merely not signalling
          * here still shows up as a completed fence: report the queue as lost
          * so vkWaitForFences tells the truth.
          */
         panvk_csf_lost_log(queue, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                            "kbase: GPU did not signal the completion object");
         vk_queue_set_lost(&queue->vk,
                           "kbase: GPU did not signal the completion object "
                           "(value %" PRIu64 ", waited %" PRIu64 " ms; case max "
                           "%" PRIu64 " ms)", value, timeout_ms, w65_max_ms);
         return;
      }

      for (uint32_t i = 0; i < vk_submit->signal_count; i++) {
         const struct vk_sync_signal *signal = &vk_submit->signals[i];

         vk_sync_signal(&dev->vk, signal->sync, signal->signal_value);
      }

      return;
   }

   if (submit->force_sync) {
      uint64_t point = util_bitcount(submit->signal_queue_mask);
      ret = drmSyncobjTimelineWait(dev->drm_fd, &queue->syncobj_handle,
                                   &point, 1, INT64_MAX,
                                   DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
      assert(!ret);
   }

   for (uint32_t i = 0; i < vk_submit->signal_count; i++) {
      const struct vk_sync_signal *signal = &vk_submit->signals[i];
      const struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(signal->sync);
      assert(syncobj);

      drmSyncobjTransfer(dev->drm_fd, syncobj->syncobj, signal->signal_value,
                         queue->syncobj_handle, 0, 0);
   }

   if (submit->utrace.queue_mask) {
      const struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(queue->utrace.sync);

      drmSyncobjTransfer(dev->drm_fd, syncobj->syncobj,
                         queue->utrace.next_value++, queue->syncobj_handle, 0,
                         0);

      /* process flushed events after the syncobj is set up */
      u_trace_context_process(&dev->utrace.utctx, false);
   }

   drmSyncobjReset(dev->drm_fd, &queue->syncobj_handle, 1);
}

static void
panvk_queue_submit_process_debug(const struct panvk_queue_submit *submit,
                                 const struct vk_queue_submit *vk_submit)
{
   struct panvk_gpu_queue *queue = submit->queue;
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct pandecode_context *decode_ctx = submit->dev->debug.decode_ctx;

   if (PANVK_DEBUG(TRACE)) {
      const struct pan_kmod_dev_props *props =
         &submit->phys_dev->kmod.dev->props;

      /* First we invalidate all desc buffers to make sure we see GPU updates
       * on those. */
      for (uint32_t i = 0; i < vk_submit->command_buffer_count; i++) {
         struct panvk_cmd_buffer *cmdbuf = container_of(
            vk_submit->command_buffers[i], struct panvk_cmd_buffer, vk);

         panvk_pool_invalidate_maps(&cmdbuf->desc_pool);
      }

      pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

      for (uint32_t i = 0; i < submit->qsubmit_count; i++) {
         const struct drm_panthor_queue_submit *qsubmit = &submit->qsubmits[i];
         if (!qsubmit->stream_size)
            continue;

         pandecode_user_msg(decode_ctx, "CS %d on subqueue %d binaries\n\n", i,
                            qsubmit->queue_index);
         pandecode_cs_binary(decode_ctx, qsubmit->stream_addr,
                             qsubmit->stream_size, props->gpu_id);
         pandecode_user_msg(decode_ctx, "\n");
      }

      for (uint32_t i = 0; i < ARRAY_SIZE(queue->subqueues); i++) {
         panvk_priv_mem_readback(queue->subqueues[i].context, 0,
                                 struct panvk_cs_subqueue_context, ctx) {
            size_t trace_size =
               ctx->debug.tracebuf.cs - queue->subqueues[i].tracebuf.addr.dev;

            if (trace_size) {
               assert(
                  trace_size <= queue->subqueues[i].tracebuf.size ||
                  !"OOB access on the CS tracebuf, pass a bigger PANVK_CS_TRACEBUF_SIZE");

               assert(
                  !ctx->render.desc_ringbuf.ptr ||
                  ctx->render.desc_ringbuf.pos <=
                     queue->render_desc_ringbuf.size ||
                  !"OOB access on the desc tracebuf, pass a bigger PANVK_DESC_TRACEBUF_SIZE");

               uint64_t trace = queue->subqueues[i].tracebuf.addr.dev;

               pandecode_user_msg(decode_ctx, "\nCS traces on subqueue %d\n\n",
                                  i);
               pandecode_cs_trace(decode_ctx, trace, trace_size, props->gpu_id);
               pandecode_user_msg(decode_ctx, "\n");
            }
         }
      }
   }

   if (PANVK_DEBUG(DUMP))
      pandecode_dump_mappings(decode_ctx);

   if (PANVK_DEBUG(TRACE))
      pandecode_next_frame(decode_ctx);

   /* validate last after the command streams are dumped */
   if (submit->force_sync)
      panvk_per_arch(gpu_queue_check_status)(&queue->vk);
}

/* W161 step 3: finer submit accounting, behind the same merged
 * PANVK_KBASE_TIMING switch as the backend's submit timing. */
static bool
w161_timing_enabled(void)
{
   return panvk_kbase_submit_timing();
}
/* (2d): failure classification.
 *
 * A submit that finds its queue already lost used to return DEVICE_LOST with no
 * evidence at all (vk_queue_set_lost() only records the reason; it does not
 * print it). Report the recorded reason -- message, file and line -- so every
 * DEVICE_LOST case has an attributable cause, and dump the per-subqueue
 * completion cells against the targets the driver last published, which is the
 * evidence a hung (never-completing) submission leaves behind.
 *
 * Only on the error path, so no hot-path cost; the per-process cap keeps a
 * pathological run from flooding the log.
 */
static void
panvk_classify_submit_failure(struct vk_queue *vk_queue,
                              const struct vk_queue_submit *vk_submit)
{
   static int reported;
   struct panvk_gpu_queue *queue =
      container_of(vk_queue, struct panvk_gpu_queue, vk);

   if (reported >= 8)
      return;
   reported++;

   panvk_csf_lost_log(queue, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                      "submit on an already-lost queue (recorded: %s)",
                      vk_queue->_lost.error_msg[0] ? vk_queue->_lost.error_msg
                                                   : "(no message)");
   mesa_loge("FAIL-CLASS DEVICE_LOST: queue lost (%s:%d): %s",
             vk_queue->_lost.error_file ? vk_queue->_lost.error_file : "?",
             vk_queue->_lost.error_line,
             vk_queue->_lost.error_msg[0] ? vk_queue->_lost.error_msg : "(no message)");
   mesa_loge("FAIL-CLASS STATE: waits=%u signals=%u command_buffers=%u",
             vk_submit->wait_count, vk_submit->signal_count,
             vk_submit->command_buffer_count);

   panvk_kbase_timeline_cell_dump();

   for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      const uint64_t target = queue->progress[i].seqno;
      const uint64_t value =
         kbase_progress_armed(queue, i)
            ? *(const volatile uint64_t *)queue->progress[i].host
            : 0;

      mesa_loge("FAIL-CLASS CELL: subqueue %u value=%" PRIu64
                " target=%" PRIu64 " %s", i, value, target,
                value >= target ? "reached" : "BEHIND");
   }
}

VkResult
panvk_per_arch(gpu_queue_submit)(struct vk_queue *vk_queue, struct vk_queue_submit *vk_submit)
{
   PAN_TRACE_FUNC(PAN_TRACE_VK_CSF);
   struct panvk_queue_submit_stack_storage stack_storage;
   struct panvk_queue_submit submit;
   VkResult result = VK_SUCCESS;

   /* from here on this submit's pieces are booked (see the
    * PANVK-DIAG SUBMIT line). Also books API-entry -> here as `runtime`. */
   M419_DRIVER_ENTER();
   /* Timelines: opens this submit's sequence number, which every record below
    * carries.  Emitted before the wrapper build so its records are attributed
    * to the right submit. */
   M421_TL_SUBMIT_BEGIN(vk_submit->command_buffer_count);

   if (vk_queue_is_lost(vk_queue)) {
      panvk_classify_submit_failure(vk_queue, vk_submit);
      return VK_ERROR_DEVICE_LOST;
   }

   if (vk_queue_submit_has_bind(vk_submit)) {
      struct panvk_gpu_queue *queue = container_of(vk_queue, struct panvk_gpu_queue, vk);
      return panvk_queue_vm_bind(vk_queue, vk_submit, queue->syncobj_handle);
   }

#ifdef PANVK_KBASE_DIAG
   /* frame capture: a submit is the end of the recorded frame, so the
    * capture window closes here (the dump follows one submit later). */
   panvk_per_arch(panvk_diag_notify_submit)();
#endif

   const bool timing = panvk_kbase_submit_timing();
   /* W161 step 3: finer submit accounting, behind the merged PANVK_KBASE_TIMING
    * switch so every earlier round's log stays byte-identical. */
   const bool w161t = w161_timing_enabled();
   const uint64_t t_entry = (timing || w161t) ? os_time_get_nano() : 0;

   if (w161t) {
      struct panvk_gpu_queue *q =
         container_of(vk_queue, struct panvk_gpu_queue, vk);
      q->w161_slot_waits = 0;
      q->w161_slot_wait_ns = 0;
      /* start a fresh sub-segment ledger for this submission. */
      memset(&w161_sub, 0, sizeof(w161_sub));
   }


   panvk_queue_submit_init(&submit, vk_queue);
   panvk_queue_submit_init_storage(&submit, vk_submit, &stack_storage);
   panvk_queue_submit_init_utrace(&submit, vk_submit);
   panvk_queue_submit_init_req_resource(&submit);
   panvk_queue_submit_init_waits(&submit, vk_submit);
   const uint64_t t_pre = (timing || w161t) ? os_time_get_nano() : 0;
   const uint64_t m419_wrap0 = M419_NOW();
   M421_TL(PANVK_M421_TL_WRAP_BEGIN, (uint64_t)m419_wrap0, 0, 0);
   panvk_queue_submit_init_cmdbufs(&submit, vk_submit);
   {
      /* The wrapper slot guard wait happens inside init_cmdbufs and is booked as
       * its own piece, so take it out of the wrapper piece. */
      const uint64_t wrap_ns = M419_NOW() - m419_wrap0;
      const uint64_t slot_ns = M419_TAKE_SLOT_NS();

      M419_SEG(PANVK_M419_SEG_WRAP, wrap_ns > slot_ns ? wrap_ns - slot_ns : 0);
      M421_TL(PANVK_M421_TL_WRAP_END, (uint64_t)M419_NOW(), wrap_ns, (uint32_t)slot_ns);
   }
   const uint64_t t_init = timing ? os_time_get_nano() : 0;
   const uint64_t t_gen = w161t ? os_time_get_nano() : 0;

   if (submit.qsubmit_count) {
      struct panvk_gpu_queue *queue =
         container_of(vk_queue, struct panvk_gpu_queue, vk);

      result = ensure_tiler_heap(queue);
      if (result != VK_SUCCESS)
         goto out;
   }
   const uint64_t t_heap = w161t ? os_time_get_nano() : 0;

   panvk_queue_submit_init_signals(&submit, vk_submit);
   const uint64_t t_signals = timing ? os_time_get_nano() : 0;


   const uint64_t m419_ring0 = M419_NOW();
   M421_TL(PANVK_M421_TL_RING_BEGIN, (uint64_t)m419_ring0, 0, 0);
   result = panvk_queue_submit_ioctl(&submit, vk_submit);
   {
      /* The semaphore wait is measured inside panvk_queue_submit_ioctl() and is
       * booked as its own piece, so it must come out of the ring piece or the
       * two would overlap and the sum would exceed the call. */
      const uint64_t ring_ns = M419_NOW() - m419_ring0;
      const uint64_t wait_ns = M419_TAKE_WAIT_NS();

      M419_SEG(PANVK_M419_SEG_RING, ring_ns > wait_ns ? ring_ns - wait_ns : 0);
      M421_TL(PANVK_M421_TL_RING_END, (uint64_t)M419_NOW(), ring_ns, (uint32_t)(result == VK_SUCCESS));
   }
   /* Timelines: the ring is written and KICKed, so the doorbell instant every
    * wrapper of this submit is measured against is now (self-proof). */
   M421_TRACK_KICK();
   if (result != VK_SUCCESS)
      goto out;
   const uint64_t t_ioctl = timing ? os_time_get_nano() : 0;

   /* W165 step 2: everything up to here was published (ring written, CS_INSERT
    * advanced, KICKed), so these targets are the ones the GPU must reach. */
   {
      struct panvk_gpu_queue *w165q =
         container_of(vk_queue, struct panvk_gpu_queue, vk);

      for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++)
         w165q->published_target[i] = w165q->progress[i].seqno;

   }

   /* The command-buffer registry the quarantine arm needs: register every
    * command buffer of this submission with the targets it just wrote.
    * Inert unless PANVK_KBASE_CMD_QUARANTINE=1 (the callee returns at once),
    * so the default path is unchanged. */
   if (panvk_kbase_w173_quarantine_on()) {
      struct panvk_gpu_queue *q =
         container_of(vk_queue, struct panvk_gpu_queue, vk);
      const volatile uint64_t *cells[PANVK_SUBQUEUE_COUNT];
      uint64_t targets[PANVK_SUBQUEUE_COUNT];

      for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         cells[i] = kbase_progress_armed(q, i)
                       ? (const volatile uint64_t *)q->progress[i].host
                       : NULL;
         targets[i] = q->progress[i].seqno;
      }

      for (uint32_t i = 0; i < vk_submit->command_buffer_count; i++) {
         struct panvk_cmd_buffer *cb = container_of(
            vk_submit->command_buffers[i], struct panvk_cmd_buffer, vk);

         panvk_kbase_w172_note_submit(&cb->vk, cb->vk.pool, cells, targets,
                                      PANVK_SUBQUEUE_COUNT);
      }
   }
   /* W173 arm Q: return any quarantined chunks whose target the GPU passed. */
   panvk_per_arch(kbase_w173_quarantine_drain)();

   const uint64_t m419_sig0 = M419_NOW();
   M421_TL(PANVK_M421_TL_SIGNAL_BEGIN, (uint64_t)m419_sig0, 0, 0);
   /* Timelines: which sync objects this submit publishes, so an application
    * wait observed later can be traced back to the submit that satisfies it. */
   for (uint32_t i = 0; i < vk_submit->signal_count; i++)
      M421_TL_SIGNAL_OBJ(vk_submit->signals[i].sync,
                         vk_submit->signals[i].signal_value);
   panvk_queue_submit_process_signals(&submit, vk_submit);
   M419_SEG_FROM(PANVK_M419_SEG_SIGNAL, m419_sig0);
   M421_TL(PANVK_M421_TL_SIGNAL_END, (uint64_t)M419_NOW(), 0, 0);
   const uint64_t t_psig = timing ? os_time_get_nano() : 0;

   panvk_queue_submit_process_debug(&submit, vk_submit);

   if (timing) {
      const uint64_t t_end = os_time_get_nano();

      fprintf(stderr, "PANVK_KBASE SUBMIT TIMING: driver_submit init_incl_heap=%"
              PRIu64 " us init_signals=%" PRIu64 " us ioctl=%" PRIu64
              " us process_signals=%" PRIu64 " us signal_debug=%" PRIu64
              " us driver_total=%" PRIu64 " us\n",
              (t_init - t_entry) / 1000, (t_signals - t_init) / 1000,
              (t_ioctl - t_signals) / 1000, (t_psig - t_ioctl) / 1000,
              (t_end - t_psig) / 1000, (t_end - t_entry) / 1000);
   }

   /* W161 step 3: one line per driver submit whose named pieces tile
    * [t_entry, t_end] exactly.  Bracket it with the runtime's
    * vkQueueSubmit line (W161 APP_SUBMIT) to get the API-call view.
    */
   if (w161t) {
      const uint64_t t_end = os_time_get_nano();

      static unsigned w161_submit_n;
      const uint64_t pre = t_pre - t_entry;
      const uint64_t gen = t_gen - t_pre;
      const uint64_t heap = t_heap - t_gen;
      const uint64_t sig = t_signals - t_heap;
      const uint64_t be = t_ioctl - t_signals;
      const uint64_t psig = t_psig - t_ioctl;
      const uint64_t sdbg = t_end - t_psig;

      /* sub-segments of the gen window plus the unaccounted rest.
       * s2 is the existing wrapper-slot guard, s1 the query_flush_id ioctls,
       * s3/s4/s5 the wrapper pieces. resid can go slightly negative because
       * the marks are taken from independent clock reads. */
      struct panvk_gpu_queue *w161q =
         container_of(vk_queue, struct panvk_gpu_queue, vk);
      const uint64_t s1 = w161_sub.s1_ns;
      const uint64_t s2 = w161q->w161_slot_wait_ns;
      const uint64_t s3 = w161_sub.s3_ns;
      const uint64_t s4 = w161_sub.s4_ns;
      const uint64_t s5 = w161_sub.s5_ns;
      const int64_t resid = (int64_t)gen - (int64_t)(s1 + s2 + s3 + s4 + s5);

      fprintf(stderr, "PANVK_KBASE W161 SUBMIT: #%u pre=%" PRIu64
              " gen=%" PRIu64 " heap=%" PRIu64 " signals=%" PRIu64
              " be=%" PRIu64,
              w161_submit_n++, pre / 1000, gen / 1000, heap / 1000,
              sig / 1000, be / 1000);
      fprintf(stderr, " psig=%" PRIu64 " sdbg=%" PRIu64
              " slot_guard_n=%u slot_guard=%" PRIu64
              " s1=%" PRIu64 " s1_n=%u s1_max=%" PRIu64
              " s2=%" PRIu64 " s3=%" PRIu64 " s4=%" PRIu64 " s5=%" PRIu64
              " s_fini=%" PRIu64 " resid=%" PRId64 " gen=%" PRIu64
              " total=%" PRIu64 " named=%" PRIu64 "\n",
              psig / 1000, sdbg / 1000,
              w161q->w161_slot_waits, w161q->w161_slot_wait_ns / 1000,
              s1 / 1000, w161_sub.s1_n, w161_sub.s1_max_ns / 1000,
              s2 / 1000, s3 / 1000, s4 / 1000, s5 / 1000,
              w161_sub.fini_ns / 1000, resid / 1000, gen / 1000,
              (t_end - t_entry) / 1000,
              (pre + gen + heap + sig + be + psig + sdbg) / 1000);
   }

out:
   M421_TL(PANVK_M421_TL_SUBMIT_EXIT, (uint64_t)(uintptr_t)vk_submit,
          (uint64_t)(int64_t)result, 0);
   panvk_queue_submit_cleanup_storage(&submit, &stack_storage);
   return result;
}

static enum drm_panthor_group_priority
get_panthor_group_priority(const VkDeviceQueueCreateInfo *create_info)
{
   const VkDeviceQueueGlobalPriorityCreateInfoKHR *priority_info =
      vk_find_struct_const(create_info->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR);
   const VkQueueGlobalPriorityKHR priority =
      priority_info ? priority_info->globalPriority
                    : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;

   switch (priority) {
   case VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR:
      return PANTHOR_GROUP_PRIORITY_LOW;
   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR:
      return PANTHOR_GROUP_PRIORITY_MEDIUM;
   case VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR:
      return PANTHOR_GROUP_PRIORITY_HIGH;
   case VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR:
      return PANTHOR_GROUP_PRIORITY_REALTIME;
   default:
      UNREACHABLE("Invalid global priority");
   }
}

/* kbase fallback for the queue's internal submission sync object.  panthor
 * gets this from drmSyncobjCreate(); kbase's /dev/mali0 is not a DRM device, so
 * the object is a CSF 64-bit sync object (16 bytes: a 64-bit value at 0x00 and
 * a 64-bit error/rollback word at 0x08, see BASEP_EVENT64_*) that both the GPU
 * (SYNC_ADD64/SYNC_WAIT64) and the CPU can reach.
 *
 * The initial value is 0.  The submit path is what defines the protocol
 * (how many adds one submission performs and what value the CPU waits for);
 * nothing writes to it yet, so no value would be more than a guess.
 */
static VkResult
init_internal_sync(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   struct panvk_pool_alloc_info alloc_info = {
      .size = sizeof(struct panvk_cs_sync64),
      .alignment = 64,
   };

   queue->internal_sync = panvk_pool_alloc_mem(&dev->mempools.rw, alloc_info);
   if (!panvk_priv_mem_check_alloc(queue->internal_sync))
      return panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to allocate the queue's CSF 64-bit sync object");

   panvk_priv_mem_write(queue->internal_sync, 0, struct panvk_cs_sync64, sync) {
      *sync = (struct panvk_cs_sync64){ .seqno = 0 };
   }

   mesa_logi("panvk: queue internal sync object at 0x%" PRIx64
             " (CSF 64-bit, kbase)",
             panvk_priv_mem_dev_addr(queue->internal_sync));

   return VK_SUCCESS;
}

static void
finish_internal_sync(struct panvk_gpu_queue *queue)
{
   if (!panvk_priv_mem_check_alloc(queue->internal_sync))
      return;

   panvk_pool_free_mem(&queue->internal_sync);
}

VkResult
panvk_per_arch(create_gpu_queue)(struct panvk_device *dev,
                                 const VkDeviceQueueCreateInfo *create_info,
                                 uint32_t queue_idx,
                                 struct vk_queue **out_queue)
{
   struct panvk_gpu_queue *queue = vk_zalloc(&dev->vk.alloc, sizeof(*queue), 8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!queue)
      return panvk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      vk_queue_init(&queue->vk, &dev->vk, create_info, queue_idx);
   if (result != VK_SUCCESS)
      goto err_free_queue;

   if (dev->kmod.dev->props.kmd_has_drm_syncobj) {
      int ret = drmSyncobjCreate(dev->drm_fd, 0, &queue->syncobj_handle);
      if (ret) {
         result = panvk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                               "Failed to create our internal sync object");
         goto err_finish_queue;
      }
   } else {
      result = init_internal_sync(queue);
      if (result != VK_SUCCESS)
         goto err_finish_queue;
   }

   result = init_tiler(queue);
   if (result != VK_SUCCESS)
      goto err_destroy_syncobj;

   const VkDeviceQueueShaderCoreControlCreateInfoARM *core_ctrl =
      vk_find_struct_const(create_info->pNext,
                           DEVICE_QUEUE_SHADER_CORE_CONTROL_CREATE_INFO_ARM);

   result = create_group(queue, get_panthor_group_priority(create_info),
                         core_ctrl ? core_ctrl->shaderCoreCount : 0);
   if (result != VK_SUCCESS)
      goto err_cleanup_tiler;

   if (!dev->kmod.dev->props.kmd_has_drm_syncobj) {
      /* kbase: the completion object is the backend's per-queue 64-bit object,
       * the same one the submit path's tail SYNC_ADD64 (system scope) targets.
       * Bind a vk_sync to it so the CPU side observes what the GPU wrote.
       */
      const struct panvk_physical_device *phys_dev =
         to_panvk_physical_device(dev->vk.physical);

      for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         if (pan_kmod_group_queue_sync(dev->kmod.dev, queue->group_handle, i,
                                       &queue->progress[i].gpu,
                                       &queue->progress[i].host)) {
            result = panvk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                                  "No backend sync object for subqueue %u", i);
            goto err_destroy_group;
         }

         /* W154: with the decoupled submit this stays a bare seqno cell.  The
          * device's primary type is the binary kbase_cpu_sync that applications
          * see; wrapping an internal object in a TIMELINE instance of it is
          * both wrong (it aborted in vk_sync_init) and unnecessary, because the
          * CPU can read the cell the GPU writes directly -- the same shape
          * funnymdzz's backend uses.
          */
         if (panvk_kbase_deferred_sync()) {
            mesa_logi("panvk: subqueue %u progress object @0x%" PRIx64
                      " (bare cell, no vk_sync)",
                      i, queue->progress[i].gpu);
            continue;
         }

         result = vk_sync_create(&dev->vk, phys_dev->sync_types[0],
                                 VK_SYNC_IS_TIMELINE, 0,
                                 &queue->progress[i].sync);
         if (result != VK_SUCCESS)
            goto err_destroy_group;

         panvk_kbase_sync_bind(queue->progress[i].sync,
                               queue->progress[i].host);

         uint64_t pv = 0;
         vk_sync_get_value(&dev->vk, queue->progress[i].sync, &pv);
         mesa_logi("panvk: subqueue %u progress object @0x%" PRIx64
                   " (backend-owned, %u per group); vk_sync reads %" PRIu64,
                   i, queue->progress[i].gpu, PANVK_SUBQUEUE_COUNT, pv);
      }
   }

   result = init_queue(queue);
   if (result != VK_SUCCESS)
      goto err_destroy_progress;

#ifdef PANVK_KBASE_DIAG
   panvk_kbase_diag_queue_register(queue);
#endif

   queue->vk.driver_submit = panvk_per_arch(gpu_queue_submit);
   *out_queue = &queue->vk;
   return VK_SUCCESS;

err_destroy_progress:
   for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      if (queue->progress[i].sync)
         vk_sync_destroy(&dev->vk, queue->progress[i].sync);
   }

err_destroy_group:
   destroy_group(queue);

err_cleanup_tiler:
   cleanup_tiler(queue);

err_destroy_syncobj:
   if (dev->kmod.dev->props.kmd_has_drm_syncobj)
      drmSyncobjDestroy(dev->drm_fd, queue->syncobj_handle);
   else
      finish_internal_sync(queue);

err_finish_queue:
   vk_queue_finish(&queue->vk);

err_free_queue:
   vk_free(&dev->vk.alloc, queue);
   return result;
}

void
panvk_per_arch(destroy_gpu_queue)(struct vk_queue *vk_queue)
{
   struct panvk_gpu_queue *queue = container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   cleanup_queue(queue);
   for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      if (queue->progress[i].sync)
         vk_sync_destroy(&dev->vk, queue->progress[i].sync);
   }
   destroy_group(queue);
   cleanup_tiler(queue);
   if (dev->kmod.dev->props.kmd_has_drm_syncobj)
      drmSyncobjDestroy(dev->drm_fd, queue->syncobj_handle);
   else
      finish_internal_sync(queue);
   vk_queue_finish(&queue->vk);
   vk_free(&dev->vk.alloc, queue);
}

VkResult
panvk_per_arch(gpu_queue_check_status)(struct vk_queue *vk_queue)
{
   struct panvk_gpu_queue *queue = container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   uint32_t group_state = 0;
   struct pan_kmod_group_error group_error;

   /* check for CS error and treat it as device lost */
   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      panvk_priv_mem_readback(queue->subqueues[i].context, 0,
                              struct panvk_cs_subqueue_context, subq_ctx) {
         if (subq_ctx->last_error != 0) {
            /* Check printf buffer one more time before exiting */
            u_printf_with_ctx(stdout, &dev->printf.ctx);

            panvk_csf_lost_log(queue, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                               "CS_FAULT: subqueue %u last_error=0x%x", i,
                               subq_ctx->last_error);
            return vk_queue_set_lost(&queue->vk, "CS_FAULT");
         }
      }
   }

   int ret = pan_kmod_group_get_state(dev->kmod.dev, queue->group_handle,
                                      &group_state, &group_error);
   /* keep the last answer so a later loss report can quote it. */
   g_m403_group_state.valid = true;
   g_m403_group_state.ret = ret;
   g_m403_group_state.state = group_state;
   g_m403_group_state.fault_type = (uint32_t)group_error.type;
   g_m403_group_state.fault_queue = group_error.queue_index;
   g_m403_group_state.fault_status = group_error.status;
   g_m403_group_state.fault_sideband = group_error.sideband;
   g_m403_group_state.when_ns = os_time_get_nano();
   if (!ret && !group_state)
      return VK_SUCCESS;

   /* Check printf buffer one more time before exiting */
   u_printf_with_ctx(stdout, &dev->printf.ctx);

   if (group_error.type != PAN_KMOD_GROUP_ERROR_NONE) {
      panvk_csf_lost_log(queue, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                         "group state: err=%d, state=0x%x, fault type=%u "
                         "queue=%u status=0x%08x sideband=0x%016" PRIx64,
                         ret, group_state, group_error.type,
                         group_error.queue_index, group_error.status,
                         group_error.sideband);
      vk_queue_set_lost(&queue->vk,
                        "group state: err=%d, state=0x%x, fault type=%u "
                        "queue=%u status=0x%08x sideband=0x%016" PRIx64,
                        ret, group_state, group_error.type,
                        group_error.queue_index, group_error.status,
                        group_error.sideband);
   } else {
      panvk_csf_lost_log(queue, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                         "group state: err=%d, state=0x%x", ret, group_state);
      vk_queue_set_lost(&queue->vk, "group state: err=%d, state=0x%x", ret,
                        group_state);
   }

   return VK_ERROR_DEVICE_LOST;
}
