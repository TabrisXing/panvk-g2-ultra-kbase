/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_QUEUE_H
#define PANVK_QUEUE_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include "genxml/gen_macros.h"

#include <stdint.h>

#include "panvk_device.h"

#include "vk_queue.h"

/* W153: wrapper slots per subqueue (also used by the slot-reuse guard below) */
#define PANVK_KBASE_WRAPPER_SLOTS 16

enum panvk_subqueue_id {
   PANVK_SUBQUEUE_VERTEX_TILER = 0,
   PANVK_SUBQUEUE_FRAGMENT,
   PANVK_SUBQUEUE_COMPUTE,
   PANVK_SUBQUEUE_COUNT,
};

struct panvk_tiler_heap {
   uint32_t chunk_size;
   struct panvk_priv_mem desc;
   struct panvk_priv_mem oom_fbd;
   struct {
      uint32_t handle;
      uint64_t dev_addr;
   } context;

   /* True once the KMD has actually created the heap.  panthor creates it in
    * init_tiler(); kbase defers it to the first fragment submission (see
    * ensure_tiler_heap()), and its tiler-heap ioctl currently fails on the
    * reference device, so "not created" is a state code has to handle.
    */
   bool created;
};

struct panvk_subqueue {
   struct panvk_priv_mem context;
   uint32_t *reg_file;

   /* Memory to save/restore CS registers in functions/exception handlers.
    * Because registers are dumped to a fixed address rather than a moving
    * stack pointer, nested function/exception handler calls are not supported.
    */
   struct panvk_priv_mem regs_save;

   /* W44 diagnostic: one 32-byte slot this CS overwrites with the last barrier
    * wait it entered (three u64: packed id/i/j/rel/phase, the wait's target
    * value and the hardware PROGRESS_SEQNO[j] the ALU read).  Written only when
    * PANVK_KBASE_W44=1; the device address is handed to the CS through
    * panvk_cs_subqueue_context::w44_dump.
    */
   struct panvk_priv_mem w44_slot;

   struct {
      /* Mask of resources requested by this subqueue. */
      uint32_t mask;
      /* Address and size of the linear buffer containing REQ_RESOURCE. */
      uint32_t cs_buffer_size;
      uint64_t cs_buffer_addr;
      /* Allocation */
      struct panvk_priv_mem buf;
   } req_resource;

   struct {
      struct pan_kmod_bo *bo;
      uint64_t size;
      struct {
         uint64_t dev;
         void *host;
      } addr;
   } tracebuf;

   /* kbase only: scratch BO holding the CALL that starts this subqueue's
    * recorded command stream.  panthor's kernel writes that CALL itself when a
    * group is submitted; on kbase the backend owns the ring buffer and only
    * copies what it is given, so the UMD has to produce it.  Reused across
    * submissions -- it is written and read back within one submit.
    */
   struct panvk_priv_mem call_buf;

   /* how many wrapper slots call_buf currently holds. Starts at
    * PANVK_KBASE_WRAPPER_SLOTS and is grown (by re-allocating call_buf from the
    * same pool) when one submission needs more distinct slots than that -- see
    * kbase_wrapper_slots_ensure(). */
   uint32_t call_buf_slots;

   /* W67: monotonically increasing id for every wrapper this queue generates.
    * The kbase backend logs the same number ("submit_id") when it copies the
    * stream into the ring, so generation and copy can be paired even when
    * several submissions are in flight.
    */
   uint32_t wrapper_seq;
};

struct panvk_desc_ringbuf {
   struct panvk_priv_mem syncobj;
   struct pan_kmod_bo *bo;
   uint64_t size;
   /* W159: non-zero when addr.dev is a MEM_ALIAS region packing the BO this
    * many times (kbase), instead of a plain single mapping. */
   uint32_t alias_nents;
   struct {
      uint64_t dev;
      void *host;
   } addr;
};

struct panvk_gpu_queue {
   struct vk_queue vk;

   uint32_t group_handle;
   uint32_t syncobj_handle;

   /* kbase has no DRM syncobj (dev->kmod.dev->props.kmd_has_drm_syncobj is
    * false), so the queue's internal submission sync object is a 64-bit CSF
    * sync object we allocate and own.  Its device address is what the submit
    * path will point SYNC_ADD64/SYNC_WAIT64 at; syncobj_handle stays unused.
    */
   struct panvk_priv_mem internal_sync;

   /* kbase: the queue's completion object lives in a BO the *backend* owns,
    * and the submit path appends a system-scope SYNC_ADD64 against it after
    * the CALL.  progress_sync is a kbase vk_sync bound to that object, so
    * vk_sync_get_value()/vk_sync_wait() observe what the GPU wrote.
    */
   /* One completion object PER SUBQUEUE.  A single submission spans several
    * subqueues (VT, FRAG, COMPUTE) and the fence must observe all of them; with
    * only PANVK_SUBQUEUE_VERTEX_TILER here the fence could report success while
    * another subqueue had not run at all.
    */
   struct {
      uint64_t gpu;
      void *host;
      struct vk_sync *sync;

      /* Value the *next* submission of this subqueue will write, and the value
       * its completion is waited on.  It has to grow: a completion object that
       * is always SET to 1 can only say "signalled at least once", so every
       * fence after the first one is satisfied immediately and the GPU is still
       * reading command-buffer memory the CPU already recycled (W34 A/B).
       */
      uint64_t seqno;
   } progress[PANVK_SUBQUEUE_COUNT];

   /* W153: wrapper-slot reuse guard for the decoupled submit. Slot `s` of
    * subqueue j recorded which completion seqno the wrapper that last used it
    * will write; before reusing that slot the CPU must see that seqno.
    *
    * [subqueue][slot] is now a growable row-major array of
    * `kbase_slot_count` slots instead of a fixed PANVK_KBASE_WRAPPER_SLOTS --
    * one submission may legitimately carry more command buffers than there are
    * slots (dEQP-VK.api.command_buffers.trim_command_pool submits 100 in one
    * go), and a slot must never be handed out twice inside one submission
    * because the KMD copies every stream into the ring within one
    * group_submit ioctl. Use kbase_slot_seqno_at().
    */
   uint64_t *kbase_slot_seqno;
   uint32_t kbase_slot_count;
   uint32_t kbase_wrapper_slot_next;

   /* slots already handed out for the submission currently being built,
    * per subqueue; cleared by kbase_wrapper_slot_submit_begin(). One byte per
    * (subqueue, slot), grown together with kbase_slot_seqno. */
   uint8_t *kbase_slot_used;
   uint64_t kbase_slot_grows;

   /* W161 step 3: what the wrapper-slot reuse guard cost in the last
    * submission (PANVK_KBASE_TIMING=1; the older PANVK_KBASE_W161_TIMING /
    * PANVK_KBASE_SUBMIT_TIMING names are still accepted). */
   unsigned w161_slot_waits;
   uint64_t w161_slot_wait_ns;

   /* W165 step 2: per subqueue, the target of the last submission that was
    * actually published (ring written + CS_INSERT advanced + KICKed).  The
    * W164 metric compared against the target being built, not this one. */
   uint64_t published_target[PANVK_SUBQUEUE_COUNT];

   /* W165 step 3: the wrapper stream this submit published per subqueue (for
    * the address-provenance trace). */
   uint64_t w165_stream_va[PANVK_SUBQUEUE_COUNT];
   uint64_t w165_stream_size[PANVK_SUBQUEUE_COUNT];

   /* W38: last submitted chunk per subqueue (host/VA/size) so a completion
    * timeout can dump exactly what the GPU was executing.  Enabled by
    * PANVK_KBASE_DUMP_STREAMS=1.
    */
   struct {
      const void *host;
      uint64_t va;
      uint32_t size;
      uint64_t root_offset;   /* root chunk inside that buffer */
   } dbg_chunk[PANVK_SUBQUEUE_COUNT];

   struct panvk_tiler_heap tiler_heap;
   struct panvk_desc_ringbuf render_desc_ringbuf;
   struct panvk_priv_mem syncobjs;

   /* W44 diagnostic, part (B): CPU-side model of the hardware PROGRESS_SEQNO
    * registers.  model[j] is the number of barrier signals this queue has
    * *submitted* for subqueue j, i.e. exactly what the chunk stream added to
    * PROGRESS_SEQNO[j] through flush_sync_points().  hist[] keeps the last
    * submissions' (stamp, model) pairs so a stuck wait can be bracketed by
    * submission.  See docs/kbase-submit-sync-design.md section 11.5.
    */
   struct {
      uint64_t model[PANVK_SUBQUEUE_COUNT];
      struct {
         uint64_t stamp[PANVK_SUBQUEUE_COUNT];
         uint64_t model[PANVK_SUBQUEUE_COUNT];
      } hist[16];
      unsigned hist_count;
   } w44;

   struct {
      struct vk_sync *sync;
      uint64_t next_value;
   } utrace;

   struct panvk_subqueue subqueues[PANVK_SUBQUEUE_COUNT];
};

VK_DEFINE_HANDLE_CASTS(panvk_gpu_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

VkResult panvk_per_arch(create_gpu_queue)(
   struct panvk_device *dev, const VkDeviceQueueCreateInfo *create_info,
   uint32_t queue_idx, struct vk_queue **out_queue);
void panvk_per_arch(destroy_gpu_queue)(struct vk_queue *vk_queue);
VkResult panvk_per_arch(gpu_queue_submit)(struct vk_queue *vk_queue,
                                          struct vk_queue_submit *vk_submit);
VkResult panvk_per_arch(gpu_queue_check_status)(struct vk_queue *vk_queue);

#endif
