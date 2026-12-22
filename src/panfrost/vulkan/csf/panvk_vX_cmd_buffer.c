/*
 * Copyright © 2021 Collabora Ltd.
 * Copyright © 2026 Arm Ltd.
 *
 * Derived from tu_cmd_buffer.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <sys/stat.h>
#include "drm-uapi/panthor_drm.h"

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_pool.h"
#include "panvk_cmd_push_constant.h"
#include "panvk_cmd_ts.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_instance.h"
#include "panvk_instr.h"
#include "panvk_meta.h"
#include "panvk_physical_device.h"
#include "panvk_priv_bo.h"
#include "panvk_tracepoints.h"
#include "panvk_utrace.h"

#include "pan_desc.h"
#include "pan_encoder.h"
#include "pan_props.h"
#include "pan_samples.h"

#include "util/bitscan.h"
#include "util/os_time.h"
#include "vk_descriptor_update_template.h"
#include "vk_format.h"
#include "vk_synchronization.h"

/* PANVK_KBASE_DUMP_STREAMS is read once per command buffer, and on
 * Android every debug_get_bool_option() is a property-area walk plus an
 * "Access denied finding property" log write (os_get_android_option() ->
 * __system_property_get(); the full chain is in csf/panvk_vX_gpu_queue.c).
 * vkEndCommandBuffer() runs once per recorded frame, so the switch is cached
 * here exactly like the submit path caches its own copy. The counters are the
 * PANVK_KBASE_OPTION_CENSUS=1 instrumentation that proves "one read per
 * process": they print only when the option is really read.
 */
static bool
panvk_kbase_dump_streams(void)
{
   static int v = -1;
   static unsigned calls, reads;

   calls++;
   if (v < 0) {
      v = debug_get_bool_option("PANVK_KBASE_DUMP_STREAMS", false) ? 1 : 0;
      if (false) /* PANVK_KBASE_OPTION_CENSUS is deleted */
         fprintf(stderr, "M317 OPTIONCENSUS name=PANVK_KBASE_DUMP_STREAMS read=%u calls=%u value=%d\n",
                 ++reads, calls, v);
   }
   return v > 0;
}

static void
emit_tls(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);
   unsigned core_id_range = pan_query_core_id_range(&phys_dev->kmod.dev->props);

   if (cmdbuf->state.tls.info.tls.size) {
      unsigned thread_tls_alloc =
         pan_query_thread_tls_alloc(&phys_dev->kmod.dev->props);
      unsigned size = pan_get_total_stack_size(cmdbuf->state.tls.info.tls.size,
                                               thread_tls_alloc, core_id_range);

#ifdef PANVK_KBASE_DIAG
      /* attribute the TLS growth (5 s line reports tls_bo_max /
       * tls_per_thread). */
      panvk_kbase_diag_tls_note(size, cmdbuf->state.tls.info.tls.size);
#endif
      cmdbuf->state.tls.info.tls.ptr =
         panvk_cmd_alloc_dev_mem(cmdbuf, tls, size, 4096).gpu;
   }

   assert(!cmdbuf->state.tls.info.wls.size);

   if (cmdbuf->state.tls.desc.cpu) {
      GENX(pan_emit_tls)(&cmdbuf->state.tls.info, cmdbuf->state.tls.desc.cpu);
   }
}

/**
 * Write all sync point updates to seqno registers and reset the relative sync
 * points to 0.
 */
static void
flush_sync_points(struct panvk_cmd_buffer *cmdbuf)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->state.cs); i++) {
      struct cs_builder *b = panvk_get_cs_builder(cmdbuf, i);

      if (!cs_is_valid(b)) {
         vk_command_buffer_set_error(&cmdbuf->vk,
                                     VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }

      cs_update_progress_seqno(b) {
         for (uint32_t j = 0; j < PANVK_SUBQUEUE_COUNT; j++) {
            uint32_t rel_sync_point = cmdbuf->state.cs[j].relative_sync_point;

            if (!rel_sync_point)
               continue;

            cs_add_imm64(b, cs_progress_seqno_reg(b, j),
                         cs_progress_seqno_reg(b, j), rel_sync_point);
         }
      }
   }

   for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->state.cs); i++)
      cmdbuf->state.cs[i].relative_sync_point = 0;
}

static void
finish_cs(struct panvk_cmd_buffer *cmdbuf, uint32_t subqueue)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct cs_builder *b = panvk_get_cs_builder(cmdbuf, subqueue);

#if PAN_ARCH >= 11
   /* R-a: the shared-scoreboard semaphores are a separate bank.  A counter
    * left non-zero by a pass whose fragment job never ran must not park the
    * command buffer tail. */
   cs_wait_slots(b, dev->csf.sb.all_mask & ~PANVK_SHARED_SB_MASK);
#else
   cs_wait_slots(b, dev->csf.sb.all_mask);
#endif

   /* save CS error if non-zero */
   if (cmdbuf->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      struct cs_index sync_addr = cs_scratch_reg64(b, 0);
      struct cs_index error = cs_scratch_reg32(b, 2);

      cs_load64_to(b, sync_addr, cs_subqueue_ctx_reg(b),
                   offsetof(struct panvk_cs_subqueue_context, syncobjs));
                   /* W49: the load above is asynchronous; consume it only after
                    * the LS scoreboard has retired (see W46 audit). */
                   cs_wait_slots(b, BITFIELD_BIT(b->conf.ls_sb_slot));
      cs_load32_to(b, error, sync_addr,
                   sizeof(struct panvk_cs_sync64) * subqueue +
                      offsetof(struct panvk_cs_sync64, error));
      cs_flush_loads(b);

      cs_if(b, MALI_CS_CONDITION_NEQUAL, error) {
         cs_store32(b, error, cs_subqueue_ctx_reg(b),
                    offsetof(struct panvk_cs_subqueue_context, last_error));
         cs_flush_stores(b);
      }
   }

   /* We need a clean because descriptor/CS memory can be returned to the
    * command pool where they get recycled. If we don't clean dirty cache lines,
    * those cache lines might get evicted asynchronously and their content
    * pushed back to main memory after the CPU has written new stuff there.
    *
    * an invalidation this subqueue still owes the reader rides along
    * with that clean instead of costing an extra FLUSH_CACHES -- the clean is
    * unconditional, and the flags do not cross command buffers, so whatever is
    * left over here must be folded into this last flush.
    */
   const bool dirty = cmdbuf->state.cache_dirty & BITFIELD_BIT(subqueue);
   const enum mali_cs_other_flush_mode other_mode =
      dirty ? MALI_CS_OTHER_FLUSH_MODE_INVALIDATE : MALI_CS_OTHER_FLUSH_MODE_NONE;
   struct cs_index flush_id = cs_scratch_reg32(b, 0);

   panvk_per_arch(panvk_instr_begin_work)(subqueue, cmdbuf,
                                          PANVK_INSTR_WORK_TYPE_FLUSH_CACHE);
   cs_move32_to(b, flush_id, 0);
   cs_flush_caches(b, MALI_CS_FLUSH_MODE_CLEAN, MALI_CS_FLUSH_MODE_CLEAN,
                   other_mode, flush_id,
                   cs_defer(SB_IMM_MASK, SB_ID(IMM_FLUSH)));
   cs_wait_slot(b, SB_ID(IMM_FLUSH));
   struct panvk_instr_end_args instr_info_flush = {
      .flush_cache = {
         .l2 = MALI_CS_FLUSH_MODE_CLEAN,
         .lsc = MALI_CS_FLUSH_MODE_CLEAN,
         .other = other_mode,
      }};
   panvk_per_arch(panvk_instr_end_work)(
      subqueue, cmdbuf, PANVK_INSTR_WORK_TYPE_FLUSH_CACHE, &instr_info_flush);

   /* If this is a secondary command buffer, we don't poison the reg file to
    * preserve the render pass context. We also don't poison the reg file if the
    * last render pass was suspended. In practice we could preserve only the
    * registers that matter, but this is a debug feature so let's keep things
    * simple with this all-or-nothing approach. */
   if (PANVK_DEBUG(CS) &&
       cmdbuf->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
       !cmdbuf->state.gfx.render.suspended) {
      static const reg_perm_cb_t ctx_reg_perms[PANVK_SUBQUEUE_COUNT] = {
         [PANVK_SUBQUEUE_VERTEX_TILER] = panvk_cs_vt_ctx_reg_perm,
         [PANVK_SUBQUEUE_FRAGMENT] = panvk_cs_frag_ctx_reg_perm,
         [PANVK_SUBQUEUE_COMPUTE] = panvk_cs_compute_ctx_reg_perm,
      };
      static const reg_perm_cb_t default_reg_perms[PANVK_SUBQUEUE_COUNT] = {
         [PANVK_SUBQUEUE_VERTEX_TILER] = panvk_cs_vt_reg_perm,
         [PANVK_SUBQUEUE_FRAGMENT] = panvk_cs_frag_reg_perm,
         [PANVK_SUBQUEUE_COMPUTE] = panvk_cs_compute_reg_perm,
      };
      const reg_perm_cb_t ctx_perm = ctx_reg_perms[subqueue];
      const reg_perm_cb_t default_perm = default_reg_perms[subqueue];

      cs_update_cmdbuf_regs(b) {
         /* Poison all cmdbuf registers to make sure we don't inherit state from
          * a previously executed cmdbuf. */
         for (uint32_t i = 0; i <= PANVK_CS_REG_SCRATCH_END; i++) {
            /* If the default or context access has the WR bit, we're good to
             * poison, otherwise we assume this is a RO register that's expected
             * to stay zero. */
             if ((default_perm(b, i) | ctx_perm(b, i)) & CS_REG_WR)
                cs_move32_to(b, cs_reg32(b, i), 0xdead | i << 24);
         }
      }
   }

   struct panvk_instr_end_args instr_info_cmdbuf = {.cmdbuf = {
                                                       .flags = cmdbuf->flags,
                                                    }};
   panvk_per_arch(panvk_instr_end_work)(
      subqueue, cmdbuf, PANVK_INSTR_WORK_TYPE_CMDBUF, &instr_info_cmdbuf);

   cs_end(&cmdbuf->state.cs[subqueue].builder);
}

static void
finish_queries(struct panvk_cmd_buffer *cmdbuf)
{
   enum panvk_subqueue_id signal_queue = PANVK_QUERY_TS_INFO_SUBQUEUE;

   struct cs_builder *b = panvk_get_cs_builder(cmdbuf, signal_queue);
   struct cs_index next = cs_scratch_reg64(b, 6);
   struct cs_index syncobj = cs_scratch_reg64(b, 2);
   struct cs_index signal_val = cs_scratch_reg32(b, 4);

   cs_load64_to(
      b, next, cs_subqueue_ctx_reg(b),
      offsetof(struct panvk_cs_subqueue_context, render.ts_done_chain.head));

   /* If there are queries to signal, wait for other subqueues before
    * signalling the syncobjs. */
   struct panvk_cs_deps deps = {0};
   deps.dst[signal_queue].wait_subqueue_mask =
      BITFIELD_MASK(PANVK_SUBQUEUE_COUNT) & ~BITFIELD_BIT(signal_queue);
   deps.dst[signal_queue].conditional = true;
   deps.dst[signal_queue].cond_value = next;
   deps.dst[signal_queue].cond = MALI_CS_CONDITION_NEQUAL;
   /* Wait for DEFERRED_SYNC in addition to LS so that we don't overtake the
    * deferred SYNC_ADDs added after frag jobs. */
   u_foreach_bit(i, deps.dst[signal_queue].wait_subqueue_mask)
      deps.src[i].wait_sb_mask = SB_MASK(LS) | SB_MASK(DEFERRED_SYNC);
   panvk_per_arch(emit_barrier)(cmdbuf, deps);

   cs_single_link_list_for_each_from(b, next, struct panvk_cs_timestamp_query,
                                     node) {
      cs_load64_to(b, syncobj, next,
                   offsetof(struct panvk_cs_timestamp_query, avail));

      cs_move32_to(b, signal_val, 1);
      cs_sync32_set(b, true, MALI_CS_SYNC_SCOPE_CSG, signal_val, syncobj,
                    cs_defer(SB_IMM_MASK, SB_ID(DEFERRED_SYNC)));
   }

   cs_move64_to(b, next, 0);
   cs_store64(
      b, next, cs_subqueue_ctx_reg(b),
      offsetof(struct panvk_cs_subqueue_context, render.ts_done_chain.head));
   cs_flush_stores(b);
}

/* W44 zero-KICK check: dump the recorded chunk of a finished command buffer.
 *
 * The other dump site (panvk_kbase_dump_streams) is reached only from the
 * completion timeout, which needs a kick.  With the KICK gate closed -- the
 * state the source tree is normally kept in -- nothing is ever kicked, so this
 * writes the same chunks straight from EndCommandBuffer.  That is what makes
 * the W44 record instructions inspectable without opening a window.
 */
static void
w44_dump_cmdbuf_chunk(struct panvk_cmd_buffer *cmdbuf)
{
   static unsigned seq;
   char path[256];
   FILE *meta;

   /* The directory may not exist yet: the other dump site creates it too late
    * for EndCommandBuffer, and a failed fopen here is silent apart from the
    * log line (this cost W54 a confusing round).
    */
   const char *dump_dir = "/tmp/kbase-streams";
   mkdir(dump_dir, 0755);

   snprintf(path, sizeof(path), "%s/cmdbuf%u.txt", dump_dir, seq);
   meta = fopen(path, "w");

   for (unsigned i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      struct cs_builder *b = panvk_get_cs_builder(cmdbuf, i);

      if (!cs_is_valid(b) || !b->root_chunk.buffer.cpu)
         continue;

      const uint64_t va = b->root_chunk.buffer.gpu;
      const uint32_t size = b->root_chunk.buffer.capacity * sizeof(uint64_t);

      snprintf(path, sizeof(path), "%s/cmdbuf%u-sq%u.bin", dump_dir, seq,
               i);
      FILE *f = fopen(path, "wb");
      if (f) {
         fwrite(b->root_chunk.buffer.cpu, 1, size, f);
         fclose(f);
         if (meta)
            fprintf(meta, "cmdbuf %u subqueue %u: va=0x%" PRIx64
                          " size=%u file=%s\n", seq, i, va, size, path);
      }
   }

   if (meta)
      fclose(meta);
   mesa_loge("panvk: W44 cmdbuf chunk dump written (cmdbuf%u)", seq);
   seq++;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(EndCommandBuffer)(VkCommandBuffer commandBuffer)
{ M412_EV_PROLOGUE(PANVK_M412_EV_END_CMD);
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   /* Finishing queries requires a barrier. We don't want to do that more
    * often than necessary. At the end of a primary is usually enough.
    * Additionally, simultaneous use secondaries also need to flush if they
    * contain timestamp query writes to avoid adding the same node more than
    * once into panvk_cs_subqueue_context::render.ts_chain. */
   const bool sim_use_sec_with_ts =
      cmdbuf->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
      (cmdbuf->flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) &&
      cmdbuf->state.contains_timestamp_queries;
   if (cmdbuf->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       unlikely(sim_use_sec_with_ts))
      finish_queries(cmdbuf);

   emit_tls(cmdbuf);

   /* A barrier that is still only accumulated has to reach the stream before
    * the sync points are published below, otherwise its INC/DEC pairs would
    * never make it into the progress seqno registers. */
   panvk_per_arch(cmd_flush_barrier_union)(cmdbuf);

   flush_sync_points(cmdbuf);

   for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->state.cs); i++) {
      struct cs_builder *b = &cmdbuf->state.cs[i].builder;

      if (!cs_is_valid(b)) {
         vk_command_buffer_set_error(&cmdbuf->vk,
                                     VK_ERROR_OUT_OF_DEVICE_MEMORY);
      } else {
         finish_cs(cmdbuf, i);
      }
   }

   panvk_pool_flush_maps(&cmdbuf->cs_pool);
   panvk_pool_flush_maps(&cmdbuf->desc_pool);

   /* W65: the dump is host-side only (it copies the finished chunk buffers out
    * of host memory) and emits no instruction, so it must NOT be tied to the
    * in-stream probe switch -- that tie is what made "prove the probes are off"
    * impossible.  Dump whenever the operator asks, and inspect the stream.
    */
   if (panvk_kbase_dump_streams())
      w44_dump_cmdbuf_chunk(cmdbuf);

   /* one command buffer == one frame of the w179 workload; the push
    * uniform census uses this to print per-frame call counts. */
   panvk_per_arch(pu_census_frame)();

   return M412_EV_RET(PANVK_M412_EV_END_CMD, vk_command_buffer_end(&cmdbuf->vk));
}

static void
add_execution_dependency(uint32_t wait_masks[static PANVK_SUBQUEUE_COUNT],
                         VkPipelineStageFlags2 src_stages,
                         VkPipelineStageFlags2 dst_stages)
{
   /* convert stages to subqueues */
   uint32_t src_subqueues = 0;
   uint32_t dst_subqueues = 0;
   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      const VkPipelineStageFlags2 subqueue_stages = panvk_get_subqueue_stages(i);
      if (src_stages & subqueue_stages)
         src_subqueues |= BITFIELD_BIT(i);
      if (dst_stages & subqueue_stages)
         dst_subqueues |= BITFIELD_BIT(i);
   }

   const bool dst_host = dst_stages & VK_PIPELINE_STAGE_2_HOST_BIT;

   /* nothing to wait */
   if (!src_subqueues || (!dst_subqueues && !dst_host))
      return;

   u_foreach_bit(i, dst_subqueues) {
      /* each dst subqueue should wait for all src subqueues */
      uint32_t wait_mask = src_subqueues;

      switch (i) {
      case PANVK_SUBQUEUE_VERTEX_TILER:
         /* Indirect draw buffers are read from the command stream, and
          * load/store operations are synchronized with the LS scoreboard
          * immediately after the read, so no need to wait in that case.
          */
         if ((src_stages & panvk_get_subqueue_stages(i)) ==
             VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)
            wait_mask &= ~BITFIELD_BIT(i);
         break;
      case PANVK_SUBQUEUE_FRAGMENT:
         /* The fragment subqueue always waits for the tiler subqueue already.
          * Explicit waits can be skipped.
          */
         wait_mask &= ~BITFIELD_BIT(PANVK_SUBQUEUE_VERTEX_TILER);
         break;
      default:
         break;
      }

      wait_masks[i] |= wait_mask;
   }

   /* The host does not wait for src subqueues.  All src subqueues should
    * self-wait instead.
    *
    * Also, our callers currently expect src subqueues to self-wait when there
    * are dst subqueues.  Until that changes, make all src subqueues self-wait.
    */
   if (dst_host || dst_subqueues) {
      u_foreach_bit(i, src_subqueues)
         wait_masks[i] |= BITFIELD_BIT(i);
   }
}

static void
add_memory_dependency(struct panvk_cache_flush_info *cache_flush,
                      VkAccessFlags2 src_access, VkAccessFlags2 dst_access)
{
   /* Note on the cache organization:
    *
    * - L2 cache is unified, so all changes to this cache are automatically
    * visible to all GPU sub-components (shader cores, tiler,...). This
    * means we only need to flush when the host (AKA CPU) is involved.
    * - LS caches (which are basically just read-write L1 caches) are coherent
    * with each other and with the L2 cache, so again, we only need to flush
    * when the host is involved.
    * - Other read-only L1 caches (like the ones in front of the texture unit)
    * are not coherent with the LS or L2 caches, and thus need to be
    * invalidated any time a write happens.
    *
    * Translating to the Vulkan memory model:
    *
    * - The device domain is the L2 cache.
    * - An availability operation from device writes to the device domain is
    * nop.
    * - A visibility operation from the device domain to device accesses that
    * are coherent with L2/LS is nop.
    * - A visibility operation from the device domain to device accesses that
    * are incoherent with L2/LS invalidates the other RO L1 caches.
    * - A host-to-device domain operation invalidates all caches.
    * - A device-to-host domain operation flushes L2/LS.
    */
   const VkAccessFlags2 ro_l1_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;

   /* visibility op */
   if (dst_access & ro_l1_access)
      cache_flush->others |= MALI_CS_OTHER_FLUSH_MODE_INVALIDATE;

   /* host-to-device domain op */
   if (src_access & VK_ACCESS_2_HOST_WRITE_BIT) {
      cache_flush->l2 |= MALI_CS_FLUSH_MODE_CLEAN_AND_INVALIDATE;
      cache_flush->lsc |= MALI_CS_FLUSH_MODE_CLEAN_AND_INVALIDATE;
      cache_flush->others |= MALI_CS_OTHER_FLUSH_MODE_INVALIDATE;
   }

   /* device-to-host domain op */
   if (dst_access & (VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT)) {
      cache_flush->l2 |= MALI_CS_FLUSH_MODE_CLEAN;
      cache_flush->lsc |= MALI_CS_FLUSH_MODE_CLEAN;
   }
}

static void
collect_cache_flush_info(enum panvk_subqueue_id subqueue,
                         struct panvk_cache_flush_info *cache_flush,
                         VkAccessFlags2 src_access, VkAccessFlags2 dst_access)
{
   /* limit access to the subqueue and host */
   const VkPipelineStageFlags2 subqueue_stages =
      panvk_get_subqueue_stages(subqueue) | VK_PIPELINE_STAGE_2_HOST_BIT;
   src_access = vk_filter_src_access_flags2(subqueue_stages, src_access);
   dst_access = vk_filter_dst_access_flags2(subqueue_stages, dst_access);

   add_memory_dependency(cache_flush, src_access, dst_access);
}

static void
collect_cs_deps(struct panvk_cmd_buffer *cmdbuf, const VkDependencyInfo *info,
                struct panvk_sync_scope src, struct panvk_sync_scope dst,
                struct panvk_cs_deps *deps)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   uint32_t wait_masks[PANVK_SUBQUEUE_COUNT] = {0};
   add_execution_dependency(wait_masks, src.stages, dst.stages);

   if (cmdbuf->state.gfx.render.tiler || inherits_render_ctx(cmdbuf)) {
      if (info->dependencyFlags & VK_DEPENDENCY_BY_REGION_BIT) {
         /* Instead of doing an actual fragment job dependency, use a FB
          * barrier instead.
          */
         deps->needs_fb_barrier = true;
         wait_masks[PANVK_SUBQUEUE_FRAGMENT] &=
            ~BITFIELD_BIT(PANVK_SUBQUEUE_FRAGMENT);
      }

      /* From the Vulkan 1.4.335 spec:
       *
       * VUID-vkCmdPipelineBarrier-dependencyFlags-07891
       *
       * "If vkCmdPipelineBarrier is called within a render pass
       * instance, and the source stage masks of any memory barriers
       * include framebuffer-space stages, then dependencyFlags must
       * include VK_DEPENDENCY_BY_REGION_BIT"
       */
      /* W96: the VU above is a *usage* rule for the application, so a legal
       * driver must not abort on it.  dEQP's memory.pipeline_barrier tests do
       * trip it (they build random stage/access masks), and the assert turned
       * the test into a process abort with no diagnostic
       * (`collect_cs_deps: Assertion '!(wait_masks[i] &
       * BITFIELD_BIT(PANVK_SUBQUEUE_FRAGMENT))' failed.`).  Warn once and take
       * the same path as VK_DEPENDENCY_BY_REGION_BIT: a framebuffer barrier is
       * the conservative in-render-pass dependency, and it is what we can
       * express with the tiler's scoreboard slots.
       */
      for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
         if (unlikely(wait_masks[i] & BITFIELD_BIT(PANVK_SUBQUEUE_FRAGMENT))) {
            static bool warned = false;

            if (!warned) {
               warned = true;
               mesa_logw("panvk: memory barrier inside a render pass with a "
                         "framebuffer-space source stage but without "
                         "VK_DEPENDENCY_BY_REGION_BIT "
                         "(VUID-vkCmdPipelineBarrier-dependencyFlags-07891); "
                         "using the by-region path");
            }

            deps->needs_fb_barrier = true;
            wait_masks[i] &= ~BITFIELD_BIT(PANVK_SUBQUEUE_FRAGMENT);
         }
      }

      /* skip the tiler subqueue self-wait because we use the same
       * scoreboard slot for the idvs jobs
       */
      wait_masks[PANVK_SUBQUEUE_VERTEX_TILER] &=
         ~BITFIELD_BIT(PANVK_SUBQUEUE_VERTEX_TILER);
   }

   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      if (wait_masks[i] & BITFIELD_BIT(i)) {
         /* We need to self-wait for all previously submitted jobs, and given
          * the iterator scoreboard is a moving target, we just wait for the
          * whole dynamic scoreboard range.
          */
         deps->src[i].wait_sb_mask |= dev->csf.sb.all_iters_mask;
      }

      collect_cache_flush_info(i, &deps->src[i].cache_flush, src.access,
                               dst.access);

      deps->dst[i].wait_subqueue_mask |= wait_masks[i];
   }
}

static void
normalize_dependency(struct panvk_sync_scope *src,
                     struct panvk_sync_scope *dst,
                     uint32_t src_qfi, uint32_t dst_qfi)
{
   /* Perform queue family ownership transfer if src and dst are unequal. */
   if (src_qfi != dst_qfi) {
      /* queue family acquire operation */
      switch (src_qfi) {
      case VK_QUEUE_FAMILY_EXTERNAL:
         /* no execution dependency and no availability operation */
         *src = (struct panvk_sync_scope){VK_PIPELINE_STAGE_2_NONE,
                                          VK_ACCESS_2_NONE};
         break;
      case VK_QUEUE_FAMILY_FOREIGN_EXT:
         /* treat the foreign queue as the host */
         *src = (struct panvk_sync_scope){VK_PIPELINE_STAGE_2_HOST_BIT,
                                          VK_ACCESS_2_HOST_WRITE_BIT};
         break;
      default:
         break;
      }

      /* queue family release operation */
      switch (dst_qfi) {
      case VK_QUEUE_FAMILY_EXTERNAL:
         /* no execution dependency and no visibility operation */
         *dst = (struct panvk_sync_scope){VK_PIPELINE_STAGE_2_NONE,
                                          VK_ACCESS_2_NONE};
         break;
      case VK_QUEUE_FAMILY_FOREIGN_EXT:
         /* treat the foreign queue as the host */
         *dst = (struct panvk_sync_scope){VK_PIPELINE_STAGE_2_HOST_BIT,
                                          VK_ACCESS_2_HOST_WRITE_BIT};
         break;
      default:
         break;
      }
   }

   src->stages = vk_expand_src_stage_flags2(src->stages);
   src->access = vk_filter_src_access_flags2(src->stages, src->access);
   dst->stages = vk_expand_dst_stage_flags2(dst->stages);
   dst->access = vk_filter_dst_access_flags2(dst->stages, dst->access);
}

void
panvk_per_arch(add_cs_deps)(struct panvk_cmd_buffer *cmdbuf,
                            const VkDependencyInfo *in,
                            struct panvk_cs_deps *out,
                            bool is_set_event)
{
   bool is_asymmetric_event =
      is_set_event &&
      in->dependencyFlags & VK_DEPENDENCY_ASYMMETRIC_EVENT_BIT_KHR;

   /* As per Vulkan spec, this should look like a vkCmdSetEvent */
   assert(!is_asymmetric_event ||
          (in->memoryBarrierCount == 1 && in->bufferMemoryBarrierCount == 0 &&
           in->imageMemoryBarrierCount == 0));

   for (uint32_t i = 0; i < in->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *barrier = &in->pMemoryBarriers[i];
      struct panvk_sync_scope src = {barrier->srcStageMask, barrier->srcAccessMask};
      struct panvk_sync_scope dst = {barrier->dstStageMask, barrier->dstAccessMask};

      /* In case of asymmetric event, we need to use the src stages mask just
       * like vkCmdSetEvent */
      if (is_asymmetric_event)
         dst.stages = src.stages;

      normalize_dependency(&src, &dst, VK_QUEUE_FAMILY_IGNORED,
                           VK_QUEUE_FAMILY_IGNORED);

      collect_cs_deps(cmdbuf, in, src, dst, out);
   }

   for (uint32_t i = 0; i < in->bufferMemoryBarrierCount; i++) {
      const VkBufferMemoryBarrier2 *barrier = &in->pBufferMemoryBarriers[i];
      struct panvk_sync_scope src = {barrier->srcStageMask, barrier->srcAccessMask};
      struct panvk_sync_scope dst = {barrier->dstStageMask, barrier->dstAccessMask};
      normalize_dependency(&src, &dst, barrier->srcQueueFamilyIndex,
                           barrier->dstQueueFamilyIndex);

      collect_cs_deps(cmdbuf, in, src, dst, out);
   }

   for (uint32_t i = 0; i < in->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *barrier = &in->pImageMemoryBarriers[i];
      struct panvk_sync_scope src = {barrier->srcStageMask, barrier->srcAccessMask};
      struct panvk_sync_scope dst = {barrier->dstStageMask, barrier->dstAccessMask};
      normalize_dependency(&src, &dst, barrier->srcQueueFamilyIndex,
                           barrier->dstQueueFamilyIndex);

      collect_cs_deps(cmdbuf, in, src, dst, out);
   }
}

static void
emit_barrier_insert_waits(struct cs_builder *b, struct panvk_cmd_buffer *cmdbuf,
                          struct panvk_cs_deps *deps, enum panvk_subqueue_id i,
                          struct cs_index tmp_regs)
{
   assert(tmp_regs.size == 4);
   u_foreach_bit(j, deps->dst[i].wait_subqueue_mask) {
      struct panvk_cs_state *cs_state = &cmdbuf->state.cs[j];

#if PAN_ARCH >= 11
      /* R-c/R-f: an unconditional dependency was released by the source's
       * matching increment on this pair's entry; the memory object is kept for
       * conditional dependencies only. */
      if (!deps->dst[i].conditional) {
         cs_shared_sb_dec(b, panvk_shared_sb_entry(j, i));
         M422C_XQ_WAIT(cmdbuf, PANVK_M422C_XQ_BARRIER);
         continue;
      }
#endif
      struct cs_index sync_addr = cs_reg64(b, tmp_regs.reg);
      struct cs_index wait_val = cs_reg64(b, tmp_regs.reg + 2);

      cs_load64_to(b, sync_addr, cs_subqueue_ctx_reg(b),
                   offsetof(struct panvk_cs_subqueue_context, syncobjs));
      /* The load above is asynchronous: without waiting for the LS scoreboard
       * the ADD64 below (and the SYNC_WAIT64 that consumes it) can use the
       * value left in the register by the previous chunk. W46's audit found
       * this load-to-consumer gap in the chunk stream; W45's A/B showed the
       * hang disappears as soon as anything delays the consumer.
       * Unconditional on purpose: cs_flush_loads() consults the LS tracker and
       * emitted nothing here (zero-KICK check), which would leave the gap.
       *
       * this site used to carry a second, identical WAIT immediately
       * after this one, with a "W49" comment. Both were added together by the
       * W44/W52 forensics commit f5ed71e787b, i.e. the same fix was written
       * twice into the same place. One WAIT is enough -- the first one already
       * drains the LS scoreboard slot, so a second WAIT on the same slot passes
       * immediately and only costs an instruction per barrier signal point.
       * The duplicate is gone; the emitted stream is otherwise unchanged.
       */
      cs_wait_slots(b, BITFIELD_BIT(b->conf.ls_sb_slot));
      cs_add_imm64(b, sync_addr, sync_addr, sizeof(struct panvk_cs_sync64) * j);

      cs_add_imm64(b, wait_val, cs_progress_seqno_reg(b, j),
                   cs_state->relative_sync_point);

      panvk_instr_sync64_wait(cmdbuf, i, false, MALI_CS_CONDITION_GREATER,
                              wait_val, sync_addr);
   M422C_XQ_WAIT(cmdbuf, PANVK_M422C_XQ_BARRIER);
   }
}

/* Emit one FLUSH_CACHES (and wait for it) on `subqueue`. */
static void
emit_cache_flush(struct panvk_cmd_buffer *cmdbuf, uint32_t subqueue,
                 struct panvk_cache_flush_info cache_flush)
{
   struct cs_builder *b = panvk_get_cs_builder(cmdbuf, subqueue);
   struct cs_index flush_id = cs_scratch_reg32(b, 0);

   panvk_per_arch(panvk_instr_begin_work)(subqueue, cmdbuf,
                                          PANVK_INSTR_WORK_TYPE_FLUSH_CACHE);
   cs_move32_to(b, flush_id, 0);
   cs_flush_caches(b, cache_flush.l2, cache_flush.lsc, cache_flush.others,
                   flush_id, cs_defer(SB_IMM_MASK, SB_ID(IMM_FLUSH)));
   cs_wait_slot(b, SB_ID(IMM_FLUSH));
   struct panvk_instr_end_args instr_info_flush = {
      .flush_cache = {
         .l2 = cache_flush.l2,
         .lsc = cache_flush.lsc,
         .other = cache_flush.others,
      }};
   panvk_per_arch(panvk_instr_end_work)(
      subqueue, cmdbuf, PANVK_INSTR_WORK_TYPE_FLUSH_CACHE, &instr_info_flush);
}

/* An invalidation of the non-coherent read-only caches is a visibility
 * operation for caches the *reading* subqueue owns: whoever reads next has to
 * perform it, and doing that in front of that subqueue's next job is enough.
 * The L2/LS clean modes belong to a host/device domain operation and stay at
 * the barrier. */
static bool
cache_flush_is_deferrable(const struct panvk_cache_flush_info *cache_flush)
{
   return cache_flush->l2 == MALI_CS_FLUSH_MODE_NONE &&
          cache_flush->lsc == MALI_CS_FLUSH_MODE_NONE &&
          cache_flush->others != MALI_CS_OTHER_FLUSH_MODE_NONE;
}

static void
emit_barrier_csf(struct panvk_cmd_buffer *cmdbuf, struct panvk_cs_deps deps)
{
   uint32_t wait_subqueue_mask = 0;
   uint32_t utrace_subqueue_mask = 0;
   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      /* no need to perform both types of waits on the same subqueue */
      if (deps.src[i].wait_sb_mask)
         deps.dst[i].wait_subqueue_mask &= ~BITFIELD_BIT(i);
      assert(!(deps.dst[i].wait_subqueue_mask & BITFIELD_BIT(i)));

      wait_subqueue_mask |= deps.dst[i].wait_subqueue_mask;

      if (deps.src[i].wait_sb_mask || deps.dst[i].wait_subqueue_mask ||
          !panvk_cache_flush_is_nop(&deps.src[i].cache_flush))
         utrace_subqueue_mask |= BITFIELD_BIT(i);
   }

   u_foreach_bit(i, utrace_subqueue_mask)
      panvk_per_arch(panvk_instr_begin_work)(i, cmdbuf,
                                             PANVK_INSTR_WORK_TYPE_BARRIER);

   if (utrace_subqueue_mask)
      M422C_BARRIER_EMIT(cmdbuf, 0, utrace_subqueue_mask);

   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      struct cs_builder *b = panvk_get_cs_builder(cmdbuf, i);
      struct panvk_cs_state *cs_state = &cmdbuf->state.cs[i];

      if (deps.src[i].wait_sb_mask)
         cs_wait_slots(b, deps.src[i].wait_sb_mask);

      struct panvk_cache_flush_info cache_flush = deps.src[i].cache_flush;
      if (cache_flush_is_deferrable(&cache_flush)) {
         /* Left to the reader: cmd_flush_barrier() emits it on this subqueue
          * right before that subqueue's next job.  The fragment subqueue is
          * never asked for it: on v13+ the fragment job performs the "others"
          * invalidation itself. */
         if (PANVK_FRAGMENT_NEEDS_OWN_INVALIDATE ||
             i != PANVK_SUBQUEUE_FRAGMENT)
            cmdbuf->state.cache_dirty |= BITFIELD_BIT(i);
      } else if (!panvk_cache_flush_is_nop(&cache_flush)) {
         emit_cache_flush(cmdbuf, i, cache_flush);
      }

#if PAN_ARCH >= 11
      /* R-c: a non-conditional waiter is released through the shared-scoreboard
       * entry of the (source, target) pair.  The waits above already drained
       * this subqueue, so the release needs no further wait; the batch mask is
       * put back right after, because the next indirect deferral on this
       * subqueue (the tiler's vt_end, the fragment loop) still has to wait for
       * its own job. */
      uint32_t pair_mask = 0;
      bool need_mem = false;

      for (uint32_t tj = 0; tj < PANVK_SUBQUEUE_COUNT; tj++) {
         if (tj == i || !(deps.dst[tj].wait_subqueue_mask & BITFIELD_BIT(i)))
            continue;

         if (deps.dst[tj].conditional)
            need_mem = true;
         else
            pair_mask |= BITFIELD_BIT(tj);
      }

      if (pair_mask) {
         cs_set_state_imm32(b, MALI_CS_SET_STATE_TYPE_SB_MASK_WAIT, 0);
         u_foreach_bit(tj, pair_mask) {
            cs_shared_sb_inc(b, panvk_shared_sb_entry(i, tj),
                             MALI_CS_SHARED_SB_INCREMENT_DEFER_MODE_DEFER_INDIRECT);
         }
         panvk_cs_sb_mask_wait_job(b, cs_scratch_reg32(b, 1));
      }
#else
      const bool need_mem = wait_subqueue_mask & BITFIELD_BIT(i);
#endif

      /* If no one waits on us, there's no point signaling the sync object.
       * R-f: a conditional waiter still needs the memory cell, because its
       * SYNC_WAIT64 is emitted inside cs_if(). */
      if (need_mem) {
         struct cs_index sync_addr = cs_scratch_reg64(b, 0);
         struct cs_index add_val = cs_scratch_reg64(b, 2);

         assert(deps.src[i].wait_sb_mask);

         cs_load64_to(b, sync_addr, cs_subqueue_ctx_reg(b),
                      offsetof(struct panvk_cs_subqueue_context, syncobjs));
         /* W49: the load above is asynchronous; consume it only after the LS
          * scoreboard has retired (see W46 audit). This is the wait that
          * closes the load-to-consumer gap (W45/W46 audit: without it the
          * ADD64 below and the SYNC_WAIT64 that consumes it can use the value
          * the previous chunk left in the register).
          *
          * the identical WAIT that used to follow this one (commented
          * "Same load-to-consumer gap as in emit_barrier_insert_waits()", added
          * together with this one by the W44/W52 forensics commit f5ed71e787b)
          * was redundant -- the first WAIT already drains the LS slot, so the
          * second passes immediately and only costs one instruction per barrier
          * signal point. Removed; the emitted stream is otherwise unchanged.
          */
         cs_wait_slots(b, BITFIELD_BIT(b->conf.ls_sb_slot));

         cs_add_imm64(b, sync_addr, sync_addr,
                      sizeof(struct panvk_cs_sync64) * i);
         cs_move64_to(b, add_val, 1);
         /* Scope: CSG (MALI_CS_SYNC_SCOPE_CSG). The consumer of this signal is
          * another command stream of the SAME group, which picks it up with
          * SYNC_WAIT64 through the same L2. The closed driver's captured streams
          * (W18/W19 ring + chunk decodes) contain no SYNC_ADD64/SYNC_WAIT64 at
          * all for intra-group subqueue synchronisation: the vendor stream
          * synchronises with the scoreboard (SET_STATE.sb_mask_wait + WAIT) and
          * emits exactly one SYNC per queue, the ring-tail completion
          * SYNC_ADD32...system. So there is no closed-source counterpart to copy
          * for this signal, and nothing in the closed stream argues for SYSTEM
          * here.
          *
          * The comment that used to sit above this call claimed a "W61 fix:
          * SYSTEM scope, not CSG". That fix was never adopted: W61's variant A
          * (this call plus the timestamp query -> SYSTEM) stayed in the work tree
          * and the baseline kept CSG -- W61A measured 10/10 for each arm in its
          * own window but only 5/12 once A was compiled into the baseline, and
          * W63A then showed the case family is device bistable (clean rate
          * 1..26/30 across sessions), so a single session cannot judge an arm.
          * re-ran the A/B on a clean tree (barrier10, sync30, the W52 case,
          * tri; A B B A A B, three rounds each): the two arms were
          * indistinguishable and neither faulted. adds the cost numbers
          * (host notifications, drain calls, GPU/wait time) on top of that; see
          * its report. Until a measurement shows otherwise, CSG stays.
          */
         panvk_instr_sync64_add(cmdbuf, i, true, MALI_CS_SYNC_SCOPE_CSG,
                                add_val, sync_addr, cs_now());
         ++cs_state->relative_sync_point;
      }
   }

   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      struct cs_builder *b = panvk_get_cs_builder(cmdbuf, i);
      struct cs_index tmp_regs = cs_scratch_reg_tuple(b, 0, 4);

      if (deps.dst[i].conditional) {
         assert(deps.dst[i].cond_value.reg >= tmp_regs.reg + tmp_regs.size ||
                deps.dst[i].cond_value.reg + deps.dst[i].cond_value.size <=
                   tmp_regs.reg);
         cs_if(b, deps.dst[i].cond, deps.dst[i].cond_value)
            emit_barrier_insert_waits(b, cmdbuf, &deps, i, tmp_regs);
      } else {
         emit_barrier_insert_waits(b, cmdbuf, &deps, i, tmp_regs);
      }
   }

   u_foreach_bit(i, utrace_subqueue_mask) {
      struct panvk_instr_end_args info = {
         .barrier = {
            .wait_sb_mask = deps.src[i].wait_sb_mask,
            .wait_subqueue_mask = deps.dst[i].wait_subqueue_mask,
         }};
      panvk_per_arch(panvk_instr_end_work)(
         i, cmdbuf, PANVK_INSTR_WORK_TYPE_BARRIER, &info);
   }
}

static bool
deps_has_conditional(const struct panvk_cs_deps *deps)
{
   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      if (deps->dst[i].conditional)
         return true;
   }
   return false;
}

static uint32_t
cache_flush_rank(enum mali_cs_flush_mode mode)
{
   switch (mode) {
   case MALI_CS_FLUSH_MODE_NONE:
      return 0;
   case MALI_CS_FLUSH_MODE_CLEAN:
      return 1;
   default:
      return 2;
   }
}

static enum mali_cs_flush_mode
cache_flush_max(enum mali_cs_flush_mode a, enum mali_cs_flush_mode b)
{
   return cache_flush_rank(a) >= cache_flush_rank(b) ? a : b;
}

/* acc := union(acc, deps), keeping every transitive edge.  Every wait mask and
 * every flush mode comes out stronger-or-equal, so the union orders at least as
 * much as each of its members did.  Conditional members never get here.
 *
 * A member folded in after acc can make i wait for a j that acc already made
 * wait for a k; emitted as one barrier, i's release is issued before the
 * release of j, and i would no longer be ordered behind k.  The chain is
 * therefore made explicit.  The tiler -> fragment edge is left out: the
 * fragment subqueue waits for the tiler already (add_execution_dependency).
 *
 * Returns false when the union cannot represent what deps asks: a waiter is
 * released on the waited-on subqueue's own scoreboard wait, so every subqueue
 * waited on in the union must self-wait there. */
static bool
deps_union(struct panvk_cs_deps *acc, const struct panvk_cs_deps *deps)
{
   uint32_t chained[PANVK_SUBQUEUE_COUNT] = {0};

   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      u_foreach_bit(j, deps->dst[i].wait_subqueue_mask)
         chained[i] |= acc->dst[j].wait_subqueue_mask;
   }
   chained[PANVK_SUBQUEUE_FRAGMENT] &= ~BITFIELD_BIT(PANVK_SUBQUEUE_VERTEX_TILER);

   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      u_foreach_bit(j, deps->dst[i].wait_subqueue_mask | chained[i]) {
         if (j == i)
            continue;
         if (!(acc->src[j].wait_sb_mask | deps->src[j].wait_sb_mask))
            return false;
      }
   }

   acc->needs_fb_barrier |= deps->needs_fb_barrier;

   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      acc->src[i].wait_sb_mask |= deps->src[i].wait_sb_mask;
      acc->src[i].cache_flush.l2 = cache_flush_max(
         acc->src[i].cache_flush.l2, deps->src[i].cache_flush.l2);
      acc->src[i].cache_flush.lsc = cache_flush_max(
         acc->src[i].cache_flush.lsc, deps->src[i].cache_flush.lsc);
      acc->src[i].cache_flush.others |= deps->src[i].cache_flush.others;

      acc->dst[i].wait_subqueue_mask |=
         deps->dst[i].wait_subqueue_mask | chained[i];
   }

   return true;
}

/* Emit the accumulated barrier union, if any.  emit_barrier_csf() can raise new
 * dirty bits (a member that only needs an invalidation does exactly that), so
 * it runs before the invalidation pass below. */
static void
flush_pending_barrier(struct panvk_cmd_buffer *cmdbuf)
{
   if (!cmdbuf->state.pending_barrier_valid)
      return;

   struct panvk_cs_deps deps = cmdbuf->state.pending_barrier;

   cmdbuf->state.pending_barrier_valid = false;
   cmdbuf->state.pending_barrier = (struct panvk_cs_deps){0};
   emit_barrier_csf(cmdbuf, deps);
}

/* A point that is not a job of its own only has to release the accumulated
 * barrier: the invalidations stay owed, and the subqueue that actually reads
 * performs them before its next job. */
void
panvk_per_arch(cmd_flush_barrier_union)(struct panvk_cmd_buffer *cmdbuf)
{
   flush_pending_barrier(cmdbuf);
}

/* A subqueue is about to launch its next job: the union goes out first, then
 * the invalidations that this job owes for itself.  `always` lists the
 * subqueues whose job reads through the texture unit by construction and
 * `readers` the ones that only do when the shader does; the dirty bits are read
 * AFTER the union above, because emitting a barrier is what raises them. */
void
panvk_per_arch(cmd_flush_barrier_for)(struct panvk_cmd_buffer *cmdbuf,
                                      uint32_t always, uint32_t readers,
                                      bool reads_tex_unit)
{
   flush_pending_barrier(cmdbuf);

   uint32_t dirty = cmdbuf->state.cache_dirty & always |
                    (reads_tex_unit ? cmdbuf->state.cache_dirty & readers : 0);

   u_foreach_bit(i, dirty) {
      cmdbuf->state.cache_dirty &= ~BITFIELD_BIT(i);

      struct panvk_cache_flush_info cache_flush = {
         .l2 = MALI_CS_FLUSH_MODE_NONE,
         .lsc = MALI_CS_FLUSH_MODE_NONE,
         .others = MALI_CS_OTHER_FLUSH_MODE_INVALIDATE,
      };

      emit_cache_flush(cmdbuf, i, cache_flush);
      M422C_BARRIER_EMIT(cmdbuf, 1, BITFIELD_BIT(i));
   }
}

void
panvk_per_arch(cmd_flush_barrier)(struct panvk_cmd_buffer *cmdbuf,
                                  uint32_t subqueues)
{
   panvk_per_arch(cmd_flush_barrier_for)(cmdbuf, subqueues, 0, false);
}

void
panvk_per_arch(emit_barrier)(struct panvk_cmd_buffer *cmdbuf,
                             struct panvk_cs_deps deps)
{
   /* Execute CRC invalidation after all source work and before releasing any
    * destination subqueue. One subqueue performs the state writes.
    *
    * A CRC invalidation writes memory the accumulated barriers may still be
    * ordering, and a conditional release carries a condition register whose
    * live range ends at this barrier: neither is merged.  What is accumulated
    * goes out first, so they never change what the barriers before them mean.
    */
   if (deps.crc.count) {
      panvk_per_arch(cmd_flush_barrier_union)(cmdbuf);

      struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
      uint32_t mask = deps.crc.dst_subqueue_mask;
      enum panvk_subqueue_id exec = panvk_crc_exec_subqueue(mask);

      u_foreach_bit(src, deps.crc.src_subqueue_mask) {
         deps.src[src].wait_sb_mask |= dev->csf.sb.all_iters_mask;

         if (src != exec) {
            deps.dst[exec].wait_subqueue_mask |= BITFIELD_BIT(src);
         }
      }

      struct panvk_cs_crc_deps crc = deps.crc;
      memset(&deps.crc, 0, sizeof(deps.crc));
      emit_barrier_csf(cmdbuf, deps);

      struct cs_builder *b = panvk_get_cs_builder(cmdbuf, exec);
      for (uint32_t i = 0; i < crc.count; i++) {
         panvk_per_arch(cmd_invalidate_crc)(b, crc.addrs[i]);
      }

      uint32_t other_dst = crc.dst_subqueue_mask & ~BITFIELD_BIT(exec);
      if (other_dst) {
         struct panvk_cs_deps post = {0};
         post.src[exec].wait_sb_mask = SB_MASK(LS);

         u_foreach_bit(dst, other_dst) {
            post.dst[dst].wait_subqueue_mask = BITFIELD_BIT(exec);
         }

         emit_barrier_csf(cmdbuf, post);
      }

      return;
   }

   /* One record per application barrier, whether it ends up emitted on its own
    * or folded into the union. */
   M422C_BARRIER(cmdbuf, &deps);

   if (deps_has_conditional(&deps)) {
      panvk_per_arch(cmd_flush_barrier_union)(cmdbuf);
      emit_barrier_csf(cmdbuf, deps);
      return;
   }

   if (cmdbuf->state.pending_barrier_valid) {
      if (!deps_union(&cmdbuf->state.pending_barrier, &deps)) {
         /* The union cannot order what this barrier asks for: the accumulated
          * one goes out first and the new one starts a fresh union. */
         panvk_per_arch(cmd_flush_barrier_union)(cmdbuf);
         cmdbuf->state.pending_barrier = deps;
         cmdbuf->state.pending_barrier_valid = true;
      }
   } else {
      cmdbuf->state.pending_barrier = deps;
      cmdbuf->state.pending_barrier_valid = true;
   }
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdPipelineBarrier2)(VkCommandBuffer commandBuffer,
                                    const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   struct panvk_cs_deps deps = {0};
   M422C_CMD(cmdbuf, PANVK_M422C_CMD_BARRIER);

#ifdef PANVK_KBASE_DIAG
   {
      uint32_t src_stage = 0, dst_stage = 0;

      for (uint32_t i = 0; i < pDependencyInfo->memoryBarrierCount; i++) {
         src_stage |= pDependencyInfo->pMemoryBarriers[i].srcStageMask;
         dst_stage |= pDependencyInfo->pMemoryBarriers[i].dstStageMask;
      }
      for (uint32_t i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; i++) {
         src_stage |= pDependencyInfo->pBufferMemoryBarriers[i].srcStageMask;
         dst_stage |= pDependencyInfo->pBufferMemoryBarriers[i].dstStageMask;
      }
      for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
         src_stage |= pDependencyInfo->pImageMemoryBarriers[i].srcStageMask;
         dst_stage |= pDependencyInfo->pImageMemoryBarriers[i].dstStageMask;
      }
      M422C_STAGE_MASKS(cmdbuf, src_stage, dst_stage);
   }
#endif

   panvk_per_arch(add_cs_deps)(cmdbuf, pDependencyInfo, &deps, false);

   if (deps.needs_fb_barrier)
      panvk_per_arch(cmd_fb_barrier)(cmdbuf);

   uint32_t max_crc_count = pDependencyInfo->imageMemoryBarrierCount;
   STACK_ARRAY(uint64_t, crc_addrs, max_crc_count);

   if (!crc_addrs) {
      vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   panvk_per_arch(collect_crc_invalidation_deps)(pDependencyInfo, &deps,
                                                 crc_addrs);

   panvk_per_arch(emit_barrier)(cmdbuf, deps);

   STACK_ARRAY_FINISH(crc_addrs);
}

static struct cs_buffer
alloc_cs_buffer(void *cookie)
{
   struct panvk_cmd_buffer *cmdbuf = cookie;
   const unsigned capacity = 64 * 1024 / sizeof(uint64_t);

   struct pan_ptr ptr = panvk_cmd_alloc_dev_mem(cmdbuf, cs, capacity * 8, 64);

   return (struct cs_buffer){
      .cpu = ptr.cpu,
      .gpu = ptr.gpu,
      .capacity = capacity,
   };
}

static enum cs_reg_perm
cs_reg_perm(struct cs_builder *b, unsigned reg)
{
   struct panvk_cs_state *cs_state =
      container_of(b, struct panvk_cs_state, builder);
   struct panvk_cs_reg_upd_context *upd_ctx;

   for (upd_ctx = cs_state->reg_access.upd_ctx_stack; upd_ctx;
        upd_ctx = upd_ctx->next) {
      if (upd_ctx->reg_perm(b, reg) == CS_REG_RW)
         return CS_REG_RW;
   }

   return cs_state->reg_access.base_perm(b, reg);
}

static void
init_cs_builders(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(cmdbuf->vk.base.device->physical);
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const reg_perm_cb_t base_reg_perms[PANVK_SUBQUEUE_COUNT] = {
      [PANVK_SUBQUEUE_VERTEX_TILER] = panvk_cs_vt_reg_perm,
      [PANVK_SUBQUEUE_FRAGMENT] = panvk_cs_frag_reg_perm,
      [PANVK_SUBQUEUE_COMPUTE] = panvk_cs_compute_reg_perm,
   };

   const struct drm_panthor_csif_info *csif_info =
      pan_kmod_dev_query_csif_info(dev->kmod.dev);

   for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->state.cs); i++) {
      struct cs_builder *b = &cmdbuf->state.cs[i].builder;
      /* Lazy allocation of the root CS. */
      struct cs_buffer root_cs = {0};

      struct cs_builder_conf conf = {
         .nr_registers = csif_info->cs_reg_count,
         .nr_kernel_registers = MAX2(csif_info->unpreserved_cs_reg_count, 4),
         .compute_ep_limit =
            PAN_ARCH >= 12 ? phys_dev->kmod.dev->props.max_tasks_per_core : 0,
         .alloc_buffer = alloc_cs_buffer,
         .cookie = cmdbuf,
         .ls_sb_slot = SB_ID(LS),
         /* Enabled for the command stream only.  The ring builder must keep
          * d124/d126 intact across the WAIT that immediately precedes its
          * CALL, so it gets one explicit marker instead of the hook.
          */
         .breadcrumb_ctx_reg = PANVK_CS_REG_SUBQUEUE_CTX_START,
         .breadcrumb_ctx_off = 0,
         .breadcrumb_start = 100,
      };

      if (PANVK_DEBUG(CS)) {
         cmdbuf->state.cs[i].reg_access.upd_ctx_stack = NULL;
         cmdbuf->state.cs[i].reg_access.base_perm = base_reg_perms[i];
         conf.reg_perm = cs_reg_perm;
      }

      cs_builder_init(b, &conf, root_cs);

      if (PANVK_DEBUG(TRACE)) {
         cmdbuf->state.cs[i].tracing = (struct cs_tracing_ctx){
            .enabled = true,
            .ctx_reg = cs_subqueue_ctx_reg(b),
            .tracebuf_addr_offset =
               offsetof(struct panvk_cs_subqueue_context, debug.tracebuf.cs),
         };
      }
   }
}

/* ---------------------------------------------------------------------------
 * W173 arm Q: chunk quarantine (PANVK_KBASE_W173_CHUNK_QUARANTINE=1, default
 * off, diagnostic only, NOT part of the fixed semantics).
 *
 * When a command buffer whose completion target the GPU has not reached yet is
 * reset/begun, the normal path returns its CS/descriptor/TLS slab BOs to the
 * device-wide free list (panvk_pool_reset), whence the very next recording picks
 * the same memory up again -- the "reuse while pending" the W172 registry
 * reports.  This arm detaches those slab lists into a quarantine record instead,
 * so the memory cannot be handed out again; once the cells have passed the
 * targets the submission wrote, the record is drained and the BOs go back to
 * the free list.  No effect unless the env var is set.
 * ------------------------------------------------------------------------- */
#define PANVK_W173_Q_MAX 64
#define PANVK_W173_Q_POOLS 3

struct panvk_w173_q {
   bool used;
   struct panvk_cmd_buffer *cmdbuf;
   struct panvk_pool *pool[PANVK_W173_Q_POOLS];
   struct list_head bos[PANVK_W173_Q_POOLS];
   struct list_head big_bos[PANVK_W173_Q_POOLS];
   const volatile uint64_t *cell[PANVK_W173_Q_POOLS];
   uint64_t target[PANVK_W173_Q_POOLS];
   unsigned ncell;
   uint64_t bo_count, big_bo_count;
   uint64_t bytes;              /* bytes moved into the hold */
   uint64_t t_hold, t_release;
};

static struct panvk_w173_q g_w173q[PANVK_W173_Q_MAX];
static simple_mtx_t g_w173q_lock = SIMPLE_MTX_INITIALIZER;
static unsigned long long g_w173q_holds, g_w173q_drains, g_w173q_released;
static unsigned g_w173q_live;
/* step 1: the cost of the command quarantine -- how many bytes it held at
 * peak and how long the held command memory waited before it was returned.
 */
static unsigned long long g_w173q_held_bytes, g_w173q_peak_bytes;
static unsigned long long g_w173q_hold_ns_total, g_w173q_hold_ns_max;
static unsigned long long g_w173q_hold_n;
static bool w173q_atexit_done;

static unsigned
w173q_count(struct list_head *head)
{
   unsigned n = 0;

   list_for_each_entry(struct panvk_priv_bo, bo, head, node)
      n++;
   return n;
}

/* step 1: the bytes a pool's slabs represent (pan_kmod_bo.size). */
static uint64_t
w173q_bytes(struct list_head *head)
{
   uint64_t bytes = 0;

   list_for_each_entry(struct panvk_priv_bo, bo, head, node)
      bytes += bo->bo ? bo->bo->size : 0;
   return bytes;
}

/* Detach one pool's slabs into an entry (what panvk_pool_reset would have
 * returned to the free list, minus the return). */
static void
w173q_detach(struct panvk_w173_q *e, unsigned i, struct panvk_pool *p)
{
   e->pool[i] = p;
   list_inithead(&e->bos[i]);
   list_inithead(&e->big_bos[i]);
   e->bo_count += w173q_count(&p->bos);
   e->big_bo_count += w173q_count(&p->big_bos);
   list_splicetail(&p->bos, &e->bos[i]);
   list_inithead(&p->bos);
   list_splicetail(&p->big_bos, &e->big_bos[i]);
   list_inithead(&p->big_bos);
   p->bo_count = 0;
   p->transient_bo = NULL;
   p->transient_offset = 0;
}

static void
w173q_return(struct panvk_w173_q *e)
{
   for (unsigned i = 0; i < PANVK_W173_Q_POOLS; i++) {
      struct panvk_pool *p = e->pool[i];

      if (!p)
         continue;
      if (p->bo_pool) {
         list_splicetail(&e->bos[i], &p->bo_pool->free_bos);
      } else {
         list_for_each_entry_safe(struct panvk_priv_bo, bo, &e->bos[i], node) {
            list_del(&bo->node);
            panvk_priv_bo_unref(bo);
         }
      }
      list_inithead(&e->bos[i]);
      if (p->big_bo_pool) {
         list_splicetail(&e->big_bos[i], &p->big_bo_pool->free_bos);
      } else {
         list_for_each_entry_safe(struct panvk_priv_bo, bo, &e->big_bos[i], node) {
            list_del(&bo->node);
            panvk_priv_bo_unref(bo);
         }
      }
      list_inithead(&e->big_bos[i]);
      e->pool[i] = NULL;
   }
}

/* Called from the reset path before the pools would be recycled.  Returns true
 * when the entry was quarantined (the caller must not reset the pools). */
bool
panvk_per_arch(kbase_w173_quarantine_hold)(struct panvk_cmd_buffer *cmdbuf)
{
   uint64_t targets[PANVK_W173_Q_POOLS] = {0};
   const volatile uint64_t *cells[PANVK_W173_Q_POOLS] = {NULL};
   unsigned n = 0;

   if (!panvk_kbase_w172_pending_info(&cmdbuf->vk, targets, cells, &n) || !n)
      return false;

   struct panvk_w173_q *e = NULL;

   simple_mtx_lock(&g_w173q_lock);
   for (unsigned i = 0; i < PANVK_W173_Q_MAX; i++) {
      if (!g_w173q[i].used) {
         e = &g_w173q[i];
         break;
      }
   }
   if (!e) {
      simple_mtx_unlock(&g_w173q_lock);
      mesa_logw("W173 arm Q: quarantine full, recycling %p anyway", (void *)&cmdbuf->vk);
      return false;
   }

   memset(e, 0, sizeof(*e));
   e->used = true;
   e->cmdbuf = cmdbuf;
   e->ncell = n < PANVK_W173_Q_POOLS ? n : PANVK_W173_Q_POOLS;
   for (unsigned i = 0; i < e->ncell; i++) {
      e->cell[i] = cells[i];
      e->target[i] = targets[i];
   }
   e->t_hold = os_time_get_nano();

   w173q_detach(e, 0, &cmdbuf->cs_pool);
   w173q_detach(e, 1, &cmdbuf->desc_pool);
   w173q_detach(e, 2, &cmdbuf->tls_pool);

   /* step 1: bytes now held (sum of the detached slabs). */
   for (unsigned i = 0; i < PANVK_W173_Q_POOLS; i++)
      e->bytes += w173q_bytes(&e->bos[i]) + w173q_bytes(&e->big_bos[i]);
   g_w173q_held_bytes += e->bytes;
   if (g_w173q_held_bytes > g_w173q_peak_bytes)
      g_w173q_peak_bytes = g_w173q_held_bytes;

   g_w173q_holds++;
   g_w173q_live++;
   simple_mtx_unlock(&g_w173q_lock);

   if (!w173q_atexit_done) {
      w173q_atexit_done = true;
      atexit(panvk_per_arch(kbase_w173_quarantine_summary));
   }

   mesa_loge("W173 arm Q HOLD cb=%p target=[%" PRIu64 ",%" PRIu64 ",%" PRIu64
             "] cell=[%" PRIu64 ",%" PRIu64 ",%" PRIu64 "] bos=%" PRIu64
             "+%" PRIu64 " live=%u",
             (void *)&cmdbuf->vk, e->target[0], e->target[1], e->target[2],
             e->cell[0] ? *e->cell[0] : 0, e->cell[1] ? *e->cell[1] : 0,
             e->cell[2] ? *e->cell[2] : 0, e->bo_count, e->big_bo_count,
             g_w173q_live);
   return true;
}

/* Return every record whose targets the GPU has passed. */
void
panvk_per_arch(kbase_w173_quarantine_drain)(void)
{
   if (!panvk_kbase_w173_quarantine_on())
      return;

   simple_mtx_lock(&g_w173q_lock);
   for (unsigned i = 0; i < PANVK_W173_Q_MAX; i++) {
      struct panvk_w173_q *e = &g_w173q[i];

      if (!e->used)
         continue;
      bool reached = true;

      for (unsigned k = 0; k < e->ncell; k++) {
         if (!e->cell[k] || !e->target[k])
            continue;
         if (*e->cell[k] < e->target[k])
            reached = false;
      }
      if (!reached)
         continue;

      w173q_return(e);
      e->t_release = os_time_get_nano();
      e->used = false;
      g_w173q_drains++;
      g_w173q_released++;
      g_w173q_live--;
      /* step 1: release the held bytes and record the wait. */
      g_w173q_held_bytes = g_w173q_held_bytes > e->bytes
                              ? g_w173q_held_bytes - e->bytes : 0;
      {
         uint64_t d = e->t_release - e->t_hold;
         g_w173q_hold_ns_total += d;
         g_w173q_hold_n++;
         if (d > g_w173q_hold_ns_max)
            g_w173q_hold_ns_max = d;
      }
      mesa_loge("W173 arm Q RELEASE cb=%p targets=[%" PRIu64 ",%" PRIu64
                ",%" PRIu64 "] held_us=%" PRIu64,
                (void *)e->cmdbuf, e->target[0], e->target[1], e->target[2],
                (e->t_release - e->t_hold) / 1000);
   }
   simple_mtx_unlock(&g_w173q_lock);
}

/* A command buffer is going away: release any record still pointing at it. */
void
panvk_per_arch(kbase_w173_quarantine_drop)(struct panvk_cmd_buffer *cmdbuf)
{
   if (!panvk_kbase_w173_quarantine_on())
      return;

   simple_mtx_lock(&g_w173q_lock);
   for (unsigned i = 0; i < PANVK_W173_Q_MAX; i++) {
      struct panvk_w173_q *e = &g_w173q[i];

      if (!e->used || e->cmdbuf != cmdbuf)
         continue;
      w173q_return(e);
      e->used = false;
      g_w173q_released++;
      g_w173q_live--;
      g_w173q_held_bytes = g_w173q_held_bytes > e->bytes
                              ? g_w173q_held_bytes - e->bytes : 0;
      mesa_loge("W173 arm Q DROP cb=%p (destroyed while held)", (void *)&cmdbuf->vk);
   }
   simple_mtx_unlock(&g_w173q_lock);
}

void
panvk_per_arch(kbase_w173_quarantine_summary)(void)
{
   if (!panvk_kbase_w173_quarantine_on())
      return;
   fprintf(stderr, "PANVK_KBASE W173 SUMMARY armQ holds=%llu drains=%llu "
                   "released=%llu live=%u peak_held_bytes=%llu hold_n=%llu "
                   "hold_total_ns=%llu hold_max_ns=%llu hold_avg_ns=%llu\n",
           g_w173q_holds, g_w173q_drains, g_w173q_released, g_w173q_live,
           g_w173q_peak_bytes, g_w173q_hold_n, g_w173q_hold_ns_total,
           g_w173q_hold_ns_max,
           g_w173q_hold_n ? g_w173q_hold_ns_total / g_w173q_hold_n : 0);
}

static void
panvk_reset_cmdbuf(struct vk_command_buffer *vk_cmdbuf,
                   VkCommandBufferResetFlags flags)
{
   struct panvk_cmd_buffer *cmdbuf =
      container_of(vk_cmdbuf, struct panvk_cmd_buffer, vk);
   struct panvk_cmd_pool *pool =
      container_of(vk_cmdbuf->pool, struct panvk_cmd_pool, vk);
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);

   /* W173 arm Q: if this command buffer's completion target is still
    * unreached, hold its chunk BOs out of the device-wide free list until the
    * GPU has passed that target, instead of recycling them now.  Diagnostic
    * only: with the env var unset this is one cached-bool test. */
   const bool w173q_hold =
      panvk_kbase_w173_quarantine_on() &&
      panvk_per_arch(kbase_w173_quarantine_hold)(cmdbuf);

   vk_command_buffer_reset(&cmdbuf->vk);

   if (w173q_hold) {
      /* Chunks quarantined: the pools keep their slabs; nothing is returned. */
#ifdef PANVK_KBASE_DIAG
      /* this is the return path B.212 doubted. It exists three times
       * (reset-with-quarantine-hold, reset, destroy); validate the command
       * buffer's own list before it is spliced back into the pool's. */
      panvk_kbase_diag_check_pushset_list(&cmdbuf->push_sets, "cmdbuf reset(hold)");
      panvk_kbase_diag_check_pushset_list(&pool->push_sets, "pool before splice(hold)");
#endif
      list_splicetail(&cmdbuf->push_sets, &pool->push_sets);
      list_inithead(&cmdbuf->push_sets);

      for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->utrace.uts); i++) {
         struct u_trace *ut = &cmdbuf->utrace.uts[i];

         u_trace_fini(ut);
         u_trace_init(ut, &dev->utrace.utctx);
      }
      for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->state.cs); i++)
         cs_builder_fini(&cmdbuf->state.cs[i].builder);
      memset(&cmdbuf->state, 0, sizeof(cmdbuf->state));
      init_cs_builders(cmdbuf);
      return;
   }

   panvk_pool_reset(&cmdbuf->cs_pool);
   panvk_pool_reset(&cmdbuf->desc_pool);
   panvk_pool_reset(&cmdbuf->tls_pool);
#ifdef PANVK_KBASE_DIAG
   panvk_kbase_diag_check_pushset_list(&cmdbuf->push_sets, "cmdbuf reset");
   panvk_kbase_diag_check_pushset_list(&pool->push_sets, "pool before splice(reset)");
#endif
   list_splicetail(&cmdbuf->push_sets, &pool->push_sets);
   list_inithead(&cmdbuf->push_sets);

   for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->utrace.uts); i++) {
      struct u_trace *ut = &cmdbuf->utrace.uts[i];
      u_trace_fini(ut);
      u_trace_init(ut, &dev->utrace.utctx);
   }

   for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->state.cs); i++)
      cs_builder_fini(&cmdbuf->state.cs[i].builder);

   memset(&cmdbuf->state, 0, sizeof(cmdbuf->state));
   init_cs_builders(cmdbuf);
}

static void
panvk_destroy_cmdbuf(struct vk_command_buffer *vk_cmdbuf)
{
   struct panvk_cmd_buffer *cmdbuf =
      container_of(vk_cmdbuf, struct panvk_cmd_buffer, vk);
   struct panvk_cmd_pool *pool =
      container_of(vk_cmdbuf->pool, struct panvk_cmd_pool, vk);
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);

   for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->utrace.uts); i++)
      u_trace_fini(&cmdbuf->utrace.uts[i]);

   for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->state.cs); i++)
      cs_builder_fini(&cmdbuf->state.cs[i].builder);

   panvk_per_arch(kbase_w173_quarantine_drop)(cmdbuf);
   panvk_pool_cleanup(&cmdbuf->cs_pool);
   panvk_pool_cleanup(&cmdbuf->desc_pool);
   panvk_pool_cleanup(&cmdbuf->tls_pool);
#ifdef PANVK_KBASE_DIAG
   panvk_kbase_diag_check_pushset_list(&cmdbuf->push_sets, "cmdbuf destroy");
   panvk_kbase_diag_check_pushset_list(&pool->push_sets, "pool before splice(destroy)");
#endif
   list_splicetail(&cmdbuf->push_sets, &pool->push_sets);
   vk_command_buffer_finish(&cmdbuf->vk);
   vk_free(&dev->vk.alloc, cmdbuf);
}

static VkResult
panvk_create_cmdbuf(struct vk_command_pool *vk_pool, VkCommandBufferLevel level,
                    struct vk_command_buffer **cmdbuf_out)
{
   struct panvk_device *device =
      container_of(vk_pool->base.device, struct panvk_device, vk);
   struct panvk_cmd_pool *pool =
      container_of(vk_pool, struct panvk_cmd_pool, vk);
   struct panvk_cmd_buffer *cmdbuf;

   cmdbuf = vk_zalloc(&device->vk.alloc, sizeof(*cmdbuf), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmdbuf)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_buffer_init(
      &pool->vk, &cmdbuf->vk, &panvk_per_arch(cmd_buffer_ops), level);
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, cmdbuf);
      return result;
   }

   list_inithead(&cmdbuf->push_sets);
   cmdbuf->vk.dynamic_graphics_state.vi = &cmdbuf->state.gfx.dynamic.vi;
   cmdbuf->vk.dynamic_graphics_state.ms.sample_locations =
      &cmdbuf->state.gfx.dynamic.sl;

   struct panvk_pool_properties cs_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_WB_MMAP),
      .slab_size = 64 * 1024,
      .label = "Command buffer CS pool",
      .prealloc = false,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->cs_pool, device, &pool->cs_bo_pool, NULL, &cs_pool_props);

   struct panvk_pool_properties desc_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_WB_MMAP),
      .slab_size = 64 * 1024,
      .label = "Command buffer descriptor pool",
      .prealloc = false,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->desc_pool, device, &pool->desc_bo_pool, NULL,
                   &desc_pool_props);

   /* TLS BOs are sized
    * next_pow2(ALIGN(spill,16)) * max_tls_instance_per_core * core_id_range
    * (55 296 slots on this GPU), i.e. tens to hundreds of MB for a single
    * command buffer that spills, and the driver needs one region per command
    * buffer because command buffers may execute concurrently. Bound what the
    * pool keeps cached across resets; the cache is what makes repeat recordings
    * cheap, so keep room for one typical BO. */
   struct panvk_pool_properties tls_pool_props = {
      /* grow-on-fault, like the closed driver. The TLS region is sized
       * for the worst case (every thread slot of every core spilling) but only
       * a few pages are ever touched, so reserving the VA and committing on
       * demand turns ~100 MB per command buffer of *physical* memory into a few
       * pages. See kbase_kmod_bo_alloc() and the measurements. */
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_NO_MMAP) |
         PAN_KMOD_BO_FLAG_ALLOC_ON_FAULT,
      .slab_size = 64 * 1024,
      .label = "TLS pool",
      .prealloc = false,
      .owns_bos = true,
      .needs_locking = false,
      .max_cached_bytes = 256 * 1024 * 1024,
   };
   panvk_pool_init(&cmdbuf->tls_pool, device, &pool->tls_bo_pool, &pool->tls_big_bo_pool,
                   &tls_pool_props);

   for (uint32_t i = 0; i < ARRAY_SIZE(cmdbuf->utrace.uts); i++)
      u_trace_init(&cmdbuf->utrace.uts[i], &device->utrace.utctx);

   init_cs_builders(cmdbuf);
   *cmdbuf_out = &cmdbuf->vk;
   return VK_SUCCESS;
}

const struct vk_command_buffer_ops panvk_per_arch(cmd_buffer_ops) = {
   .create = panvk_create_cmdbuf,
   .reset = panvk_reset_cmdbuf,
   .destroy = panvk_destroy_cmdbuf,
};

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(BeginCommandBuffer)(VkCommandBuffer commandBuffer,
                                   const VkCommandBufferBeginInfo *pBeginInfo)
{ M412_EV_PROLOGUE(PANVK_M412_EV_BEGIN_CMD);
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   vk_command_buffer_begin(&cmdbuf->vk, pBeginInfo);
   cmdbuf->flags = pBeginInfo->flags;

   if (PANVK_DEBUG(FORCE_SIMULTANEOUS)) {
      cmdbuf->flags |= VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      cmdbuf->flags &= ~VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
   }

   panvk_per_arch(cmd_inherit_render_state)(cmdbuf, pBeginInfo);

   if (cmdbuf->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      /* W96: pInheritanceInfo is only required when the secondary will be used
       * inside a render pass (VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT);
       * a legal secondary begun without it has pInheritanceInfo == NULL.  This
       * dereference is only a probe for an *optional* pNext struct, so test the
       * pointer instead of trusting it (W92 hit the SIGSEGV while beginning a
       * plain primary-level secondary).
       */
      const VkCommandBufferInheritanceConditionalRenderingInfoEXT *cond_info =
         pBeginInfo->pInheritanceInfo ?
            vk_find_struct_const(
               pBeginInfo->pInheritanceInfo->pNext,
               COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT) : NULL;

      if (cond_info && cond_info->conditionalRenderingEnable)
         cmdbuf->state.cond_render.inherited = true;
   }

   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++)
      panvk_per_arch(panvk_instr_begin_work)(i, cmdbuf,
                                             PANVK_INSTR_WORK_TYPE_CMDBUF);

   return M412_EV_RET(PANVK_M412_EV_BEGIN_CMD, VK_SUCCESS);
}

static void
panvk_cmd_invalidate_state(struct panvk_cmd_buffer *cmdbuf)
{
   /* From the Vulkan 1.3.275 spec:
    *
    * "...There is one exception to this rule - if the primary command
    * buffer is inside a render pass instance, then the render pass and
    * subpass state is not disturbed by executing secondary command
    * buffers."
    *
    * We need to reset everything EXCEPT the render pass state.
    */
   struct panvk_rendering_state render_save = cmdbuf->state.gfx.render;
   memset(&cmdbuf->state.gfx, 0, sizeof(cmdbuf->state.gfx));
   cmdbuf->state.gfx.render = render_save;

   vk_dynamic_graphics_state_dirty_all(&cmdbuf->vk.dynamic_graphics_state);
   gfx_state_set_all_dirty(cmdbuf);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdExecuteCommands)(VkCommandBuffer commandBuffer,
                                   uint32_t commandBufferCount,
                                   const VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, primary, commandBuffer);

   if (commandBufferCount == 0)
      return;

   /* The secondary streams we are about to splice in can launch jobs on any
    * subqueue, so nothing may still be accumulated when they start. */
   panvk_per_arch(cmd_flush_barrier)(
      primary, BITFIELD_MASK(PANVK_SUBQUEUE_COUNT));

   /* Write out any pending seqno changes to registers before calling
    * secondary command buffers. */
   flush_sync_points(primary);

   for (uint32_t i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(panvk_cmd_buffer, secondary, pCommandBuffers[i]);

      /* make sure the CS context is setup properly
       * to inherit the primary command buffer state
       */
      primary->state.tls.info.tls.size =
         MAX2(primary->state.tls.info.tls.size,
              secondary->state.tls.info.tls.size);
      panvk_per_arch(cmd_prepare_exec_cmd_for_draws)(primary, secondary);

      /* Write the conditional rendering flag into the subqueue context
       * for inherited secondaries. The secondary's draws load from this
       * field and skip when it is zero.
       */
      if (secondary->state.cond_render.inherited) {
         for (uint32_t j = 0; j < ARRAY_SIZE(primary->state.cs); j++) {
            struct cs_builder *sec_b = panvk_get_cs_builder(secondary, j);
            if (cs_is_empty(sec_b))
               continue;

            struct cs_builder *prim_b = panvk_get_cs_builder(primary, j);
            struct cs_index flag_val = cs_scratch_reg32(prim_b, 0);

            /* When the caller itself inherited, the flag is already
             * in the subqueue context from our caller.
             */
            if (primary->state.cond_render.inherited)
               continue;

            if (primary->state.cond_render.enabled) {
               /* Primary has direct conditional rendering, evaluate
                * the predicate and normalize to a 0/non-zero flag.
                */
               struct cs_index pred_addr = cs_scratch_reg64(prim_b, 2);

               cs_move64_to(prim_b, pred_addr,
                            primary->state.cond_render.addr);
               cs_load32_to(prim_b, flag_val, pred_addr, 0);

               if (primary->state.cond_render.exec_cond ==
                   MALI_CS_CONDITION_EQUAL) {
                  /* Inverted: render when pred == 0, so flip. */
                  cs_if(prim_b, MALI_CS_CONDITION_NEQUAL, flag_val)
                     cs_move32_to(prim_b, flag_val, 0);
                  cs_else(prim_b)
                     cs_move32_to(prim_b, flag_val, 1);
               }
            } else {
               /* No conditional rendering active, always render. */
               cs_move32_to(prim_b, flag_val, 1);
            }

            cs_store32(prim_b, flag_val, cs_subqueue_ctx_reg(prim_b),
                       offsetof(struct panvk_cs_subqueue_context,
                                cond_render_flag));
            cs_flush_stores(prim_b);
         }
      }

      for (uint32_t j = 0; j < ARRAY_SIZE(primary->state.cs); j++) {
         struct cs_builder *sec_b = panvk_get_cs_builder(secondary, j);
         assert(cs_is_valid(sec_b));
         if (!cs_is_empty(sec_b)) {
            struct cs_builder *prim_b = panvk_get_cs_builder(primary, j);
            struct cs_index addr = cs_scratch_reg64(prim_b, 0);
            struct cs_index size = cs_scratch_reg32(prim_b, 2);
            cs_move64_to(prim_b, addr, cs_root_chunk_gpu_addr(sec_b));
            cs_move32_to(prim_b, size, cs_root_chunk_size(sec_b));
            cs_call(prim_b, addr, size);
            prim_b->req_resource_mask |= sec_b->req_resource_mask;

            struct u_trace *prim_ut = &primary->utrace.uts[j];
            struct u_trace *sec_ut = &secondary->utrace.uts[j];
            u_trace_clone_append(u_trace_begin_iterator(sec_ut),
                                 u_trace_end_iterator(sec_ut), prim_ut, prim_b,
                                 panvk_per_arch(utrace_copy_buffer));
         }
      }

      /* We need to propagate the suspending state of the secondary command
       * buffer if we want to avoid poisoning the reg file when the secondary
       * command buffer suspended the render pass. */
      primary->state.gfx.render.suspended =
         secondary->state.gfx.render.suspended;

      /* a RENDER_PASS_CONTINUE secondary is a piece of the pass we are
       * inside and its draws were recorded in its own render state, so the
       * primary never saw them. Without this the primary drops the stores of
       * everything the secondary drew and keeps the store of an aliased
       * attachment nobody wrote. "Everything written" would keep that store
       * too, so take the secondary's per-attachment mask; if the two
       * attachment sets do not line up, fall back to "everything". */
      if (secondary->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
          (secondary->flags &
           VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)) {
         struct panvk_rendering_state *s = &secondary->state.gfx.render;
         struct panvk_rendering_state *p = &primary->state.gfx.render;

         p->color_written |= s->color_written;
         if (s->bound_attachments != p->bound_attachments)
            p->color_written |=
               p->bound_attachments & MESA_VK_RP_ATTACHMENT_ANY_COLOR_BITS;
      }

      /* Inherit the occlusion query state so that if the secondary contains
       * begin/end, but the renderpass ends in the primary, the primary can
       * correctly detect that an oq has ended in EndRendering. */
      primary->state.gfx.render.oq = secondary->state.gfx.render.oq;

      /* If the render context we passed to the secondary command buffer got
       * invalidated, reset the FB/tiler descs and treat things as if we
       * suspended the render pass, since those descriptors have been
       * re-emitted by the secondary command buffer already. */
      if (secondary->state.gfx.render.invalidate_inherited_ctx) {
         memset(&primary->state.gfx.render.fbds, 0,
                sizeof(primary->state.gfx.render.fbds));
         primary->state.gfx.render.tiler = 0;
         primary->state.gfx.render.flags |= VK_RENDERING_RESUMING_BIT;
      }
   }

   /* From the Vulkan 1.3.275 spec:
    *
    * "When secondary command buffer(s) are recorded to execute on a
    * primary command buffer, the secondary command buffer inherits no
    * state from the primary command buffer, and all state of the primary
    * command buffer is undefined after an execute secondary command buffer
    * command is recorded. There is one exception to this rule - if the
    * primary command buffer is inside a render pass instance, then the
    * render pass and subpass state is not disturbed by executing secondary
    * command buffers. For state dependent commands (such as draws and
    * dispatches), any state consumed by those commands must not be
    * undefined."
    *
    * Therefore, it's the client's job to reset all the state in the primary
    * after the secondary executes.  However, if we're doing any internal
    * dirty tracking, we may miss the fact that a secondary has messed with
    * GPU state if we don't invalidate all our internal tracking.
    */
   panvk_cmd_invalidate_state(primary);
}

static bool
image_barrier_invalidates_crc(const VkImageMemoryBarrier2 *barrier,
                              const struct panvk_image *image)
{
   if (barrier->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED)
      return true;

   const bool external_acquire =
      barrier->srcQueueFamilyIndex != barrier->dstQueueFamilyIndex &&
      (barrier->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
       barrier->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT);

   if (!external_acquire)
      return false;

   if (image->crc_safe_external)
      return false;

   const VkExternalMemoryAcquireUnmodifiedEXT *unmodified =
      vk_find_struct_const(barrier->pNext,
                           EXTERNAL_MEMORY_ACQUIRE_UNMODIFIED_EXT);

   return !unmodified || !unmodified->acquireUnmodifiedMemory;
}

static uint64_t
panvk_per_arch(image_barrier_crc_header_addr)(
   const VkImageMemoryBarrier2 *barrier)
{
   const VkImageSubresourceRange *range = &barrier->subresourceRange;
   if (range->baseMipLevel != 0)
      return 0;

   if (!(range->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT))
      return 0;

   VK_FROM_HANDLE(panvk_image, image, barrier->image);

   if (!image_barrier_invalidates_crc(barrier, image))
      return 0;

   return panvk_image_plane_crc_header_addr(image);
}

void
panvk_per_arch(collect_crc_invalidation_deps)(const VkDependencyInfo *info,
                                              struct panvk_cs_deps *deps,
                                              uint64_t *crc_addrs)
{
   assert(!deps->crc.addrs);
   assert(!deps->crc.count);

   deps->crc.addrs = crc_addrs;

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *barrier = &info->pImageMemoryBarriers[i];
      uint64_t addr = panvk_per_arch(image_barrier_crc_header_addr)(barrier);

      if (!addr)
         continue;

      bool duplicate = false;
      for (uint32_t j = 0; j < deps->crc.count; j++) {
         duplicate |= crc_addrs[j] == addr;
      }

      if (!duplicate) {
         crc_addrs[deps->crc.count++] = addr;
      }

      struct panvk_sync_scope src = {
         barrier->srcStageMask,
         barrier->srcAccessMask,
      };
      struct panvk_sync_scope dst = {
         barrier->dstStageMask,
         barrier->dstAccessMask,
      };

      normalize_dependency(&src, &dst, barrier->srcQueueFamilyIndex,
                           barrier->dstQueueFamilyIndex);

      deps->crc.src_subqueue_mask |=
         vk_stages_to_subqueue_mask(src.stages, SYNC_SCOPE_FIRST);
      deps->crc.dst_subqueue_mask |=
         vk_stages_to_subqueue_mask(dst.stages, SYNC_SCOPE_SECOND);
   }
}

void
panvk_per_arch(cmd_invalidate_crc)(struct cs_builder *b,
                                   uint64_t crc_header_addr)
{
   if (!crc_header_addr)
      return;

#if PAN_ARCH == 10
   struct cs_index addr = cs_scratch_reg64(b, 0);
   struct cs_index valid = cs_scratch_reg32(b, 2);

   cs_move64_to(b, addr, crc_header_addr);
   cs_move32_to(b, valid, 0);

   cs_store32(b, valid, addr, PAN_CRC_VALID_OFFSET);
#elif PAN_ARCH >= 11
   struct cs_index addr = cs_scratch_reg64(b, 0);
   struct cs_index init = cs_scratch_reg32(b, 2);
   struct cs_index mask = cs_scratch_reg32(b, 3);

   cs_move64_to(b, addr, crc_header_addr);
   cs_load32_to(b, init, addr, PAN_CRC_INIT_OFFSET);

   cs_add_imm32(b, init, init, 1);

   cs_move32_to(b, mask, PAN_CRC_INIT_MASK);
   cs_and32(b, init, init, mask);

   cs_store32(b, init, addr, PAN_CRC_INIT_OFFSET);
#endif

   cs_flush_stores(b);
}
