/*
 * Copyright © 2024 Collabora Ltd.
 * Copyright © 2025 Arm Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_CMD_BUFFER_H
#define PANVK_CMD_BUFFER_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include <stdint.h>

#include "genxml/cs_builder.h"

#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_dispatch.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_push_constant.h"
#include "panvk_queue.h"

#include "vk_command_buffer.h"
#include "vk_synchronization.h"

#include "util/list.h"
#include "util/perf/u_trace.h"

struct panvk_sync_scope {
   VkPipelineStageFlags2 stages;
   VkAccessFlags2 access;
};

#define MAX_VBS 16
#define MAX_RTS 8
#if PAN_ARCH >= 14
#define MAX_LAYERS_PER_TILER_DESC 256
#else
#define MAX_LAYERS_PER_TILER_DESC 8
#endif
#if PAN_ARCH == 10
#define PAN_CRC_VALID_OFFSET  0
#endif
#if PAN_ARCH >= 11
#define PAN_CRC_INIT_OFFSET  0
#define PAN_CRC_INIT_MASK    0xffff
#endif

struct panvk_cs_sync32 {
   uint32_t seqno;
   uint32_t error;
};

struct panvk_cs_sync64 {
   uint64_t seqno;
   uint32_t error;
   uint32_t pad;
};

struct panvk_cs_desc_ringbuf {
   uint64_t syncobj;
   uint64_t ptr;
   uint32_t pos;
   uint32_t pad;
};

enum panvk_incremental_rendering_pass {
   PANVK_IR_FIRST_PASS,
   PANVK_IR_MIDDLE_PASS,
   PANVK_IR_LAST_PASS,
   PANVK_IR_PASS_COUNT
};

#if PAN_ARCH >= 14
/* Framebuffer per-layer state. Keep this structure 64-byte aligned, since
 * we want the adjacent ZS_CRC_EXTENSION and RENDER_TARGET descriptors
 * aligned. */
struct panvk_fb_layer_state {
   /** GPU address to the tiler descriptor. */
   uint64_t tiler;

   /** Frame argument. */
   uint64_t frame_argument;

   /** An instance of Fragment Flags 0. */
   struct mali_fragment_flags_0_packed flags0;

   /** An instance of Fragment Flags 2. */
   struct mali_fragment_flags_2_packed flags2;

   /** Z clear value. */
   uint32_t z_clear;

   /** GPU address to the draw call descriptors. It may be 0. */
   uint64_t dcd_pointer;

   /** GPU address to the ZS_CRC_EXTENSION descriptor. It may be 0. */
   uint64_t dbd_pointer;

   /** GPU address to the RENDER_TARGET descriptors. */
   uint64_t rtd_pointer;
} __attribute__((aligned(64)));
#endif /* PAN_ARCH >= 14 */

static inline uint32_t
get_tiler_oom_handler_idx(bool has_zs_ext, uint32_t rt_count)
{
   assert(rt_count >= 1 && rt_count <= MAX_RTS);
   uint32_t idx = has_zs_ext * MAX_RTS + (rt_count - 1);
   assert(idx < 2 * MAX_RTS);
   return idx;
}

static inline uint32_t
get_fbd_size(bool has_zs_ext, uint32_t rt_count)
{
   assert(rt_count >= 1 && rt_count <= MAX_RTS);
#if PAN_ARCH >= 14
   uint32_t fbd_size = ALIGN_POT(sizeof(struct panvk_fb_layer_state), 64);
#else
   uint32_t fbd_size = pan_size(FRAMEBUFFER);
#endif
   if (has_zs_ext)
      fbd_size += pan_size(ZS_CRC_EXTENSION);
   fbd_size += pan_size(RENDER_TARGET) * rt_count;
   return fbd_size;
}

/* 512k of render descriptors that can be used when
 * VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT is set on the command buffer. */
#define RENDER_DESC_RINGBUF_SIZE (512 * 1024)

/* Helper defines to get specific fields in the tiler_oom_ctx. */
#define TILER_OOM_CTX_FIELD_OFFSET(_name)                                      \
   offsetof(struct panvk_cs_subqueue_context, tiler_oom_ctx._name)

struct panvk_cs_timestamp_query {
   struct cs_single_link_list_node node;
   uint64_t reports;
   uint64_t avail;
};

struct panvk_cs_occlusion_query {
   struct cs_single_link_list_node node;
   uint64_t syncobj;
};

struct panvk_cs_subqueue_context {
   uint64_t syncobjs;
#if PAN_ARCH == 10
   /* must follow syncobjs immediately for cs_load_to */
   uint32_t iter_sb;
#else
   /* The SB Mask Wait this subqueue's current asynchronous job needs, i.e.
    * BIT(entry of the job cs_iter_sb_update_end() last started).  It is
    * written where the job starts and read back where the end of the batch has
    * to put SB Mask Wait to a known value. */
   uint32_t job_sb_mask;
#endif
   uint32_t last_error;
   uint64_t reg_dump_addr;
   /* W44 diagnostic: device address of this subqueue's barrier-wait record slot
    * (see panvk_subqueue::w44_slot).  Zero when PANVK_KBASE_W44 is off.
    */
   uint64_t w44_dump;
   struct {
      struct panvk_cs_desc_ringbuf desc_ringbuf;
      uint64_t tiler_heap;
      uint64_t geom_buf;
      struct cs_single_link_list oq_chain;
      /* Timestamp queries that need to happen after the current rp. */
      struct cs_single_link_list ts_chain;
      struct cs_single_link_list ts_done_chain;
      /* Fields used to pass layer count information from primary cmdbufs to
       * secondary cmdbufs. */
#if PAN_ARCH >= 14
      uint32_t layer_count;
#else
      uint32_t td_count;
      uint32_t last_td_fullscreen_tiler_flags;
#endif
   } render;
   struct {
      uint32_t counter;
      /* Base pointer to regular FBD for layer 0 */
      uint64_t layer_fbd_ptr;
      /* Pointer to scratch FBD used in the event of IR */
      uint64_t ir_scratch_fbd_ptr;
      /* FBD+DBD+RTDs IR descs to be copied to the scratch FBD when
       * IR is triggered.
       */
      uint64_t ir_descs[PANVK_IR_PASS_COUNT];
      uint32_t td_count;
      uint32_t layer_count;

      /* Spill target and final regular target can differ for
       * the same RT index and point to two different images. For CRC tracking,
       * we need to store two CRC header addresses, one for the regular and one
       * for the spill. */
      uint32_t crc_header_addr_count;
      uint64_t crc_header_addrs[PAN_MAX_RTS * 2];
   } tiler_oom_ctx;
   struct {
      struct {
         uint64_t cs;
      } tracebuf;
   } debug;
   /* Non-zero when draws should execute, zero when they should be
    * skipped. Written by the primary before cs_call, read by inherited
    * secondaries at each draw/dispatch.
    */
   uint32_t cond_render_flag;
   /* GPU VA of this queue's breadcrumb slot (PANVK_KBASE_BREADCRUMBS=1).
    * One 16-byte-aligned slot per queue; the value written into it is the last
    * crumb number the stream reached.  It cannot be an immediate inside the
    * command stream, which is recorded before the queue is known, so the stream
    * loads it from here at run time.
    */
   uint64_t crumbs;
   /* W58: six independent "where did this CS get to" marks, one per fixed
    * position inside flush_tiling()'s tiler-finish region.  Written with a
    * single cs_store64 each (base = the subqueue context register, offset =
    * immediate), so there is no load, no LS wait and no sync-unit write --
    * the lightest probe we can build.  Slots are independent on purpose: the
    * stores queue up in the LS unit, so the highest landed slot is where the
    * CS stopped.
    */
   uint64_t w58_mark[6];
   /* W69: three independent "how far into the barrier-signal entry did this CS
    * get" marks, one after each of the three entry waits (the 0xfff8 wait for
    * the source scoreboard slots, the FLUSH_CACHE2 wait, and the two LS waits
    * before the SYNC_ADD64).  Same shape as w58_mark: one wait-free
    * cs_store64 each, 16-byte-aligned, so the highest landed slot says where
    * the CS stopped without perturbing the wait structure.
    */
   uint64_t w69_mark[3] __attribute__((aligned(16)));
} __attribute__((aligned(64)));

struct panvk_cache_flush_info {
   enum mali_cs_flush_mode l2;
   enum mali_cs_flush_mode lsc;
   enum mali_cs_other_flush_mode others;
};

/* Execute CRC state updates on a destination subqueue when possible.
 * Fall back to compute when the destination scope maps to no subqueue.
 */
static inline enum panvk_subqueue_id
panvk_crc_exec_subqueue(uint32_t dst_mask)
{
   return dst_mask ? u_bit_scan(&dst_mask) : PANVK_SUBQUEUE_COMPUTE;
}

struct panvk_cs_crc_deps {
   const uint64_t *addrs;
   uint32_t count;
   uint32_t src_subqueue_mask;
   uint32_t dst_subqueue_mask;
};

/* v13+ performs the "others" invalidation as part of the fragment job itself,
 * so a barrier never asks the fragment subqueue to repeat it. */
#if PAN_ARCH >= 13
#define PANVK_FRAGMENT_NEEDS_OWN_INVALIDATE 0
#else
#define PANVK_FRAGMENT_NEEDS_OWN_INVALIDATE 1
#endif

struct panvk_cs_deps {
   bool needs_fb_barrier;

   struct {
      uint32_t wait_sb_mask;
      struct panvk_cache_flush_info cache_flush;
   } src[PANVK_SUBQUEUE_COUNT];

   struct {
      uint32_t wait_subqueue_mask;
      bool conditional;
      enum mali_cs_condition cond;
      struct cs_index cond_value;
   } dst[PANVK_SUBQUEUE_COUNT];

   struct panvk_cs_crc_deps crc;
};

enum panvk_sb_ids {
   PANVK_SB_LS = 0,
   PANVK_SB_IMM_FLUSH = 0,
   PANVK_SB_DEFERRED_SYNC = 1,
   PANVK_SB_DEFERRED_FLUSH = 2,
#if PAN_ARCH >= 11
   /* 3..9 are the shared-scoreboard semaphores (PANVK_SHARED_SB_* below), so
    * the job slots start after them.  PANVK_SB_ITER_COUNT still describes the
    * arch-10 iterator pool; on v11+ the pool size comes from the device's
    * scoreboard count minus this start and minus the wrapper slot. */
   PANVK_SB_ITER_START = 10,
#else
   PANVK_SB_ITER_START = 3,
#endif
   PANVK_SB_ITER_COUNT = 5,
};

#if PAN_ARCH >= 11
/* One shared-scoreboard entry per cross-subqueue dependency.  This is a
 * dedicated range: none of these entries may ever appear in SB Mask Wait, in
 * SB Mask Stream or in all_iters_mask, so a job entry can never be mistaken
 * for one of these semaphores (or the other way round). */
enum panvk_shared_sb_ids {
   /* The per-pass tiling -> fragment handoff (flush_tiling -> fragment). */
   PANVK_SHARED_SB_TILING_TO_FRAGMENT = 3,
   /* One entry per ordered subqueue pair used by the barrier path. */
   PANVK_SHARED_SB_VT_TO_FRAGMENT,
   PANVK_SHARED_SB_VT_TO_COMPUTE,
   PANVK_SHARED_SB_FRAGMENT_TO_VT,
   PANVK_SHARED_SB_FRAGMENT_TO_COMPUTE,
   PANVK_SHARED_SB_COMPUTE_TO_VT,
   PANVK_SHARED_SB_COMPUTE_TO_FRAGMENT,
};

#define PANVK_SHARED_SB_MASK                                                   \
   BITFIELD_RANGE(PANVK_SHARED_SB_TILING_TO_FRAGMENT,                          \
                  PANVK_SHARED_SB_COMPUTE_TO_FRAGMENT -                        \
                     PANVK_SHARED_SB_TILING_TO_FRAGMENT + 1)

static inline unsigned
panvk_shared_sb_entry(enum panvk_subqueue_id src, enum panvk_subqueue_id dst)
{
   static const uint8_t pairs[PANVK_SUBQUEUE_COUNT][PANVK_SUBQUEUE_COUNT] = {
      [PANVK_SUBQUEUE_VERTEX_TILER] = {
         [PANVK_SUBQUEUE_FRAGMENT] = PANVK_SHARED_SB_VT_TO_FRAGMENT,
         [PANVK_SUBQUEUE_COMPUTE] = PANVK_SHARED_SB_VT_TO_COMPUTE,
      },
      [PANVK_SUBQUEUE_FRAGMENT] = {
         [PANVK_SUBQUEUE_VERTEX_TILER] = PANVK_SHARED_SB_FRAGMENT_TO_VT,
         [PANVK_SUBQUEUE_COMPUTE] = PANVK_SHARED_SB_FRAGMENT_TO_COMPUTE,
      },
      [PANVK_SUBQUEUE_COMPUTE] = {
         [PANVK_SUBQUEUE_VERTEX_TILER] = PANVK_SHARED_SB_COMPUTE_TO_VT,
         [PANVK_SUBQUEUE_FRAGMENT] = PANVK_SHARED_SB_COMPUTE_TO_FRAGMENT,
      },
   };

   assert(src != dst);

   return pairs[src][dst];
}
#endif

#define SB_IMM_MASK     0
#define SB_MASK(nm)     BITFIELD_BIT(PANVK_SB_##nm)
#define SB_ID(nm)       PANVK_SB_##nm
#define SB_ITER(x)      (PANVK_SB_ITER_START + (x))
#define SB_WAIT_ITER(x) BITFIELD_BIT(PANVK_SB_ITER_START + (x))

/* We use different resource registers for different types of compute shader
 * dispatch, to avoid dirtying all the registers when switching from one to
 * the other */
#define PANVK_COMPUTE_SRT     MALI_COMPUTE_SR_SRT_0
#define PANVK_COMPUTE_FAU     MALI_COMPUTE_SR_FAU_0
#define PANVK_COMPUTE_SPD     MALI_COMPUTE_SR_SPD_0
#define PANVK_COMPUTE_TSD     MALI_COMPUTE_SR_TSD_0
#define PANVK_COMPUTE_RES_SEL cs_shader_res_sel(0, 0, 0, 0)

#define PANVK_PRECOMP_SRT     MALI_COMPUTE_SR_SRT_1
#define PANVK_PRECOMP_FAU     MALI_COMPUTE_SR_FAU_1
#define PANVK_PRECOMP_SPD     MALI_COMPUTE_SR_SPD_1
#define PANVK_PRECOMP_TSD     MALI_COMPUTE_SR_TSD_1
#define PANVK_PRECOMP_RES_SEL cs_shader_res_sel(1, 1, 1, 1)

enum panvk_cs_regs {
   /* RUN_IDVS staging regs. */
   PANVK_CS_REG_RUN_IDVS_SR_START = 0,

#if PAN_ARCH >= 12
   PANVK_CS_REG_RUN_IDVS_SR_END = 65,
#elif PAN_ARCH == 11
   PANVK_CS_REG_RUN_IDVS_SR_END = 63,
#else
   PANVK_CS_REG_RUN_IDVS_SR_END = 60,
#endif

#if PAN_ARCH >= 14
   /* RUN_FRAGMENT2 staging regs.
    * SW ABI:
    * - r58:59 contain the pointer to the first tiler descriptor. This is
    * needed to gather completed heap chunks after a run_fragment2.
    */
   PANVK_CS_REG_RUN_FRAGMENT_SR_START = 0,
   PANVK_CS_REG_RUN_FRAGMENT_SR_END = 55,
   PANVK_CS_REG_TILER_DESC_PTR = 58,

   /* RUN_FRAGMENT2 RW staging regs. The rest are initialized to zero at
    * command stream initialization, and should never be touched again. */
   PANVK_CS_REG_RUN_FRAGMENT_SR_RANGE_0_START = 28,
   PANVK_CS_REG_RUN_FRAGMENT_SR_RANGE_0_END = 47,
   PANVK_CS_REG_RUN_FRAGMENT_SR_RANGE_1_START = 52,
   PANVK_CS_REG_RUN_FRAGMENT_SR_RANGE_1_END = 52,
   PANVK_CS_REG_RUN_FRAGMENT_SR_RANGE_2_START = 54,
   PANVK_CS_REG_RUN_FRAGMENT_SR_RANGE_2_END = 55,
#else
   /* RUN_FRAGMENT staging regs.
    * SW ABI:
    * - r58:59 contain the pointer to the first tiler descriptor. This is
    * needed to gather completed heap chunks after a run_fragment.
    */
   PANVK_CS_REG_RUN_FRAGMENT_SR_START = 38,
   PANVK_CS_REG_RUN_FRAGMENT_SR_END = 46,
   PANVK_CS_REG_TILER_DESC_PTR = 58,

   /* RUN_FRAGMENT RW staging regs. The rest are initialized to zero at
    * command stream initialization, and should never be touched again. */
   PANVK_CS_REG_RUN_FRAGMENT_SR_RANGE_0_START = 0,
   PANVK_CS_REG_RUN_FRAGMENT_SR_RANGE_0_END = 43,
#endif

   /* RUN_COMPUTE staging regs. */
   PANVK_CS_REG_RUN_COMPUTE_SR_START = 0,
   PANVK_CS_REG_RUN_COMPUTE_SR_END = 39,

   /* Range of registers that can be used to store temporary data on
    * all queues. Note that some queues have extra space they can use
    * as scratch space.*/
   PANVK_CS_REG_SCRATCH_START = 66,

   /* On v12+, we have 128 registers so that gives us way more space to work with */
#if PAN_ARCH >= 12
   PANVK_CS_REG_SCRATCH_END = 115,

   /* Driver context. */
   PANVK_CS_REG_PROGRESS_SEQNO_START = 116,
   PANVK_CS_REG_PROGRESS_SEQNO_END = 121,
   PANVK_CS_REG_SUBQUEUE_CTX_START = 122,
   PANVK_CS_REG_SUBQUEUE_CTX_END = 123,
#else
   PANVK_CS_REG_SCRATCH_END = 83,

   /* Driver context. */
   PANVK_CS_REG_PROGRESS_SEQNO_START = 84,
   PANVK_CS_REG_PROGRESS_SEQNO_END = 89,
   PANVK_CS_REG_SUBQUEUE_CTX_START = 90,
   PANVK_CS_REG_SUBQUEUE_CTX_END = 91,
#endif
};

#define CS_REG_SCRATCH_COUNT                                                   \
   (PANVK_CS_REG_SCRATCH_END - PANVK_CS_REG_SCRATCH_START + 1)

static inline struct cs_index
cs_scratch_reg_tuple(struct cs_builder *b, unsigned start, unsigned count)
{
   assert(start + count <= CS_REG_SCRATCH_COUNT);
   return cs_reg_tuple(b, PANVK_CS_REG_SCRATCH_START + start, count);
}

static inline struct cs_index
cs_scratch_reg32(struct cs_builder *b, unsigned reg)
{
   return cs_scratch_reg_tuple(b, reg, 1);
}

static inline struct cs_index
cs_scratch_reg64(struct cs_builder *b, unsigned reg)
{
   assert(reg % 2 == 0);
   return cs_scratch_reg_tuple(b, reg, 2);
}

/* The backend places this queue's single crumb slot 2048 bytes into the sync
 * object BO, so from the sync VA panvk already receives it is just sync_va +
 * this offset.
 */
#define KBASE_CRUMB_SLOT_OFFSET 2048


static inline struct cs_index
cs_subqueue_ctx_reg(struct cs_builder *b)
{
   return cs_reg64(b, PANVK_CS_REG_SUBQUEUE_CTX_START);
}

static inline void PRINTFLIKE(2, 3)
   cs_debug_string(struct cs_builder *b, const char *format, ...)
{
   if (PANVK_DEBUG(DUMP) || PANVK_DEBUG(TRACE)) {
      char string_buf[CS_DBG_STR_MAX_LEN];

      va_list ap;
      va_start(ap, format);
      vsnprintf(string_buf, sizeof(string_buf), format, ap);
      va_end(ap);

      cs_dbg_str(b, string_buf);
   }
}

static inline struct cs_index
cs_progress_seqno_reg(struct cs_builder *b, enum panvk_subqueue_id subqueue)
{
   assert(PANVK_CS_REG_PROGRESS_SEQNO_START + (subqueue * 2) <
          PANVK_CS_REG_PROGRESS_SEQNO_END);
   return cs_reg64(b, PANVK_CS_REG_PROGRESS_SEQNO_START + (subqueue * 2));
}

/* Magic values the tiler-finish probes would write into
 * panvk_cs_subqueue_context::w58_mark / ::w69_mark; the DUMP_STREAMS readback in
 * panvk_vX_gpu_queue.c decodes them.
 */
#define PANVK_W58_MARK_MAGIC 0xA580000000000000ull
#define PANVK_W69_MAGIC 0xA690000000000000ull

struct panvk_cs_reg_upd_context {
   reg_perm_cb_t reg_perm;
   struct panvk_cs_reg_upd_context *next;
};

struct panvk_cs_state {
   struct cs_builder builder;

   /* Used to debug register writes in invalid contexts. */
   struct {
      struct panvk_cs_reg_upd_context *upd_ctx_stack;
      reg_perm_cb_t base_perm;
   } reg_access;

   /* Sync point relative to the beginning of the command buffer.
    * Needs to be offset with the subqueue sync point. */
   int32_t relative_sync_point;

   struct cs_tracing_ctx tracing;
};

static inline struct panvk_cs_reg_upd_context *
panvk_cs_reg_ctx_push(struct cs_builder *b,
                      struct panvk_cs_reg_upd_context *ctx,
                      reg_perm_cb_t reg_perm)
{
   struct panvk_cs_state *cs_state =
      container_of(b, struct panvk_cs_state, builder);

   ctx->reg_perm = reg_perm;
   ctx->next = cs_state->reg_access.upd_ctx_stack;
   cs_state->reg_access.upd_ctx_stack = ctx;
   return ctx;
}

static inline void
panvk_cs_reg_ctx_pop(struct cs_builder *b, struct panvk_cs_reg_upd_context *ctx)
{
   struct panvk_cs_state *cs_state =
      container_of(b, struct panvk_cs_state, builder);

   assert(cs_state->reg_access.upd_ctx_stack == ctx);

   cs_state->reg_access.upd_ctx_stack = ctx->next;
}

struct panvk_cs_reg_range {
   unsigned start;
   unsigned end;
};

#define PANVK_CS_REG_RANGE(__name)                                             \
   {                                                                           \
      .start = PANVK_CS_REG_##__name##_START,                                  \
      .end = PANVK_CS_REG_##__name##_END,                                      \
   }

#define panvk_cs_reg_blacklist(__name, ...)                                    \
   static inline enum cs_reg_perm panvk_cs_##__name##_reg_perm(                \
      struct cs_builder *b, unsigned reg)                                      \
   {                                                                           \
      const struct panvk_cs_reg_range ranges[] = {                             \
         __VA_ARGS__,                                                          \
      };                                                                       \
                                                                               \
      for (unsigned i = 0; i < ARRAY_SIZE(ranges); i++) {                      \
         if (reg >= ranges[i].start && reg <= ranges[i].end)                   \
            return CS_REG_RD;                                                  \
      }                                                                        \
                                                                               \
      return CS_REG_RW;                                                        \
   }

panvk_cs_reg_blacklist(vt, PANVK_CS_REG_RANGE(RUN_IDVS_SR),
                       PANVK_CS_REG_RANGE(PROGRESS_SEQNO),
                       PANVK_CS_REG_RANGE(SUBQUEUE_CTX));
panvk_cs_reg_blacklist(frag, PANVK_CS_REG_RANGE(RUN_FRAGMENT_SR),
                       PANVK_CS_REG_RANGE(PROGRESS_SEQNO),
                       PANVK_CS_REG_RANGE(SUBQUEUE_CTX));
panvk_cs_reg_blacklist(compute, PANVK_CS_REG_RANGE(RUN_COMPUTE_SR),
                       PANVK_CS_REG_RANGE(PROGRESS_SEQNO),
                       PANVK_CS_REG_RANGE(SUBQUEUE_CTX));

#define panvk_cs_reg_whitelist(__name, ...)                                    \
   static inline enum cs_reg_perm panvk_cs_##__name##_reg_perm(                \
      struct cs_builder *b, unsigned reg)                                      \
   {                                                                           \
      const struct panvk_cs_reg_range ranges[] = {                             \
         __VA_ARGS__,                                                          \
      };                                                                       \
                                                                               \
      for (unsigned i = 0; i < ARRAY_SIZE(ranges); i++) {                      \
         if (reg >= ranges[i].start && reg <= ranges[i].end)                   \
            return CS_REG_RW;                                                  \
      }                                                                        \
                                                                               \
      return CS_REG_RD;                                                        \
   }

#define panvk_cs_reg_upd_ctx(__b, __name)                                      \
   for (struct panvk_cs_reg_upd_context __reg_upd_ctx,                         \
        *reg_upd_ctxp = panvk_cs_reg_ctx_push(__b, &__reg_upd_ctx,             \
                                              panvk_cs_##__name##_reg_perm);   \
        reg_upd_ctxp;                                                          \
        panvk_cs_reg_ctx_pop(__b, &__reg_upd_ctx), reg_upd_ctxp = NULL)

panvk_cs_reg_whitelist(progress_seqno, PANVK_CS_REG_RANGE(PROGRESS_SEQNO));
#define cs_update_progress_seqno(__b) panvk_cs_reg_upd_ctx(__b, progress_seqno)

panvk_cs_reg_whitelist(compute_ctx, PANVK_CS_REG_RANGE(RUN_COMPUTE_SR));
#define cs_update_compute_ctx(__b) panvk_cs_reg_upd_ctx(__b, compute_ctx)

#if PAN_ARCH >= 14
#define PANVK_RUN_FRAG_SR_WHITELIST_RANGES                                     \
   PANVK_CS_REG_RANGE(RUN_FRAGMENT_SR_RANGE_0),                                \
      PANVK_CS_REG_RANGE(RUN_FRAGMENT_SR_RANGE_1),                             \
      PANVK_CS_REG_RANGE(RUN_FRAGMENT_SR_RANGE_2)
#else
#define PANVK_RUN_FRAG_SR_WHITELIST_RANGES                                     \
   PANVK_CS_REG_RANGE(RUN_FRAGMENT_SR_RANGE_0)
#endif

panvk_cs_reg_whitelist(frag_ctx, PANVK_RUN_FRAG_SR_WHITELIST_RANGES);
#define cs_update_frag_ctx(__b) panvk_cs_reg_upd_ctx(__b, frag_ctx)

panvk_cs_reg_whitelist(vt_ctx, PANVK_CS_REG_RANGE(RUN_IDVS_SR));
#define cs_update_vt_ctx(__b) panvk_cs_reg_upd_ctx(__b, vt_ctx)

panvk_cs_reg_whitelist(cmdbuf_regs, {PANVK_CS_REG_RUN_IDVS_SR_START,
                                     PANVK_CS_REG_SCRATCH_END});
#define cs_update_cmdbuf_regs(__b) panvk_cs_reg_upd_ctx(__b, cmdbuf_regs)

struct panvk_tls_state {
   struct pan_ptr desc;
   struct pan_tls_info info;
   unsigned max_wg_count;
};

struct panvk_cond_render_state {
   bool enabled;
   bool inherited;
   uint64_t addr;
   enum mali_cs_condition exec_cond;
};

struct panvk_cmd_buffer {
   struct vk_command_buffer vk;
   VkCommandBufferUsageFlags flags;
   struct panvk_pool cs_pool;
   struct panvk_pool desc_pool;
   struct panvk_pool tls_pool;
   struct list_head push_sets;

   struct {
      struct u_trace uts[PANVK_SUBQUEUE_COUNT];
   } utrace;

   struct {
      struct panvk_cmd_graphics_state gfx;
      struct panvk_cmd_compute_state compute;
      struct panvk_push_constant_state push_constants;
      struct panvk_cs_state cs[PANVK_SUBQUEUE_COUNT];
      struct panvk_tls_state tls;
      bool contains_timestamp_queries;
      /* R-d: flush_tiling() emitted this pass's handoff increment.  The
       * fragment side only emits its matching decrement when this is set, so
       * a pass without a tiling job never decrements the semaphore. */
      bool tiling_handoff_pending;

      /* Barriers that carry no condition and no CRC invalidation are merged
       * into one union here and emitted once, right before the next job of any
       * subqueue (or at the end of the command buffer).  A run of barriers
       * between two jobs therefore costs one emission, and the INC/DEC pairs
       * still come out matched. */
      struct panvk_cs_deps pending_barrier;
      bool pending_barrier_valid;

      /* One bit per subqueue: a barrier asked for that subqueue's non-coherent
       * read-only caches to be invalidated, and the invalidation was left to
       * that subqueue's next job instead of being emitted at the barrier. */
      uint32_t cache_dirty;

      struct panvk_cond_render_state cond_render;
   } state;
};

VK_DEFINE_HANDLE_CASTS(panvk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

struct panvk_cond_render_ctx {
   bool active;
   struct cs_if_else if_else;
};

static inline struct panvk_cond_render_ctx *
panvk_cond_render_begin(struct panvk_cmd_buffer *cmdbuf, struct cs_builder *b,
                        struct panvk_cond_render_ctx *ctx)
{
   ctx->active =
      cmdbuf->state.cond_render.enabled || cmdbuf->state.cond_render.inherited;

   if (ctx->active) {
      struct cs_index pred_val = cs_scratch_reg32(b, 16);

      if (cmdbuf->state.cond_render.enabled) {
         /* Direct: load predicate from the buffer. */
         struct cs_index pred_addr = cs_scratch_reg64(b, 14);

         cs_move64_to(b, pred_addr, cmdbuf->state.cond_render.addr);
         cs_load32_to(b, pred_val, pred_addr, 0);
         cs_if_start(b, &ctx->if_else, cmdbuf->state.cond_render.exec_cond,
                     pred_val);
      } else {
         /* Inherited: load flag from subqueue context. */
         cs_load32_to(b, pred_val, cs_subqueue_ctx_reg(b),
                      offsetof(struct panvk_cs_subqueue_context,
                               cond_render_flag));
         cs_if_start(b, &ctx->if_else, MALI_CS_CONDITION_NEQUAL, pred_val);
      }
   }

   return ctx;
}

static inline void
panvk_cond_render_end(struct cs_builder *b, struct panvk_cond_render_ctx *ctx)
{
   if (ctx->active)
      cs_if_end(b, &ctx->if_else);
}

/* Wrap GPU commands (draws/dispatches) with conditional rendering.
 * When conditional rendering is inactive, the body executes with zero
 * overhead. When active, the body is wrapped in a cs_if that loads
 * the predicate from the buffer and branches over the commands if
 * the condition says to skip.
 */
#define panvk_cond_render(cmdbuf, b)                                           \
   for (struct panvk_cond_render_ctx __cond_ctx,                               \
        *__cond_p = panvk_cond_render_begin(cmdbuf, b, &__cond_ctx);           \
        __cond_p != NULL; panvk_cond_render_end(b, __cond_p), __cond_p = NULL)

static bool
inherits_render_ctx(struct panvk_cmd_buffer *cmdbuf)
{
   return (cmdbuf->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
           (cmdbuf->flags &
            VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)) ||
          (cmdbuf->state.gfx.render.flags & VK_RENDERING_RESUMING_BIT);
}

static inline struct cs_builder *
panvk_get_cs_builder(struct panvk_cmd_buffer *cmdbuf, uint32_t subqueue)
{
   return &cmdbuf->state.cs[subqueue].builder;
}

static inline struct panvk_descriptor_state *
panvk_cmd_get_desc_state(struct panvk_cmd_buffer *cmdbuf,
                         VkPipelineBindPoint bindpoint)
{
   switch (bindpoint) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      return &cmdbuf->state.gfx.desc_state;

   case VK_PIPELINE_BIND_POINT_COMPUTE:
      return &cmdbuf->state.compute.desc_state;

   default:
      assert(!"Unsupported bind point");
      return NULL;
   }
}

static bool
panvk_cache_flush_is_nop(const struct panvk_cache_flush_info *cache_flush)
{
   return cache_flush->l2 == MALI_CS_FLUSH_MODE_NONE &&
          cache_flush->lsc == MALI_CS_FLUSH_MODE_NONE &&
          cache_flush->others == MALI_CS_OTHER_FLUSH_MODE_NONE;
}

extern const struct vk_command_buffer_ops panvk_per_arch(cmd_buffer_ops);

/* W173 arm Q: chunk quarantine (diagnostic, PANVK_KBASE_W173_CHUNK_QUARANTINE=1). */
bool panvk_per_arch(kbase_w173_quarantine_hold)(struct panvk_cmd_buffer *cmdbuf);
void panvk_per_arch(kbase_w173_quarantine_drain)(void);
void panvk_per_arch(kbase_w173_quarantine_drop)(struct panvk_cmd_buffer *cmdbuf);
void panvk_per_arch(kbase_w173_quarantine_summary)(void);

void panvk_per_arch(cmd_fb_barrier)(struct panvk_cmd_buffer *cmdbuf);

#if PAN_ARCH == 10
/* Match against all possible iter_sb values. The constant iter_sb value for
 * the current match arm is in '__val'. */
#define cs_match_iter_sb(__b, __val, __iter_sb, __scratch)                     \
   cs_match(__b, __iter_sb, __scratch)                                         \
      for (unsigned __val = 0; __val < PANVK_SB_ITER_COUNT; __val++)           \
         cs_case(__b, SB_ITER(__val))
#endif

#if PAN_ARCH >= 11
struct cs_iter_sb_update_ctx {
   struct cs_builder *b;
   uint16_t all_iters_mask;

   struct {
      struct cs_index next_sb;
      struct cs_index sb_mask;
   } regs;
};

static inline struct cs_iter_sb_update_ctx
cs_iter_sb_update_start(struct panvk_cmd_buffer *cmdbuf,
                        enum panvk_subqueue_id subqueue,
                        struct cs_index scratch_regs)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct cs_builder *b = panvk_get_cs_builder(cmdbuf, subqueue);
   struct cs_index next_sb = cs_extract32(b, scratch_regs, 0);
   struct cs_iter_sb_update_ctx ctx = {
      .b = b,
      .all_iters_mask = dev->csf.sb.all_iters_mask,
      .regs = {
         .next_sb = next_sb,
         .sb_mask = cs_extract32(b, scratch_regs, 1),
      },
   };

   cs_next_sb_entry(b, next_sb, MALI_CS_SCOREBOARD_TYPE_ENDPOINT,
                    MALI_CS_NEXT_SB_ENTRY_FORMAT_INDEX);

   return ctx;
}

static inline void
cs_iter_sb_update_end(struct cs_iter_sb_update_ctx *ctx)
{
   struct cs_builder *b = ctx->b;
   struct cs_index next_sb = ctx->regs.next_sb;
   struct cs_index sb_mask = ctx->regs.sb_mask;
   uint16_t all_iters_mask = ctx->all_iters_mask;

   /* Setup indirect scoreboard wait mask now for indirect defer */
   cs_move32_to(b, sb_mask, 0);
   cs_bit_set32(b, sb_mask, sb_mask, next_sb);
   cs_set_state(b, MALI_CS_SET_STATE_TYPE_SB_MASK_WAIT, sb_mask);
   cs_store32(b, sb_mask, cs_subqueue_ctx_reg(b),
              offsetof(struct panvk_cs_subqueue_context, job_sb_mask));
   cs_flush_stores(b);

   /* Prevent direct re-use of the current SB to avoid conflict between
    * wait(current),signal(next) (can't wait on an SB we signal).
    */
   cs_move32_to(b, sb_mask, all_iters_mask);
   cs_bit_clear32(b, sb_mask, sb_mask, next_sb);
   cs_set_state(b, MALI_CS_SET_STATE_TYPE_SB_MASK_STREAM, sb_mask);

   ctx->b = NULL;
}

#define cs_iter_sb_update(__cmdbuf, __subq, __scratch_regs, __upd_ctx)         \
   for (struct cs_iter_sb_update_ctx __upd_ctx =                               \
           cs_iter_sb_update_start(__cmdbuf, __subq, __scratch_regs);          \
        __upd_ctx.b; cs_iter_sb_update_end(&__upd_ctx))

/* Install this subqueue's current job mask as the wait mask of the next
 * indirect deferred operation.  SB Mask Wait is a shared state register that
 * every indirect user consumes, so relying on the value the previous user left
 * there only works until something else (a barrier release, for instance)
 * writes it. */
static inline void
panvk_cs_sb_mask_wait_job(struct cs_builder *b, struct cs_index mask)
{
   cs_load32_to(b, mask, cs_subqueue_ctx_reg(b),
                offsetof(struct panvk_cs_subqueue_context, job_sb_mask));
   /* The load above is asynchronous; consume it only after the LS scoreboard
    * has retired. */
   cs_wait_slots(b, BITFIELD_BIT(b->conf.ls_sb_slot));
   cs_set_state(b, MALI_CS_SET_STATE_TYPE_SB_MASK_WAIT, mask);
}

#else
struct cs_iter_sb_update_ctx {
   struct cs_builder *b;
   uint8_t cur_sb;
   uint8_t next_sb;

   struct {
      struct cs_index next_sb;
      struct cs_index cmp_scratch;
   } regs;
};

static inline struct cs_iter_sb_update_ctx
cs_iter_sb_update_start(struct panvk_cmd_buffer *cmdbuf,
                        enum panvk_subqueue_id subqueue,
                        struct cs_index scratch_regs)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct cs_builder *b = panvk_get_cs_builder(cmdbuf, subqueue);
   struct cs_index next_sb = cs_extract32(b, scratch_regs, 0);
   struct cs_index cmp_scratch = cs_extract32(b, scratch_regs, 1);
   struct cs_iter_sb_update_ctx ctx = {
      .b = b,
      .regs = {
         .next_sb = next_sb,
         .cmp_scratch = cmp_scratch,
      },
   };

   cs_load32_to(b, next_sb, cs_subqueue_ctx_reg(b),
                offsetof(struct panvk_cs_subqueue_context, iter_sb));

   /* Select next scoreboard entry and wrap around if we get past the limit */
   cs_add_imm32(b, next_sb, next_sb, 1);
   cs_add_imm32(b, cmp_scratch, next_sb, -SB_ITER(dev->csf.sb.iter_count));

   cs_if(b, MALI_CS_CONDITION_GEQUAL, cmp_scratch) {
      cs_move32_to(b, next_sb, SB_ITER(0));
   }

   cs_store32(b, next_sb, cs_subqueue_ctx_reg(b),
              offsetof(struct panvk_cs_subqueue_context, iter_sb));
   cs_flush_stores(b);

   return ctx;
}

static inline void
cs_iter_sb_update_end(struct cs_iter_sb_update_ctx *ctx)
{
   ctx->b = NULL;
}

static void
cs_iter_sb_update_first_case(struct cs_iter_sb_update_ctx *ctx)
{
   ctx->cur_sb = PANVK_SB_ITER_COUNT - 1;
   ctx->next_sb = 0;
}

static void
cs_iter_sb_update_next_case(struct cs_iter_sb_update_ctx *ctx)
{
   ctx->cur_sb = (ctx->cur_sb + 1) % PANVK_SB_ITER_COUNT;
   ctx->next_sb++;
}

static inline bool
cs_iter_sb_update_case_preamble(struct cs_iter_sb_update_ctx *ctx)
{
   struct cs_builder *b = ctx->b;

   cs_wait_slot(b, SB_ITER(ctx->next_sb));
   cs_select_endpoint_sb(b, SB_ITER(ctx->next_sb));
   return false;
}

#define cs_iter_sb_update_case(__upd_ctx)                                      \
   cs_case(__upd_ctx.b, SB_ITER(__upd_ctx.next_sb))                            \
      for (bool __done = cs_iter_sb_update_case_preamble(&__upd_ctx); !__done; \
           __done = true)

#define cs_iter_sb_update(__cmdbuf, __subq, __scratch_regs, __upd_ctx)         \
   for (struct cs_iter_sb_update_ctx __upd_ctx =                               \
           cs_iter_sb_update_start(__cmdbuf, __subq, __scratch_regs);          \
        __upd_ctx.b; cs_iter_sb_update_end(&__upd_ctx))                        \
      cs_match((__upd_ctx).b, __upd_ctx.regs.next_sb,                          \
               __upd_ctx.regs.cmp_scratch)                                     \
         for (cs_iter_sb_update_first_case(&__upd_ctx);                        \
              __upd_ctx.next_sb < PANVK_SB_ITER_COUNT;                         \
              cs_iter_sb_update_next_case(&__upd_ctx))                         \
            cs_iter_sb_update_case(__upd_ctx)

#endif

static inline void
cs_next_iter_sb(struct panvk_cmd_buffer *cmdbuf,
                enum panvk_subqueue_id subqueue, struct cs_index scratch_regs)
{
   /* Scoreboard transitions on the fragment subqueue is more complex than just
    * updating the scoreboard slot, so make sure we never hit that path on a
    * fragment subqueue. See issue_fragment_jobs() for more details.
    */
   assert(subqueue != PANVK_SUBQUEUE_FRAGMENT);

   cs_iter_sb_update(cmdbuf, subqueue, scratch_regs, _) {
      /* We only want to move to the new scoreboard, so nothing to do here. */
   }
}

void panvk_per_arch(add_cs_deps)(
   struct panvk_cmd_buffer *cmdbuf,
   const VkDependencyInfo *in,
   struct panvk_cs_deps *out,
   bool is_set_event);

VkResult panvk_per_arch(cmd_prepare_exec_cmd_for_draws)(
   struct panvk_cmd_buffer *primary, struct panvk_cmd_buffer *secondary);

void panvk_per_arch(cmd_inherit_render_state)(
   struct panvk_cmd_buffer *cmdbuf, const VkCommandBufferBeginInfo *pBeginInfo);

static inline void
panvk_per_arch(calculate_task_axis_and_increment)(
   const struct panvk_shader_variant *shader,
   struct panvk_physical_device *phys_dev, const struct pan_compute_dim *wg_dim,
   unsigned *task_axis, unsigned *task_increment)
{
   /* Pick the task_axis and task_increment to maximize thread
    * utilization. */
   const struct pan_kmod_dev_props *props = &phys_dev->kmod.dev->props;
   const unsigned max_thread_cnt =
      pan_compute_max_usable_threads(props, shader->info.work_reg_count);
   const unsigned threads_per_wg = shader->cs.local_size.x *
                                   shader->cs.local_size.y *
                                   shader->cs.local_size.z;
   const unsigned wg_count[3] = {wg_dim->x, wg_dim->y, wg_dim->z};
   const unsigned total_wgs = wg_dim->x * wg_dim->y * wg_dim->z;
   const unsigned total_cores = util_bitcount64(phys_dev->compute_core_mask);
   /* Split workgroups among cores evenly. */
   const unsigned wgs_per_core = DIV_ROUND_UP(total_wgs, total_cores);
   unsigned threads_per_task;
   unsigned wgs_per_task;

   if (!total_wgs) {
      *task_axis = MALI_TASK_AXIS_X;
      *task_increment = 1;
      return;
   }

   /* We used to maximize threads_per_task, but that is ideal when the system
    * has a single gpu client. When there are multiple gpu clients, we want
    * smaller threads_per_task such that cores can be more fairly shared among
    * the clients.
    */
   threads_per_task = DIV_ROUND_UP(max_thread_cnt, props->max_tasks_per_core);

   wgs_per_task = threads_per_task / threads_per_wg;
   wgs_per_task = CLAMP(wgs_per_task, 1, wgs_per_core);

   *task_axis = MALI_TASK_AXIS_X;
   *task_increment = wgs_per_task;
   for (unsigned i = 0; i < 2; i++) {
      if (*task_increment <= wg_count[i])
         break;

      (*task_axis)++;
      *task_increment /= wg_count[i];
   }

   assert(*task_axis <= MALI_TASK_AXIS_Z);
   assert(*task_increment > 0);
}

void panvk_per_arch(cmd_dispatch_shader)(
   struct panvk_cmd_buffer *cmdbuf,
   const struct panvk_shader_variant *cs,
   const struct panvk_shader_desc_state *cs_desc_state,
   uint64_t push_uniforms, uint64_t tsd,
   const struct panvk_dispatch_info *info);

static VkPipelineStageFlags2
panvk_get_subqueue_stages(enum panvk_subqueue_id subqueue)
{
   switch (subqueue) {
   case PANVK_SUBQUEUE_VERTEX_TILER:
      return VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
             VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
             VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
             VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
             VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
   case PANVK_SUBQUEUE_FRAGMENT:
      return VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
             VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
             VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
             VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
             VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT |
             VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
             VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
   case PANVK_SUBQUEUE_COMPUTE:
      return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
             VK_PIPELINE_STAGE_2_COPY_BIT |
             VK_PIPELINE_STAGE_2_COPY_INDIRECT_BIT_KHR |
             VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
   default:
      UNREACHABLE("Invalid subqueue id");
   }
}

/* Hint for vk_stages_to_subqueue_mask if stages refer to first or second
 * synchronization scope
 */
enum sync_scope {
   /* First scope (sometimes called 'source' in Vulkan)
    * is the first stage(s) of an execution dependency chain.
    */
   SYNC_SCOPE_FIRST,
   /* Second scope (sometimes called 'destination' in Vulkan)
    * is the second stage(s) of an execution dependency chain.
    */
   SYNC_SCOPE_SECOND,
};

static uint32_t
vk_stages_to_subqueue_mask(VkPipelineStageFlags2 vk_stages,
                           enum sync_scope scope)
{
   /* Handle other compound stages by expanding. */
   switch (scope) {
   case SYNC_SCOPE_FIRST:
      vk_stages = vk_expand_src_stage_flags2(vk_stages);
      break;
   case SYNC_SCOPE_SECOND:
      vk_stages = vk_expand_dst_stage_flags2(vk_stages);
      break;
   default:
      UNREACHABLE("Invalid sync_scope");
   }

   VkPipelineStageFlags2 flags[PANVK_SUBQUEUE_COUNT];
   for (uint32_t sq = 0; sq < PANVK_SUBQUEUE_COUNT; ++sq)
      flags[sq] = panvk_get_subqueue_stages(sq);

   uint32_t result = 0;
   if (flags[PANVK_SUBQUEUE_VERTEX_TILER] & vk_stages)
      result |= BITFIELD_BIT(PANVK_SUBQUEUE_VERTEX_TILER);

   if (flags[PANVK_SUBQUEUE_FRAGMENT] & vk_stages)
      result |= BITFIELD_BIT(PANVK_SUBQUEUE_FRAGMENT);

   if (flags[PANVK_SUBQUEUE_COMPUTE] & vk_stages)
      result |= BITFIELD_BIT(PANVK_SUBQUEUE_COMPUTE);

   return result;
}

void panvk_per_arch(emit_barrier)(struct panvk_cmd_buffer *cmdbuf,
                                  struct panvk_cs_deps deps);

/* Flush what some subqueue owes the command stream before it issues its next
 * job: the merged barrier union first, then the cache invalidations that were
 * left to the consumer.  `subqueues` is the mask of subqueues about to run. */
void panvk_per_arch(cmd_flush_barrier_union)(struct panvk_cmd_buffer *cmdbuf);
void panvk_per_arch(cmd_flush_barrier)(struct panvk_cmd_buffer *cmdbuf,
                                       uint32_t subqueues);
/* The same, but the mask is decided inside, after the union has raised the
 * dirty bits: `always` subqueues consume theirs, `readers` consume theirs only
 * when this job's shader reads through the texture unit, and a subqueue that
 * does not consume keeps its bit for the next reader (or for the end of the
 * command buffer). */
void panvk_per_arch(cmd_flush_barrier_for)(struct panvk_cmd_buffer *cmdbuf,
                                           uint32_t always, uint32_t readers,
                                           bool reads_tex_unit);

#if PAN_ARCH >= 14
static inline void
cs_emit_layer_fragment_state(struct cs_builder *b, struct cs_index fbd_ptr)
{
   /* Emit the dynamic fragment state. This state may change per-layer. */

   cs_load32_to(b, cs_sr_reg32(b, FRAGMENT, FLAGS_0), fbd_ptr,
                offsetof(struct panvk_fb_layer_state, flags0));
   cs_load32_to(b, cs_sr_reg32(b, FRAGMENT, FLAGS_2), fbd_ptr,
                offsetof(struct panvk_fb_layer_state, flags2));
   cs_load32_to(b, cs_sr_reg32(b, FRAGMENT, Z_CLEAR), fbd_ptr,
                offsetof(struct panvk_fb_layer_state, z_clear));
   cs_load64_to(b, cs_sr_reg64(b, FRAGMENT, TILER_DESCRIPTOR_POINTER), fbd_ptr,
                offsetof(struct panvk_fb_layer_state, tiler));
   cs_load64_to(b, cs_sr_reg64(b, FRAGMENT, RTD_POINTER), fbd_ptr,
                offsetof(struct panvk_fb_layer_state, rtd_pointer));
   cs_load64_to(b, cs_sr_reg64(b, FRAGMENT, DBD_POINTER), fbd_ptr,
                offsetof(struct panvk_fb_layer_state, dbd_pointer));
   cs_load64_to(b, cs_sr_reg64(b, FRAGMENT, FRAME_ARG), fbd_ptr,
                offsetof(struct panvk_fb_layer_state, frame_argument));
   cs_load64_to(b, cs_sr_reg64(b, FRAGMENT, FRAME_SHADER_DCD_POINTER), fbd_ptr,
                offsetof(struct panvk_fb_layer_state, dcd_pointer));
}
#endif /* PAN_ARCH >= 14 */

void panvk_per_arch(collect_crc_invalidation_deps)(const VkDependencyInfo *info,
                                                   struct panvk_cs_deps *deps,
                                                   uint64_t *crc_addrs);
void panvk_per_arch(cmd_invalidate_crc)(struct cs_builder *b,
                                        uint64_t crc_header_addr);


#ifdef PANVK_KBASE_DIAG
/* frame capture (defined in csf/panvk_vX_cmd_draw.c). A frame ends at
 * the next queue submit, so the capture window is closed from there. */
struct panvk_device;
void panvk_per_arch(panvk_diag_capture_pass)(struct panvk_cmd_buffer *cmdbuf,
                                              struct panvk_device *dev);
void panvk_per_arch(panvk_diag_notify_submit)(void);
#endif

#endif /* PANVK_CMD_BUFFER_H */

/* ==========================================================================
 * step 2-cap ("tex"): the per-draw capture hooks.
 *
 * APPENDED AFTER THE INCLUDE GUARD ON PURPOSE -- see the note on the 
 * 1d block in panvk_physical_device.h: with -DPANVK_KBASE_DIAG off not one
 * source line may move, so every definition of this step is appended after the
 * last line of its file and every call site is a 1:1 line replacement.
 *
 * Definitions live at the end of csf/panvk_vX_cmd_draw.c (per arch, like the
 * capture they extend) so they can read the capture state g_dcap.
 * ========================================================================== */
#ifndef PANVK_M412_2CAP_CSF_H
#define PANVK_M412_2CAP_CSF_H

#ifdef PANVK_KBASE_DIAG
struct panvk_cmd_buffer;
struct panvk_draw_info;

/* Called at the top of panvk_cmd_draw(): opens the capture window on the first
 * draw of the captured frame and records this draw's sampled textures. */
void panvk_per_arch(panvk_m412_cap_draw)(struct panvk_cmd_buffer *cmdbuf,
                                          const struct panvk_draw_info *draw);

/* Called at the end of panvk_diag_add(): indexes the attachment record written
 * into g_dcap.imgs[] so the extra meta fields can find it again. */
void panvk_per_arch(panvk_m412_cap_att_note)(unsigned idx, unsigned pass,
                                             unsigned att);

/* Called at the end of panvk_diag_capture_pass(): a real, process-global
 * render-pass sequence number, so "p10..p13 are four passes of one frame" and
 * "p10..p13 are the same pass of four frames" can be told apart. */
void panvk_per_arch(panvk_m412_cap_pass_note)(unsigned pass);

/* Called from panvk_diag_notify_submit(): the queue-submit counter that is the
 * frame index reported in every meta of the capture. */
void panvk_per_arch(panvk_m412_cap_note_submit)(void);

/* Called at the end of panvk_diag_write_files(): writes the per-draw metas and
 * texture dumps, appends the extra attachment fields, the frame.txt summary and
 * the process VkImage histogram. */
void panvk_per_arch(panvk_m412_cap_extra_meta)(void);

#define M412CAP_DRAW_HOOK(cmdbuf, draw)                                        \
   panvk_per_arch(panvk_m412_cap_draw)((cmdbuf), (draw))
#define M412CAP_ATT_NOTE(idx, pass, att)                                       \
   panvk_per_arch(panvk_m412_cap_att_note)((idx), (pass), (att))
#define M412CAP_PASS_NOTE(pass) panvk_per_arch(panvk_m412_cap_pass_note)((pass))
#define M412CAP_NOTE_SUBMIT() panvk_per_arch(panvk_m412_cap_note_submit)()
#define M412CAP_EXTRA_META() panvk_per_arch(panvk_m412_cap_extra_meta)()
#else
#define M412CAP_DRAW_HOOK(cmdbuf, draw) do { } while (0)
#define M412CAP_ATT_NOTE(idx, pass, att) do { } while (0)
#define M412CAP_PASS_NOTE(pass) do { } while (0)
#define M412CAP_NOTE_SUBMIT() do { } while (0)
#define M412CAP_EXTRA_META() do { } while (0)
#endif /* PANVK_KBASE_DIAG */

#endif /* PANVK_M412_2CAP_CSF_H */
