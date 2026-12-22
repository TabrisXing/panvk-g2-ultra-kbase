/*
 * Copyright © 2024 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "util/bitset.h"
#include "util/macros.h"

/* how many FAU slots are staged in local memory before the one copy to
 * the (write-combined) GPU mapping. Larger shaders fall back to writing the
 * mapping directly.
 */
#define PANVK_FAU_STAGING_SLOTS 64


#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_entrypoints.h"

/* ================= push-uniform diagnostic census ====================
 *
 * Off unless PANVK_KBASE_PU_CENSUS is set (1 = aggregate dump at exit,
 * 2 = also one line per command buffer). It measures, per prepare_push_uniforms
 * call: the allocation size, the slots written per source (sysval / user push
 * constant / shader immediate), how many bytes differ from the *previous* call
 * of the same stage (i.e. what actually changed between two draws), and which
 * dirty bits and which sysval FAUs caused the call.
 */
#define PU_MAX_WATCH 24

static struct {
   int on;
   int verbose;
   int registered;
   unsigned stage;                 /* stage of the call in progress */
   uint64_t calls[3];
   uint64_t calls_zero_fau[3];     /* shader has no FAU at all */
   uint64_t frames;
   uint64_t alloc_bytes;
   uint64_t written_bytes;
   uint64_t slots_sysval;
   uint64_t slots_pushconst;
   uint64_t slots_imm;
   uint64_t repeat_total;
   uint64_t diff_calls, identical_calls, diff_bytes, diff_bytes_total;
   uint64_t diff_hist[16];         /* 0, 1-63, 64-127,... bytes changed */
   uint64_t dirty_gfx[64];         /* histogram of gfx_bits */
   uint64_t dirty_dyn[64];         /* histogram of dyn_bits */
   uint64_t sv_calls, sv_count_total, sv_highest_max;
   uint64_t imm_on_written, imm_on_unwritten, first_unwritten_bytes;
   uint64_t sv_mask_lo_or;
   uint64_t sv_hist[65];           /* dirty sysval count histogram */
   uint64_t sv_mask_hist[8];       /* histogram of the low-64 mask, bucketed */
   uint64_t per_frame_calls[3];
   struct {
      const char *name;
      unsigned start, end;
   } watch[PU_MAX_WATCH];
   unsigned nwatch;
} g_pu = { .on = -1 };

static uint64_t *g_pu_last[3];
static unsigned g_pu_last_bytes[3];

int
panvk_per_arch(pu_census_on)(void)
{
   if (g_pu.on < 0) {
      const char *e = NULL; /* PANVK_KBASE_PU_CENSUS is deleted */
      g_pu.on = (e && *e && *e != '0') ? ((e[0] == '2') ? 2 : 1) : 0;
   }
   return g_pu.on;
}

static void
panvk_pu_census_dump(void)
{
   if (panvk_per_arch(pu_census_on)() <= 0)
      return;
   /* The ICD carries one copy of this file per arch; only the arch the device
    * actually drives has counters, so the other seven stay silent. */
   if (g_pu.frames == 0 && g_pu.calls[0] == 0 && g_pu.calls[1] == 0 &&
       g_pu.calls[2] == 0)
      return;
   fprintf(stderr, "M318 PUCENSUS frames=%llu on=%d\n",
           (unsigned long long)g_pu.frames, g_pu.on);
   static const char *sn[3] = { "vs", "fs", "cs" };
   for (unsigned s = 0; s < 3; s++) {
      fprintf(stderr, "M318 PUCENSUS stage=%s calls=%llu zero_fau=%llu "
                      "per_frame=%.2f\n",
              sn[s], (unsigned long long)g_pu.calls[s],
              (unsigned long long)g_pu.calls_zero_fau[s],
              g_pu.frames ? (double)g_pu.calls[s] / (double)g_pu.frames : 0.0);
   }
   fprintf(stderr, "M318 PUCENSUS bytes alloc=%llu written=%llu "
                   "slots sysval=%llu pushconst=%llu imm=%llu repeats=%llu\n",
           (unsigned long long)g_pu.alloc_bytes,
           (unsigned long long)g_pu.written_bytes,
           (unsigned long long)g_pu.slots_sysval,
           (unsigned long long)g_pu.slots_pushconst,
           (unsigned long long)g_pu.slots_imm,
           (unsigned long long)g_pu.repeat_total);
   fprintf(stderr, "M318 PUCENSUS imm_patch written_slot=%llu unwritten_slot=%llu\n",
           (unsigned long long)g_pu.imm_on_written,
           (unsigned long long)g_pu.imm_on_unwritten);
   fprintf(stderr, "M318 PUCENSUS content diff_calls=%llu identical=%llu "
                   "diff_bytes=%llu of_total=%llu (%.2f%%)\n",
           (unsigned long long)g_pu.diff_calls,
           (unsigned long long)g_pu.identical_calls,
           (unsigned long long)g_pu.diff_bytes,
           (unsigned long long)g_pu.diff_bytes_total,
           g_pu.diff_bytes_total
              ? 100.0 * (double)g_pu.diff_bytes / (double)g_pu.diff_bytes_total
              : 0.0);
   fprintf(stderr, "M318 PUCENSUS diff_hist:");
   for (unsigned i = 0; i < 16; i++)
      fprintf(stderr, " %llu", (unsigned long long)g_pu.diff_hist[i]);
   fprintf(stderr, "  (buckets: 0, 1-63, 64-127, ... bytes)\n");
   fprintf(stderr, "M318 PUCENSUS dirty_gfx:");
   for (unsigned i = 0; i < 64; i++)
      if (g_pu.dirty_gfx[i])
         fprintf(stderr, " 0x%02x=%llu", i, (unsigned long long)g_pu.dirty_gfx[i]);
   fprintf(stderr, "\nM318 PUCENSUS dirty_dyn:");
   for (unsigned i = 0; i < 64; i++)
      if (g_pu.dirty_dyn[i])
         fprintf(stderr, " 0x%02x=%llu", i, (unsigned long long)g_pu.dirty_dyn[i]);
   fprintf(stderr, "\nM318 PUCENSUS sysvals calls=%llu count_total=%llu "
                   "highest_max=%llu mask_lo_or=0x%llx\n",
           (unsigned long long)g_pu.sv_calls,
           (unsigned long long)g_pu.sv_count_total,
           (unsigned long long)g_pu.sv_highest_max,
           (unsigned long long)g_pu.sv_mask_lo_or);
   fprintf(stderr, "M318 PUCENSUS sv_count_hist:");
   for (unsigned i = 0; i <= 64; i++)
      if (g_pu.sv_hist[i])
         fprintf(stderr, " %u=%llu", i, (unsigned long long)g_pu.sv_hist[i]);
   fprintf(stderr, "\nM318 PUCENSUS sv_watch:");
   for (unsigned i = 0; i < g_pu.nwatch; i++) {
      unsigned lo = g_pu.watch[i].start, hi = g_pu.watch[i].end;
      bool hit = false;
      for (unsigned b = lo; b < hi && b < 64; b++)
         if (g_pu.sv_mask_lo_or & (1ull << b))
            hit = true;
      fprintf(stderr, " %s[%u,%u)%s", g_pu.watch[i].name, lo, hi,
              hit ? "*" : "");
   }
   fprintf(stderr, "\n");
}

void
panvk_per_arch(pu_census_enter)(unsigned stage, unsigned gfx_bits, unsigned dyn_bits)
{
   if (panvk_per_arch(pu_census_on)() <= 0) {
      g_pu.stage = stage;
      return;
   }
   if (!g_pu.registered) {
      g_pu.registered = 1;
      atexit(panvk_pu_census_dump);
   }
   g_pu.stage = stage;
   g_pu.dirty_gfx[gfx_bits & 63]++;
   g_pu.dirty_dyn[dyn_bits & 63]++;
}

void
panvk_per_arch(pu_census_sysvals)(unsigned stage, uint64_t mask_lo, unsigned highest,
                        unsigned count)
{
   if (panvk_per_arch(pu_census_on)() <= 0)
      return;
   (void)stage;
   if (count) {
      g_pu.sv_calls++;
      g_pu.sv_count_total += count;
      if (highest > g_pu.sv_highest_max)
         g_pu.sv_highest_max = highest;
      g_pu.sv_mask_lo_or |= mask_lo;
      g_pu.sv_hist[count > 64 ? 64 : count]++;
   }
}

void
panvk_per_arch(pu_census_sysvals_bs)(unsigned stage, const void *bitset, unsigned nbits)
{
   if (panvk_per_arch(pu_census_on)() <= 0)
      return;
   const BITSET_WORD *bs = (const BITSET_WORD *)bitset;
   uint64_t lo = 0;
   unsigned w;
   unsigned highest = 0, count = 0;
   BITSET_FOREACH_SET(w, bs, nbits) {
      if (w < 64)
         lo |= 1ull << w;
      if (w + 1 > highest)
         highest = w + 1;
      count++;
   }
   panvk_per_arch(pu_census_sysvals)(stage, lo, highest, count);
}

void
panvk_per_arch(pu_census_sysval_name)(const char *name, unsigned start, unsigned end)
{
   if (panvk_per_arch(pu_census_on)() <= 0 || g_pu.nwatch >= PU_MAX_WATCH)
      return;
   g_pu.watch[g_pu.nwatch].name = name;
   g_pu.watch[g_pu.nwatch].start = start;
   g_pu.watch[g_pu.nwatch].end = end;
   g_pu.nwatch++;
}

void
panvk_per_arch(pu_census_frame)(void)
{
   if (panvk_per_arch(pu_census_on)() <= 0)
      return;
   g_pu.frames++;
   if (g_pu.on >= 2) {
      fprintf(stderr, "M318 PUCENSUS frame=%llu vs=%llu fs=%llu cs=%llu "
                      "written=%llu diff=%llu\n",
              (unsigned long long)g_pu.frames,
              (unsigned long long)(g_pu.calls[0] - g_pu.per_frame_calls[0]),
              (unsigned long long)(g_pu.calls[1] - g_pu.per_frame_calls[1]),
              (unsigned long long)(g_pu.calls[2] - g_pu.per_frame_calls[2]),
              (unsigned long long)g_pu.written_bytes,
              (unsigned long long)g_pu.diff_bytes);
   }
   for (unsigned s = 0; s < 3; s++)
      g_pu.per_frame_calls[s] = g_pu.calls[s];
}

static VkResult
prepare_push_uniforms(struct panvk_cmd_buffer *cmdbuf,
                      const struct panvk_shader_variant *shader,
                      struct pan_ptr *push_uniforms, uint32_t repeat_count,
                      uint64_t *sysvals)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const bool census = panvk_per_arch(pu_census_on)() > 0;
   const unsigned stage = g_pu.stage;

   if (!shader->fau.total_count) {
      push_uniforms->cpu = NULL;
      push_uniforms->gpu = 0;
      if (census && stage < 3)
         g_pu.calls_zero_fau[stage]++;
      return VK_SUCCESS;
   }

   *push_uniforms = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, shader->fau.total_count * sizeof(uint64_t) * repeat_count,
      sizeof(uint64_t));

   if (!push_uniforms->gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct panvk_common_sysvals_inner common_inner = {
      .printf_buffer_address = dev->printf.bo->addr.dev,
#if PAN_ARCH < 9
      .constant_data = panvk_priv_mem_dev_addr(shader->data_mem),
#endif
   };
   uint64_t *common = (uint64_t *)&common_inner;

   uint64_t *push_consts = cmdbuf->state.push_constants.data;
   const struct pan_fau_layout *fau = &shader->info.fau;
   uint32_t w;

   /* The FAU block goes to a GPU mapping whose CPU view is write-combined
    * (kbase leaves BASE_MEM_CACHED_CPU clear, so the kernel maps it with
    * pgprot_writecombine()), where a read costs hundreds of nanoseconds while a
    * write is buffered.  The immediate patch below is a read-modify-write of a
    * slot, so assemble the block in local memory and copy it out once.  A FAU
    * block is a handful of slots in practice; larger shaders keep the direct
    * path, which is merely slower, not wrong.
    */
   uint64_t staged[PANVK_FAU_STAGING_SLOTS];
   const unsigned nslots = shader->fau.total_count * repeat_count;
   uint64_t *faus = nslots <= ARRAY_SIZE(staged) ? staged : push_uniforms->cpu;

   if (faus == staged)
      memset(staged, 0, nslots * sizeof(uint64_t));

   unsigned n_sysval = 0, n_pushconst = 0, n_imm = 0;

   for (uint32_t r = 0; r < repeat_count; r++) {
      /* Each repeat owns its own contiguous block of total_count slots. */
      uint64_t *repeat_faus = faus + r * shader->fau.total_count;
      uint32_t fau_idx = 0;

      common_inner.push_uniforms =
         push_uniforms->gpu + r * shader->fau.total_count * sizeof(uint64_t);

      /* After packing, the sysvals come first, followed by the user push
       * constants. The ordering is encoded shader side, so don't re-order
       * these loops. */
      BITSET_FOREACH_SET(w, shader->fau.used_sysvals, MAX_SYSVAL_FAUS) {
         if (w >= SYSVALS_COMMON_START && w < SYSVALS_COMMON_END)
            repeat_faus[fau_idx++] = common[w - SYSVALS_COMMON_START];
         else
            repeat_faus[fau_idx++] = sysvals[w];
         n_sysval++;
      }

      BITSET_FOREACH_SET(w, shader->fau.used_push_consts, MAX_PUSH_CONST_FAUS)
         repeat_faus[fau_idx++] = push_consts[w], n_pushconst++;

      assert(fau_idx <= shader->fau.total_count);

      pan_fau_foreach_imm(fau, i) {
         bool hi = (i & 1) != 0;
         unsigned idx = i / 2;
         assert(fau_idx <= idx && idx < shader->fau.total_count);

         /* diagnostic: does this patch hit a slot the loops above
          * already wrote (a true read-modify-write), or a slot that was never
          * written (where the current code preserves stale pool bytes)? */
         if (census) {
            if (idx < fau_idx)
               g_pu.imm_on_written++;
            else
               g_pu.imm_on_unwritten++;
         }

         repeat_faus[idx] =
            (repeat_faus[idx] & ((uint64_t)UINT32_MAX << (32 * !hi))) |
            ((uint64_t)fau->words[i].constant << (32 * hi));
         n_imm++;
      }
   }

   if (faus == staged && nslots)
      memcpy(push_uniforms->cpu, staged, nslots * sizeof(uint64_t));

   if (census && stage < 3) {
      const unsigned bytes = shader->fau.total_count * sizeof(uint64_t) * repeat_count;

      g_pu.calls[stage]++;
      g_pu.repeat_total += repeat_count;
      g_pu.alloc_bytes += bytes;
      g_pu.written_bytes += bytes;
      g_pu.slots_sysval += n_sysval;
      g_pu.slots_pushconst += n_pushconst;
      g_pu.slots_imm += n_imm;

      /* What changed since the previous call of this same stage? This is the
       * number the report needs: how many of the bytes we just wrote are
       * new, when the w179 workload only moves the viewport between two draws.
       */
      if (g_pu_last[stage] && g_pu_last_bytes[stage] == bytes) {
         const uint8_t *a = (const uint8_t *)faus;
         const uint8_t *b = (const uint8_t *)g_pu_last[stage];
         unsigned diff = 0;
         for (unsigned i = 0; i < bytes; i++)
            diff += (a[i] != b[i]);
         g_pu.diff_calls++;
         g_pu.diff_bytes += diff;
         g_pu.diff_bytes_total += bytes;
         if (!diff)
            g_pu.identical_calls++;
         g_pu.diff_hist[diff == 0 ? 0 : MIN2(1 + diff / 64, 15)]++;
      }
      if (!g_pu_last[stage] || g_pu_last_bytes[stage] != bytes) {
         free(g_pu_last[stage]);
         g_pu_last[stage] = malloc(bytes);
         g_pu_last_bytes[stage] = bytes;
      }
      if (g_pu_last[stage])
         memcpy(g_pu_last[stage], faus, bytes);
   }

   return VK_SUCCESS;
}

VkResult
panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *shader,
   struct pan_ptr *push_uniforms, uint32_t repeat_count)
{
   return prepare_push_uniforms(cmdbuf, shader, push_uniforms, repeat_count,
                                (uint64_t *)&cmdbuf->state.gfx.sysvals);
}

VkResult
panvk_per_arch(cmd_prepare_compute_push_uniforms)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *shader,
   struct pan_ptr *push_uniforms)
{
   return prepare_push_uniforms(cmdbuf, shader, push_uniforms, 1,
                                (uint64_t *)&cmdbuf->state.compute.sysvals);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdPushConstants2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_VERTEX_BIT)
      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_FRAGMENT_BIT)
      gfx_state_set_dirty(cmdbuf, FS_PUSH_UNIFORMS);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      compute_state_set_dirty(cmdbuf, PUSH_UNIFORMS);

   uint8_t *data =
      (uint8_t *)cmdbuf->state.push_constants.data + pPushConstantsInfo->offset;

   memcpy(data, pPushConstantsInfo->pValues, pPushConstantsInfo->size);
}
