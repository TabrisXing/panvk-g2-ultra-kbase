/*
 * Copyright © 2024 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_CMD_PUSH_CONSTANT_H
#define PANVK_CMD_PUSH_CONSTANT_H

#include <stdint.h>

#include "genxml/gen_macros.h"

struct panvk_cmd_buffer;
struct panvk_shader_variant;

#define MAX_PUSH_CONSTANTS_SIZE 256

struct panvk_push_constant_state {
   uint64_t data[MAX_PUSH_CONSTANTS_SIZE / sizeof(uint64_t)];
};

VkResult panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *shader,
   struct pan_ptr *push_uniforms, uint32_t repeat_count);

VkResult panvk_per_arch(cmd_prepare_compute_push_uniforms)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *shader,
   struct pan_ptr *push_uniforms);

/* ---- diagnostic counters (off unless PANVK_KBASE_PU_CENSUS is set) ----
 *
 * The counters answer "what does prepare_push_uniforms do per draw, how many
 * bytes does it write, and how much of that is a recompute of state that did
 * not change since the previous draw". Nothing here is on the default path:
 * every entry point returns immediately when the env var is unset, and no
 * counter is read outside the dump.
 *
 * stage: 0 = vertex, 1 = fragment, 2 = compute
 * gfx_bits / dyn_bits: small masks built at the call site (see cmd_draw.c)
 * dirty_sysvals: the FAU mask cmd_prepare_draw_sysvals produced, as a
 * 64-bit prefix plus the index of the highest dirty FAU
 */
void panvk_per_arch(pu_census_enter)(unsigned stage, unsigned gfx_bits, unsigned dyn_bits);
void panvk_per_arch(pu_census_sysvals)(unsigned stage, uint64_t mask_lo,
                             unsigned highest, unsigned count);
struct panvk_shader_variant;
void panvk_per_arch(pu_census_sysvals_bs)(unsigned stage, const void *bitset,
                                unsigned nbits);
void panvk_per_arch(pu_census_sysval_name)(const char *name, unsigned start,
                                 unsigned end);
void panvk_per_arch(pu_census_frame)(void);
int panvk_per_arch(pu_census_on)(void);

#endif
