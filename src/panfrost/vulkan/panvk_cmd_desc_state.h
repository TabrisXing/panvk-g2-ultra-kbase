/*
 * Copyright © 2024 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_CMD_DESC_STATE_H
#define PANVK_CMD_DESC_STATE_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include <stdint.h>

#include "genxml/gen_macros.h"

#include "panvk_cmd_pool.h"
#include "panvk_descriptor_set.h"
#include "panvk_macros.h"
#include "panvk_shader.h"

#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"

#include "pan_pool.h"

struct panvk_cmd_buffer;

struct panvk_shader_desc_state {
#if PAN_ARCH < 9
   uint64_t tables[PANVK_BIFROST_DESC_TABLE_COUNT];
   uint64_t img_attrib_table;
   uint64_t dyn_ssbos;
#else
   struct {
      uint64_t dev_addr;
      uint32_t size;
   } driver_set;
   uint64_t res_table;
#endif
};

#if PAN_ARCH >= 9
static inline uint32_t
panvk_shader_res_table_count(struct panvk_shader_desc_state *shader_desc_state)
{
   uint32_t count = (shader_desc_state->res_table & BITFIELD_MASK(6));
   assert(count % MALI_RESOURCE_TABLE_SIZE_ALIGNMENT == 0);
   return count;
}
#endif

struct panvk_push_set {
   struct panvk_cmd_pool_obj base;
   struct panvk_descriptor_set set;
   /* Descriptor storage.  It must hold maxPushDescriptors API descriptors,
    * each of which can need up to PANVK_MAX_PUSH_DESC_STRIDE hardware slots
    * (a COMBINED_IMAGE_SAMPLER costs two slots, an immutable YCbCr combined
    * image sampler up to five), hence MAX_PUSH_DESC_SLOTS and not
    * MAX_PUSH_DESCS.  NOTE: this object is embedded in the command pool's
    * push_sets list, whose cleanup path is arch-independent, so the storage is
    * inline -- the object owns no separate allocation. */
   struct panvk_opaque_desc descs[MAX_PUSH_DESC_SLOTS];
};

struct panvk_descriptor_state {
   const struct panvk_descriptor_set *sets[MAX_SETS];
   struct panvk_descriptor_set *push_sets[MAX_SETS];
   BITSET_DECLARE(dirty_push_sets, MAX_SETS);

   uint32_t dyn_buf_offsets[MAX_SETS][MAX_DYNAMIC_BUFFERS];
   uint32_t dyn_ssbos[MAX_SETS];
};

/* True if a descriptor set this shader reads holds a descriptor the texture unit
 * reads through.  The test is deliberately the negative one: only the buffer
 * types the texture unit never sees are listed, and every other type -- a
 * sampled or storage image, a uniform or storage texel buffer, an input
 * attachment, a mutable (or otherwise unclassified) type -- counts as reading
 * through it.  A shader we have no information about, and a set whose layout
 * cannot be inspected (a push descriptor set), also count as reading through
 * it. */
static inline bool
panvk_shader_reads_tex_unit(const struct panvk_shader *shader,
                            const struct panvk_descriptor_state *desc_state)
{
   if (!shader)
      return true;

   for (unsigned s = 0; s < MAX_SETS; s++) {
      if (!(shader->desc_info.used_set_mask & BITFIELD_BIT(s)))
         continue;

      const struct panvk_descriptor_set *set = desc_state->sets[s];

      if (!set)
         continue;
      if (!set->layout)
         return true;

      for (unsigned b = 0; b < set->layout->binding_count; b++) {
         switch (set->layout->bindings[b].type) {
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
            break;
         default:
            return true;
         }
      }
   }
   return false;
}

#if PAN_ARCH < 9
VkResult panvk_per_arch(cmd_prepare_dyn_ssbos)(
   struct panvk_cmd_buffer *cmdbuf,
   const struct panvk_descriptor_state *desc_state,
   const struct panvk_shader_desc_info *desc_info,
   struct panvk_shader_desc_state *shader_desc_state);

VkResult panvk_per_arch(cmd_prepare_shader_desc_tables)(
   struct panvk_cmd_buffer *cmdbuf,
   const struct panvk_descriptor_state *desc_state,
   const struct panvk_shader_desc_info *desc_info,
   bool fill_image_table,
   struct panvk_shader_desc_state *shader_desc_state);
#else
void panvk_per_arch(cmd_fill_dyn_bufs)(
   const struct panvk_descriptor_state *desc_state,
   const struct panvk_shader_desc_info *desc_info,
   struct mali_buffer_packed *buffers);

VkResult panvk_per_arch(cmd_prepare_shader_res_table)(
   struct panvk_cmd_buffer *cmdbuf,
   const struct panvk_descriptor_state *desc_state,
   const struct panvk_shader_desc_info *desc_info,
   struct panvk_shader_desc_state *shader_desc_state, uint32_t repeat_count);
#endif

VkResult panvk_per_arch(cmd_prepare_push_descs)(
   struct panvk_cmd_buffer *cmdbuf, struct panvk_descriptor_state *desc_state,
   uint32_t used_set_mask);

#endif
