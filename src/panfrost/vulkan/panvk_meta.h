/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_META_H
#define PANVK_META_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include "panvk_image.h"
#include "panvk_mempool.h"

#include "vk_format.h"
#include "vk_meta.h"

enum panvk_meta_object_key_type {
   PANVK_META_OBJECT_KEY_BLEND_SHADER = VK_META_OBJECT_KEY_DRIVER_OFFSET,
   PANVK_META_OBJECT_KEY_COPY_DESC_SHADER,
   PANVK_META_OBJECT_KEY_FB_ZS_PRELOAD_SHADER,
   PANVK_META_OBJECT_KEY_FB_COLOR_PRELOAD_SHADER,
   PANVK_META_OBJECT_KEY_FB_RESOLVE_SHADER,
};

static inline VkFormat
panvk_meta_get_blendable_format_for_blk_size(unsigned blk_sz)
{
   /* We expect _UINT formats to be used if the blocksize is greater than
    * 32-bit.
    */
   assert(blk_sz <= 4);

   switch (blk_sz) {
   case 1:
      return VK_FORMAT_R8_UNORM;
   case 2:
      return VK_FORMAT_R8G8_UNORM;
   case 3:
      return VK_FORMAT_R8G8B8_UNORM;
   case 4:
      return VK_FORMAT_R8G8B8A8_UNORM;
   default:
      return VK_FORMAT_UNDEFINED;
   }
}

static inline struct vk_meta_copy_image_properties
panvk_meta_copy_get_image_properties(struct panvk_image *img,
                                     bool use_gfx_pipeline, bool is_destination)
{
   uint64_t mod = img->vk.drm_format_mod;
   enum pipe_format pfmt = vk_format_to_pipe_format(img->vk.format);
   struct vk_meta_copy_image_properties props;
   memset(&props, 0, sizeof(props));
   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(img->vk.format);
   const bool is_afbc = drm_is_afbc(img->vk.drm_format_mod);
   /* Format re-interpretation is not an option on Bifrost */
   const bool preserve_img_fmt = is_afbc && PAN_ARCH <= 7;
   /* We prefer to use formats that are blendable by the fixed function
    * hardware to avoid blend shaders. On Bifrost, only UNORM/sRGB
    * is allowed, so we use UNORM formats when creating depth/stencil views too.
    */
   const bool prefer_blendable = use_gfx_pipeline && is_destination;

   if (vk_format_is_depth_or_stencil(img->vk.format)) {
      switch (img->vk.format) {
      case VK_FORMAT_S8_UINT:
         props.stencil.view_format =
            prefer_blendable ? VK_FORMAT_R8_UNORM : VK_FORMAT_R8_UINT;
         props.stencil.component_mask = BITFIELD_MASK(1);
         break;
      case VK_FORMAT_D24_UNORM_S8_UINT:
         if (panvk_image_is_planar_depth_stencil(img)) {
            if (img->planes[0].image.props.format ==
                PIPE_FORMAT_Z24_UNORM_PACKED) {
               props.depth.view_format =
                  prefer_blendable ? VK_FORMAT_R8G8B8_UNORM : VK_FORMAT_R8G8B8_UINT;
            } else {
               assert(img->planes[0].image.props.format ==
                      PIPE_FORMAT_Z24X8_UNORM);
               props.depth.view_format = prefer_blendable ? VK_FORMAT_R8G8B8A8_UNORM
                                                   : VK_FORMAT_R8G8B8A8_UINT;
            }
            props.depth.component_mask = BITFIELD_MASK(3);
            props.stencil.view_format =
               prefer_blendable ? VK_FORMAT_R8_UNORM : VK_FORMAT_R8_UINT;
            props.stencil.component_mask = BITFIELD_BIT(0);
         } else {
            props.depth.view_format = prefer_blendable
                                         ? VK_FORMAT_R8G8B8A8_UNORM
                                         : VK_FORMAT_R8G8B8A8_UINT;
            props.depth.component_mask = BITFIELD_MASK(3);
            props.stencil.view_format = props.depth.view_format;
            props.stencil.component_mask = BITFIELD_BIT(3);
         }
         break;
      case VK_FORMAT_X8_D24_UNORM_PACK32:
         if (img->planes[0].image.props.format == PIPE_FORMAT_Z24_UNORM_PACKED) {
            props.depth.view_format = prefer_blendable ? VK_FORMAT_R8G8B8_UNORM
                                                       : VK_FORMAT_R8G8B8_UINT;
         } else {
            props.depth.view_format = prefer_blendable
                                         ? VK_FORMAT_R8G8B8A8_UNORM
                                         : VK_FORMAT_R8G8B8A8_UINT;
         }
         props.depth.component_mask = BITFIELD_MASK(3);
         break;
      case VK_FORMAT_D32_SFLOAT_S8_UINT:
         assert(panvk_image_is_planar_depth_stencil(img));
         props.depth.view_format =
            prefer_blendable ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R8G8B8A8_UINT;
         props.depth.component_mask = BITFIELD_MASK(4);
         props.stencil.view_format =
            prefer_blendable ? VK_FORMAT_R8_UNORM : VK_FORMAT_R8_UINT;
         props.stencil.component_mask = BITFIELD_BIT(0);
         break;
      case VK_FORMAT_D16_UNORM:
         props.depth.view_format =
            prefer_blendable ? VK_FORMAT_R8G8_UNORM : VK_FORMAT_R8G8_UINT;
         props.depth.component_mask = BITFIELD_MASK(2);
         break;
      case VK_FORMAT_D32_SFLOAT:
         props.depth.view_format = prefer_blendable ? VK_FORMAT_R8G8B8A8_UNORM
                                                    : VK_FORMAT_R8G8B8A8_UINT;
         props.depth.component_mask = BITFIELD_MASK(4);
         break;
      default:
         assert(!"Invalid ZS format");
         break;
      }
   } else if (ycbcr_info) {
      for (uint32_t p = 0; p < ycbcr_info->n_planes; p++) {
         unsigned blk_sz =
            vk_format_get_blocksize(ycbcr_info->planes[p].format);
         if (preserve_img_fmt) {
            props.plane[p].view_format = ycbcr_info->planes[p].format;
         } else {
            props.plane[p].view_format =
            /* there are no blendable formats with blk_sz > 4 */
               (prefer_blendable && blk_sz <= 4) ?
               panvk_meta_get_blendable_format_for_blk_size(blk_sz) :
               vk_meta_get_uint_format_for_blk_size(blk_sz);
         }
      }
   } else {
      unsigned blk_sz = util_format_get_blocksize(pfmt);

      if (preserve_img_fmt) {
         props.color.view_format = img->vk.format;
      } else {
         props.color.view_format =
            /* there are no blendable formats with blk_sz > 4 */
            (prefer_blendable && blk_sz <= 4) ?
            panvk_meta_get_blendable_format_for_blk_size(blk_sz) :
            vk_meta_get_uint_format_for_blk_size(blk_sz);
      }
   }

   if (mod == DRM_FORMAT_MOD_ARM_16X16_BLOCK_U_INTERLEAVED ||
       drm_is_afbc(mod)) {
      props.tile_size.width = 16;
      props.tile_size.height = 16;
      props.tile_size.depth = 1;
   } else {
      /* When linear, pretend we have a 1D-tile so we end up with a <64,1,1>
       * workgroup. */
      props.tile_size.width = 64;
      props.tile_size.height = 1;
      props.tile_size.depth = 1;
   }

   return props;
}

#if PAN_ARCH < 9
struct panvk_cmd_buffer;
struct panvk_descriptor_state;
struct panvk_device;
struct panvk_shader_desc_info;
struct panvk_shader_desc_state;

VkResult panvk_per_arch(meta_get_copy_desc_job)(
   struct panvk_cmd_buffer *cmdbuf,
   const struct panvk_shader_desc_info *desc_info,
   const struct panvk_descriptor_state *desc_state,
   const struct panvk_shader_desc_state *shader_desc_state,
   uint32_t attrib_buf_idx_offset, struct pan_ptr *job_desc);
#endif
#endif

/* ==========================================================================
 * step 1 (loc): the panvk side of "cb2i into a large compressed image
 * writes nothing".
 *
 * APPENDED AFTER THE INCLUDE GUARD ON PURPOSE: with -DPANVK_KBASE_DIAG absent
 * this whole block disappears and not one line of the file above moves, so the
 * non-diagnostic arm stays byte-identical (PITFALLS 115).
 *
 * It answers task question 1 (what does panvk_meta_copy_get_image_properties()
 * hand to vk_meta for a compressed image: view_format and tile_size) and task
 * question 3 (the real destination layout and the BO size, next to the byte
 * count the copy is going to write).
 * ========================================================================== */
#ifndef PANVK_META_M413_LOC_H
#define PANVK_META_M413_LOC_H

#ifdef PANVK_KBASE_DIAG

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "panvk_device_memory.h"

#include "util/format/u_format.h"

/* the loc tracer used to borrow vk_meta_m413_log() from
 * src/vulkan/runtime/vk_meta.h. That was our only change to the shared
 * runtime, and it is reverted -- the channel lives here now, inside the DIAG
 * build, at the fixed path /tmp/m413-loc/m413-diag.log (the old M413_LOG
 * variable is gone).
 */
static inline void
vk_meta_m413_log(const char *fmt, ...)
{
   FILE *m413_f;
   va_list m413_ap;

   /* One fixed path (no environment variable: R.1).  The loc3 runner clears it
    * between arms instead of pointing each arm at its own file. */
   m413_f = fopen("/tmp/m413-loc/m413-diag.log", "a");
   if (!m413_f)
      return;
   va_start(m413_ap, fmt);
   vfprintf(m413_f, fmt, m413_ap);
   va_end(m413_ap);
   fputc('\n', m413_f);
   fclose(m413_f);
}

static inline void
panvk_m413_props_log(const char *tag, const struct panvk_image *img,
                     bool gfx, bool is_dst,
                     const struct vk_meta_copy_image_properties *props,
                     uint32_t region_count)
{
   const struct pan_image *p0 = &img->planes[0].image;
   const struct pan_image_layout *lay = &img->planes[0].plane.layout;
   const struct vk_image *vk = &img->vk;
   uint64_t bo_size = 0, mem_off = 0;

   if (img->planes[0].mem) {
      bo_size = img->planes[0].mem->bo ? img->planes[0].mem->bo->size : 0;
      mem_off = img->planes[0].mem_offset;
   }

   vk_meta_m413_log(
      "M413 PROPS tag=%s gfx=%d dst=%d vkfmt=%d viewfmt=%d tile=%ux%ux%u "
      "mod=%#llx ext=%ux%ux%u layers=%u mips=%u samples=%u blk_B=%u "
      "pfmt=%d pext=%ux%ux%u nr_slices=%u array_size=%u nr_samples=%u "
      "sz0=%llu row0=%u surf0=%llu data_B=%llu array_stride_B=%llu "
      "plane_base=%#llx mem_off=%llu bo_size=%llu regions=%u",
      tag, gfx ? 1 : 0, is_dst ? 1 : 0, (int)vk->format,
      (int)props->color.view_format, props->tile_size.width,
      props->tile_size.height, props->tile_size.depth,
      (unsigned long long)vk->drm_format_mod, vk->extent.width,
      vk->extent.height, vk->extent.depth, vk->array_layers, vk->mip_levels,
      vk->samples, vk_format_get_blocksize(vk->format),
      (int)p0->props.format, p0->props.extent_px.width,
      p0->props.extent_px.height, p0->props.extent_px.depth,
      p0->props.nr_slices, p0->props.array_size, p0->props.nr_samples,
      (unsigned long long)lay->slices[0].size_B,
      lay->slices[0].tiled_or_linear.row_stride_B,
      (unsigned long long)lay->slices[0].tiled_or_linear.surface_stride_B,
      (unsigned long long)lay->data_size_B,
      (unsigned long long)lay->array_stride_B,
      (unsigned long long)img->planes[0].plane.base,
      (unsigned long long)mem_off, (unsigned long long)bo_size,
      region_count);
}

#define M413_PROPS(tag, img, gfx, is_dst, props, nreg)                         \
   panvk_m413_props_log((tag), (img), (gfx), (is_dst), (props), (nreg))

#else /* !PANVK_KBASE_DIAG */

#define M413_PROPS(tag, img, gfx, is_dst, props, nreg) do { } while (0)

#endif /* PANVK_KBASE_DIAG */

#endif /* PANVK_META_M413_LOC_H */
