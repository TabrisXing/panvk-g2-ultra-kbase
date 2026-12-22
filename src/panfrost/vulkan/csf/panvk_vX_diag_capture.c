/*
 * Copyright © 2024 Collabora Ltd.
 * Copyright © 2024 Arm Ltd.
 *
 * SPDX-License-Identifier: MIT
 *
 * The diagnostic frame capture ("\u753b\u9762\u5206\u8bca"): see the file-level
 * comment inside the PANVK_KBASE_DIAG block below.  It lives in its own
 * translation unit so the render path only carries the hook calls, and so all
 * of the capture's state and helpers disappear from a build without
 * -DPANVK_KBASE_DIAG.
 */

#include <stdint.h>
#include "genxml/gen_macros.h"

#include "drm-uapi/panthor_drm.h"

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_frame_shaders.h"
#include "panvk_cmd_meta.h"
#include "panvk_cmd_precomp.h"
#include "panvk_cmd_push_constant.h"
#include "panvk_cmd_ts.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_image.h"
#include "panvk_image_view.h"
#include "panvk_instance.h"
#include "panvk_instr.h"
#include "panvk_priv_bo.h"
#include "panvk_query_pool.h"
#include "panvk_shader.h"
#include "panvk_tracepoints.h"

#include "pan_desc.h"
#include "pan_earlyzs.h"
#include "pan_encoder.h"
#include "pan_format.h"
#include "pan_jc.h"
#include "pan_props.h"
#include "pan_samples.h"
#include "pan_shader.h"

#include "util/bitscan.h"
#include "vk_format.h"
#include "vk_meta.h"
#include "vk_pipeline_layout.h"
#include "vk_render_pass.h"
#include "poly/geometry.h"

#ifdef PANVK_KBASE_DIAG

/* ======================================================================
 * step 2: the frame-capture tool ("画面分诊").
 *
 * A panvk-diag.conf in the same directory as the driver.so arms it:
 *
 * dump_at_s=120 capture the first frame recorded at/after 120 s
 * max_images=8 at most 8 attachments per render pass
 * frame_window_ms=100 how long after the trigger passes are still "that
 * frame" (optional, default 100)
 * out_dir=<path> override the output directory (optional)
 *
 * For every render pass in that frame, every color and depth/stencil
 * attachment that was written is dumped three ways:
 *
 * pass<P>-att<I>-<kind>.meta format, extent, samples, level/layer,
 * modifier and the plane layout parameters
 * pass<P>-att<I>-<kind>.raw.bin the raw bytes of the image BO at the
 * slice offset (tiled/AFBC as the GPU wrote
 * them)
 * pass<P>-att<I>-<kind>.lin.bin a linear copy made with the driver's own
 * copy path (panvk CmdCopyImageToMemoryKHR
 * -> vk_meta compute blit), tightly packed
 *
 * The raw + linear pair is what separates "the data is wrong" from "we are
 * reading the data wrong". Output goes to Eden's *external* files directory
 * (adb-shell can copy it out) unless the conf file's out_dir says otherwise.
 * Only compiled in PANVK_KBASE_DIAG builds; with the option off this whole
 * block is gone.
 * ====================================================================== */
#include <dlfcn.h>
#include <stdio.h>
#include <sys/stat.h>
#include "util/os_misc.h"
#include "panvk_device_memory.h"
#include "panvk_meta.h"

#define PANVK_DIAG_MAX_CAP 64
#define PANVK_DIAG_KIND_LEN 24

/* Built-in defaults for the diagnostic build: the device run only swaps
 * the driver zip, so the capture must work even if panvk-diag.conf is not
 * extracted next to the.so. */
#ifndef PANVK_DIAG_DEFAULT_AT_S
#define PANVK_DIAG_DEFAULT_AT_S 180.0
#endif
#ifndef PANVK_DIAG_DEFAULT_MAX_IMAGES
#define PANVK_DIAG_DEFAULT_MAX_IMAGES 8
#endif
/* Where the no-conf timeline window opens, in seconds after the driver was
 * loaded.  -1 disables it. */
#ifndef PANVK_M421_TIMELINE_DEFAULT_AT_S
#define PANVK_M421_TIMELINE_DEFAULT_AT_S 150.0
#endif

struct panvk_diag_cap_img {
   struct panvk_image *img;
   struct panvk_image_plane *iplane;
   VkImage vkimg;
   struct pan_ptr lin;
   uint64_t lin_len;
   uint64_t raw_off;         /* plane slice offset inside the BO */
   uint64_t raw_len;
   unsigned level, layer;
   VkImageAspectFlags aspect;
   char kind[PANVK_DIAG_KIND_LEN];
   unsigned pass, att;
   /* the pass's own view of this attachment. The alias failure is
    * invisible without these: the two attachments that share memory are
    * byte-identical by construction, so what decides the outcome is the pair
    * (loadOp, storeOp) and the store bit the FBD ends up with. */
   unsigned load_op;         /* pan_fb_load_op */
   unsigned store_op;        /* 1 = the FBD stores this RT */
   uint64_t vk_image;
   uint64_t vk_image_view;
   uint64_t crc_header_addr;
   uint32_t alias_mask;      /* per pass: attachments sharing memory */
   uint32_t written_mask;    /* per pass: written by some draw */
   uint32_t dropped_mask;    /* per pass: store turned off by the fix */
};

static struct {
   pthread_mutex_t lock;
   bool inited;
   bool enabled;
   double dump_at_s;
   double window_ms;
   unsigned max_images;
   unsigned max_raw_B;
   unsigned max_attempts;
   unsigned max_passes;
   uint64_t max_total_B;
   double retry_interval_s;   /* spacing between "all-zero frame" retries */
   double retry_until_s;      /* hard deadline for finding a non-zero frame */
   double t_next_attempt;
   /* The submit-path timeline window (see panvk_m421_tl()). */
   double tl_at_s;
   double tl_window_ms;
   char conf_path[512];
   char outdir[512];
   /* 0 = idle, 1 = capturing, 2 = window closed, 3 = done,
    * 4 = "wait for the next submit, then a complete frame", 5 = armed for the
    * next frame's first pass.  (4/5 are what makes the dump a *whole* frame
    * instead of the tail of whatever frame was in flight at dump_at_s.) */
   int state;
   unsigned attempt;
   uint64_t total_B;
   double t_open, t_closed;
   unsigned n;
   unsigned pass_n;
   unsigned pass_seq;
   struct panvk_diag_cap_img imgs[PANVK_DIAG_MAX_CAP];
} g_dcap = {.lock = PTHREAD_MUTEX_INITIALIZER};

/* the tile-buffer geometry of the pass whose attachments are being
 * recorded. panvk_diag_add() (which has the command buffer) snapshots it here
 * just before the attachment record is created; the tile size is only final
 * after the pass's draws, which is why it cannot be read from the draw hook. */
static struct {
   uint32_t alias_mask, written_mask, dropped_mask;
} g_m412cap_cur_masks;

/* / PITFALLS 142: every cap prints what it dropped. Three silent
 * truncations in a row (MAX_TEX=512, MAX_CAP=32, MAX_DRAW=1024) were each only
 * noticed by counting output files, so the counters are now part of frame.txt.
 * Declared up here because frame.txt names them. */
static struct {
   uint64_t att_overflow;        /* past PANVK_DIAG_MAX_CAP */
   uint64_t draw_overflow;       /* past M412CAP_MAX_DRAW */
   uint64_t tex_overflow;        /* past M412CAP_MAX_TEX */
   uint64_t tex_per_draw_skipped;
   uint64_t raw_skipped_budget;
   uint64_t raw_skipped_too_big;
   uint64_t max_passes_hit;
   uint64_t max_images_hit;
} g_m412cap_drop;

/* one entry per recorded pass, so frame.txt can list the alias story
 * of every pass even for passes that record no attachment. */
#define PANVK_DIAG_MAX_PASS_MASKS 64
static struct {
   uint32_t alias_mask, written_mask, dropped_mask;
   bool used;
} g_m412cap_pass_masks[PANVK_DIAG_MAX_PASS_MASKS];

static void
m412cap_note_pass_masks(unsigned pass, uint32_t alias, uint32_t written,
                        uint32_t dropped)
{
   if (pass >= PANVK_DIAG_MAX_PASS_MASKS)
      return;
   g_m412cap_pass_masks[pass].alias_mask = alias;
   g_m412cap_pass_masks[pass].written_mask = written;
   g_m412cap_pass_masks[pass].dropped_mask = dropped;
   g_m412cap_pass_masks[pass].used = true;
}

static struct {
   uint16_t tile_size_px;
   uint32_t tile_rt_alloc_B, tile_rt_budget_B, tile_z_budget_B;
   uint8_t fb_rt_count, fb_sample_count;
} g_m412cap_cur_fb;


/* Seconds since the driver was loaded. NOT os_time_get_nano()/1e9 alone:
 * that is CLOCK_MONOTONIC *since boot*, so every dump_at_s would compare
 * against millions of seconds and fire on the very first pass (saw
 * exactly that: the "120 s" capture was Eden's startup frame). */
static uint64_t g_diag_t0_ns;

static double
panvk_diag_now_s(void)
{
   uint64_t now = os_time_get_nano();

   return (double)(now - g_diag_t0_ns) / 1000000000.0;
}

static void
panvk_diag_trim(char *s)
{
   char *p = s;
   while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
      p++;
   if (p != s)
      memmove(s, p, strlen(p) + 1);
   size_t l = strlen(s);
   while (l && (s[l - 1] == ' ' || s[l - 1] == '\t' || s[l - 1] == '\n' ||
                s[l - 1] == '\r'))
      s[--l] = 0;
}

/* how many textures per draw the capture walks. Set by the capture
 * config file (key max_tex_per_draw); the environment override
 * PANVK_DIAG_MAX_TEX is gone so that the conf file is the only capture control
 * (rule R.2: panvk-diag.conf carries capture parameters, nothing else). */
static unsigned g_m412cap_max_tex = 4;

/* The external files directory of the process that loaded us.  The diagnostic
 * build is shipped into whichever Eden variant a round uses, so the base
 * package name cannot be assumed: take argv[0] from /proc/self/cmdline, and
 * fall back to the base package only when that is not a package name (the
 * container's own probes have no Android package). */
static void
panvk_diag_external_files_dir(char *out, size_t out_sz)
{
   char cmdline[256] = "";
   FILE *f = fopen("/proc/self/cmdline", "rb");

   if (f) {
      size_t n = fread(cmdline, 1, sizeof(cmdline) - 1, f);

      fclose(f);
      cmdline[n] = 0;
   }

   if (cmdline[0] && strchr(cmdline, '.') && !strchr(cmdline, ':') &&
       !strchr(cmdline, '/'))
      snprintf(out, out_sz, "/sdcard/Android/data/%s/files", cmdline);
   else
      snprintf(out, out_sz, "/sdcard/Android/data/dev.eden.eden_emulator/files");
}

/* caller holds the lock */
static void
panvk_diag_conf(void)
{
   g_dcap.inited = true;
   g_diag_t0_ns = os_time_get_nano();
   g_dcap.dump_at_s = -1.0;
   g_dcap.window_ms = 100.0;
   g_dcap.max_images = 8;
   /* 16 MB: one 1920x1080 32 bpp attachment in a 16 MB BO (the old 4 MB cap
    * cut the image in half and made a tiled dump look all-zero). */
   g_dcap.max_raw_B = 16u << 20;
   g_dcap.max_attempts = 64;
   g_dcap.max_passes = 32;
   g_dcap.max_total_B = 1ull << 30;
   g_dcap.retry_interval_s = 3.0;
   g_dcap.retry_until_s = -1.0;   /* -1 = dump_at_s + 300 */
   /* The timeline is armed by panvk-diag.conf's timeline_at_s; the built-in
    * default (used when there is no conf file at all, which is the case on the
    * device: adrenotools only unpacks the library) opens the window late enough
    * to be inside a game session. */
   g_dcap.tl_at_s = -1.0;
   g_dcap.tl_window_ms = 3000.0;

   Dl_info dl;
   char dir[400] = "";
   if (dladdr((void *)(uintptr_t)&panvk_per_arch(CmdEndRendering), &dl) &&
       dl.dli_fname) {
      const char *slash = strrchr(dl.dli_fname, '/');
      if (slash && (size_t)(slash - dl.dli_fname) < sizeof(dir)) {
         size_t l = (size_t)(slash - dl.dli_fname);
         memcpy(dir, dl.dli_fname, l);
         dir[l] = 0;
      }
   }
   if (dir[0])
      snprintf(g_dcap.conf_path, sizeof(g_dcap.conf_path), "%s/panvk-diag.conf",
               dir);

   /* The default is the app's *external* files dir: the driver may write it,
    * and adb-shell can read it out (same convention as PANVK_M403_FILE). */
   char ext[400];

   panvk_diag_external_files_dir(ext, sizeof(ext));
   snprintf(g_dcap.outdir, sizeof(g_dcap.outdir), "%s/panvk-capture", ext);

   FILE *f = g_dcap.conf_path[0] ? fopen(g_dcap.conf_path, "r") : NULL;
   if (!f) {
      /* Second chance: a file next to Eden's own logs.  This is the one place
       * the device shell can write, so the settings can be changed without
       * repacking the driver zip. */
      char alt[400];

      snprintf(alt, sizeof(alt), "%s/panvk-diag.conf", ext);
      f = fopen(alt, "r");
      if (f)
         snprintf(g_dcap.conf_path, sizeof(g_dcap.conf_path), "%s", alt);
   }
   if (!f) {
      /* No config at all: fall back to the compiled-in defaults this build is
       * for.  The device run may only swap the driver zip (adrenotools may not
       * extract anything but the library), so the capture has to arm itself.
       */
      g_dcap.dump_at_s = PANVK_DIAG_DEFAULT_AT_S;
      g_dcap.max_images = PANVK_DIAG_DEFAULT_MAX_IMAGES;
      g_dcap.enabled = true;
      g_dcap.tl_at_s = PANVK_M421_TIMELINE_DEFAULT_AT_S;
      mesa_loge("PANVK-DIAG capture: no panvk-diag.conf, using built-in defaults "
                "(dump_at_s=%g max_images=%u timeline_at_s=%g out=%s)",
                g_dcap.dump_at_s, g_dcap.max_images, g_dcap.tl_at_s,
                g_dcap.outdir);
      return;
   }

   char line[256];
   while (fgets(line, sizeof(line), f)) {
      char *hash = strchr(line, '#');
      if (hash)
         *hash = 0;
      char *eq = strchr(line, '=');
      if (!eq)
         continue;
      *eq = 0;
      char *k = line;
      char *v = eq + 1;
      panvk_diag_trim(k);
      panvk_diag_trim(v);
      if (!strcmp(k, "dump_at_s"))
         g_dcap.dump_at_s = strtod(v, NULL);
      else if (!strcmp(k, "max_images"))
         g_dcap.max_images = (unsigned)strtoul(v, NULL, 0);
      else if (!strcmp(k, "frame_window_ms"))
         g_dcap.window_ms = strtod(v, NULL);
      else if (!strcmp(k, "max_raw_B"))
         g_dcap.max_raw_B = (unsigned)strtoul(v, NULL, 0);
      else if (!strcmp(k, "max_attempts"))
         g_dcap.max_attempts = (unsigned)strtoul(v, NULL, 0);
      else if (!strcmp(k, "max_passes"))
         g_dcap.max_passes = (unsigned)strtoul(v, NULL, 0);
      else if (!strcmp(k, "max_total_B"))
         g_dcap.max_total_B = strtoull(v, NULL, 0);
      else if (!strcmp(k, "retry_interval_ms"))
         g_dcap.retry_interval_s = strtod(v, NULL) / 1000.0;
      else if (!strcmp(k, "retry_until_s"))
         g_dcap.retry_until_s = strtod(v, NULL);
      else if (!strcmp(k, "timeline_at_s"))
         g_dcap.tl_at_s = strtod(v, NULL);
      else if (!strcmp(k, "timeline_window_ms"))
         g_dcap.tl_window_ms = strtod(v, NULL);
      else if (!strcmp(k, "out_dir"))
         snprintf(g_dcap.outdir, sizeof(g_dcap.outdir), "%s", v);
      else if (!strcmp(k, "max_tex_per_draw")) {
         unsigned long n = strtoul(v, NULL, 0);

         g_m412cap_max_tex = (n == 0) ? 4 : (n > 32 ? 32 : (unsigned)n);
      }
   }
   fclose(f);
   if (!(g_dcap.dump_at_s >= 0.0))
      g_dcap.dump_at_s = -1.0;   /* NaN guard: anything else is "armed" */
   if (g_dcap.max_images == 0)
      g_dcap.max_images = 8;
   if (g_dcap.max_images > 16)
      g_dcap.max_images = 16;
   if (g_dcap.retry_until_s < 0.0)
      g_dcap.retry_until_s = g_dcap.dump_at_s + 300.0;
   g_dcap.enabled = g_dcap.dump_at_s >= 0.0;
}

/* caller holds the lock: record one attachment and copy it to a linear BO */
static void
panvk_diag_add(struct panvk_cmd_buffer *cmdbuf, struct panvk_device *dev,
               struct panvk_image_view *iview, const char *kind, unsigned pass,
               unsigned att)
{
   if (!iview || g_dcap.pass_n >= g_dcap.max_images ||
       g_dcap.n >= PANVK_DIAG_MAX_CAP) {
      if (iview && g_dcap.n >= PANVK_DIAG_MAX_CAP)
         g_m412cap_drop.att_overflow++;
      else if (iview)
         g_m412cap_drop.max_images_hit++;
      return;
   }

   struct panvk_image *img =
      container_of(iview->vk.image, struct panvk_image, vk);
   VkImageAspectFlags aspect = iview->vk.aspects;
   if (aspect == 0)
      aspect = vk_format_is_depth_or_stencil(img->vk.format)
                  ? VK_IMAGE_ASPECT_DEPTH_BIT
                  : VK_IMAGE_ASPECT_COLOR_BIT;

   unsigned plane = panvk_plane_index(img, aspect ? aspect
                                                  : VK_IMAGE_ASPECT_COLOR_BIT);
   if (plane >= img->plane_count)
      return;

   struct panvk_image_plane *ip = &img->planes[plane];
   unsigned level = iview->vk.base_mip_level;
   if (level >= MAX_MIP_LEVELS)
      return;
   const struct pan_image_slice_layout *sl = &ip->plane.layout.slices[level];

   VkExtent3D ext = img->vk.extent;
   ext.width = MAX2(ext.width >> level, 1u);
   ext.height = MAX2(ext.height >> level, 1u);
   ext.depth = 1;

   /* Tightly packed destination: this is exactly the layout
    * vk_image_memory_copy_layout() derives for a raw address range. */
   const struct util_format_description *fd = vk_format_description(img->vk.format);
   uint64_t elemsz_B = fd->block.bits / 8;
   uint64_t row_stride_B = DIV_ROUND_UP(ext.width, fd->block.width) * elemsz_B;
   uint64_t lin_len =
      row_stride_B * DIV_ROUND_UP(ext.height, fd->block.height);
   if (!lin_len)
      return;

   struct pan_ptr dst = pan_pool_alloc_aligned(&dev->mempools.rw.base,
                                               ALIGN_POT(lin_len, 4096), 4096);
   if (!dst.gpu)
      return;

   VkDeviceMemoryImageCopyKHR region = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR,
      .addressRange = {.address = dst.gpu, .size = ALIGN_POT(lin_len, 4096)},
      .addressRowLength = 0,
      .addressImageHeight = 0,
      .imageSubresource = {.aspectMask = aspect,
                           .mipLevel = level,
                           .baseArrayLayer = iview->vk.base_array_layer,
                           .layerCount = 1},
      .imageOffset = {0, 0, 0},
      .imageExtent = {ext.width, ext.height, 1},
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   VkCopyDeviceMemoryImageInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
      .image = panvk_image_to_handle(img),
      .regionCount = 1,
      .pRegions = &region,
   };

   /* The copy is a compute job while the render pass was a vertex/tiler +
    * fragment job: without an explicit dependency the compute blit can run
    * before the render's tile writeback and read zeros.  Emit the same barrier
    * an application would have to emit (through the driver's own
    * implementation, so the dependency lands in the same place). */
   {
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_TRANSFER_READ_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      panvk_per_arch(CmdPipelineBarrier2)(panvk_cmd_buffer_to_handle(cmdbuf),
                                          &dep);
   }

   /* The driver's own image->memory copy path.  It is the same code
    * vkCmdCopyImageToBuffer ends up in, so a linear dump that is wrong here is
    * wrong for the application too. */
   panvk_per_arch(CmdCopyImageToMemoryKHR)(panvk_cmd_buffer_to_handle(cmdbuf),
                                           &info);

   struct panvk_diag_cap_img *r = &g_dcap.imgs[g_dcap.n++];
   g_dcap.pass_n++;
   memset(r, 0, sizeof(*r));
   r->img = img;
   r->iplane = ip;
   r->vkimg = panvk_image_to_handle(img);
   r->lin = dst;
   r->lin_len = lin_len;
   r->raw_off = ip->mem_offset + sl->offset_B;
   r->raw_len = sl->size_B;
   r->level = level;
   r->layer = iview->vk.base_array_layer;
   r->aspect = aspect;
   r->pass = pass;
   r->att = att;
   /* this pass's view of the attachment. loadOp/storeOp and the CRC
    * address are what decide whether the aliased sibling survives, and the
    * three masks say whether the fix touched it. */
   {
      struct panvk_rendering_state *crender = &cmdbuf->state.gfx.render;
      if (att < MAX_RTS) {
         r->load_op = (unsigned)crender->fb.load.rts[att].in_bounds_load;
         r->store_op = crender->fb.store.rts[att].store ? 1 : 0;
         r->crc_header_addr = crender->fb.store.rts[att].crc_header_addr;
      } else if (att == MAX_RTS) {
         r->load_op = (unsigned)crender->fb.load.z.in_bounds_load;
         r->store_op = crender->fb.store.zs.store ? 1 : 0;
      } else {
         r->load_op = (unsigned)crender->fb.load.s.in_bounds_load;
         r->store_op = crender->fb.store.zs.store ? 1 : 0;
      }
      r->vk_image = (uint64_t)(uintptr_t)img;
      r->vk_image_view = (uint64_t)(uintptr_t)iview;
      r->alias_mask = g_m412cap_cur_masks.alias_mask;
      r->written_mask = g_m412cap_cur_masks.written_mask;
      r->dropped_mask = g_m412cap_cur_masks.dropped_mask;
   }
   g_m412cap_cur_fb.tile_size_px = cmdbuf->state.gfx.render.fb.layout.tile_size_px;
   g_m412cap_cur_fb.tile_rt_alloc_B = cmdbuf->state.gfx.render.fb.layout.tile_rt_alloc_B;
   g_m412cap_cur_fb.tile_rt_budget_B = cmdbuf->state.gfx.render.fb.layout.tile_rt_budget_B;
   g_m412cap_cur_fb.tile_z_budget_B = cmdbuf->state.gfx.render.fb.layout.tile_z_budget_B;
   g_m412cap_cur_fb.fb_rt_count = cmdbuf->state.gfx.render.fb.layout.rt_count;
   g_m412cap_cur_fb.fb_sample_count = cmdbuf->state.gfx.render.fb.layout.sample_count;
   snprintf(r->kind, sizeof(r->kind), "%s", kind);
   M412CAP_ATT_NOTE(g_dcap.n - 1, pass, att);
}

static void
panvk_diag_wr_u64(FILE *f, const char *key, uint64_t v)
{
   fprintf(f, "%s=%" PRIu64 "\n", key, v);
}

/* caller holds the lock; returns true when at least one byte of a dumped
 * attachment was non-zero (i.e. the frame really rendered something). */
static bool
panvk_diag_write_files(void)
{
   if (mkdir(g_dcap.outdir, 0770) != 0 && errno != EEXIST)
      mesa_loge("PANVK-DIAG capture: mkdir(%s) failed: %s", g_dcap.outdir,
                strerror(errno));

   char path[768];
   snprintf(path, sizeof(path), "%s/frame.txt", g_dcap.outdir);
   FILE *sum = fopen(path, "w");
   if (!sum) {
      mesa_loge("PANVK-DIAG capture: cannot write %s: %s", path, strerror(errno));
      return false;
   }

   unsigned nraw = 0, nlin = 0;
   uint64_t nonzero = 0;

   fprintf(sum, "# panvk  frame capture: dump_at_s=%g max_images=%u "
                "window_ms=%g images=%u attempt=%u/%u\n",
           g_dcap.dump_at_s, g_dcap.max_images, g_dcap.window_ms, g_dcap.n,
           g_dcap.attempt, g_dcap.max_attempts);

   for (unsigned i = 0; i < g_dcap.n; i++) {
      struct panvk_diag_cap_img *r = &g_dcap.imgs[i];
      struct panvk_device_memory *mem = r->iplane->mem;
      struct pan_image_plane *p = &r->iplane->plane;
      const struct pan_image_slice_layout *sl = &p->layout.slices[r->level];
      const struct util_format_description *fd =
         vk_format_description(r->img->vk.format);
      uint64_t elemsz_B = fd->block.bits / 8;
      uint64_t row_stride_B = DIV_ROUND_UP(MAX2(r->img->vk.extent.width >> r->level, 1u),
                                           fd->block.width) * elemsz_B;
      uint64_t raw_len = MIN2(r->raw_len, (uint64_t)g_dcap.max_raw_B);

      char base[600];
      snprintf(base, sizeof(base), "%s/pass%u-att%u-%s", g_dcap.outdir, r->pass,
               r->att, r->kind);

      snprintf(path, sizeof(path), "%s.meta", base);
      FILE *m = fopen(path, "w");
      if (!m) {
         fprintf(sum, "ERROR cannot write %s\n", path);
         continue;
      }
      fprintf(m, "pass=%u\n", r->pass);
      fprintf(m, "att=%u\n", r->att);
      fprintf(m, "kind=%s\n", r->kind);
      fprintf(m, "vk_format=%u\n", (unsigned)r->img->vk.format);
      fprintf(m, "pipe_format=%s\n",
              util_format_name(r->iplane->image.props.format));
      fprintf(m, "aspect=0x%x\n", (unsigned)r->aspect);
      fprintf(m, "extent_w=%u\n", r->img->vk.extent.width);
      fprintf(m, "extent_h=%u\n", r->img->vk.extent.height);
      fprintf(m, "extent_d=%u\n", r->img->vk.extent.depth);
      fprintf(m, "level=%u\n", r->level);
      fprintf(m, "layer=%u\n", r->layer);
      fprintf(m, "samples=%u\n", r->img->vk.samples);
      fprintf(m, "modifier=0x%" PRIx64 "\n", r->iplane->image.props.modifier);
      fprintf(m, "mod_is_afbc=%u\n",
              (unsigned)drm_is_afbc(r->iplane->image.props.modifier));
      fprintf(m, "mod_is_afrc=%u\n",
              (unsigned)drm_is_afrc(r->iplane->image.props.modifier));
      fprintf(m, "slice_offset_B=%" PRIu64 "\n", sl->offset_B);
      fprintf(m, "slice_size_B=%" PRIu64 "\n", sl->size_B);
      fprintf(m, "slice_row_stride_B=%u\n",
              drm_is_afbc(r->iplane->image.props.modifier)
                 ? sl->afbc.header.row_stride_B
                 : sl->tiled_or_linear.row_stride_B);
      fprintf(m, "slice_surface_stride_B=%" PRIu64 "\n",
              drm_is_afbc(r->iplane->image.props.modifier)
                 ? sl->afbc.surface_stride_B
                 : sl->tiled_or_linear.surface_stride_B);
      fprintf(m, "afbc_header_row_stride_B=%u\n", sl->afbc.header.row_stride_B);
      fprintf(m, "afbc_header_surface_size_B=%u\n", sl->afbc.header.surface_size_B);
      fprintf(m, "afbc_surface_stride_B=%" PRIu64 "\n", sl->afbc.surface_stride_B);
      fprintf(m, "plane_data_size_B=%" PRIu64 "\n", p->layout.data_size_B);
      fprintf(m, "plane_array_stride_B=%" PRIu64 "\n", p->layout.array_stride_B);
      fprintf(m, "plane_base_va=0x%" PRIx64 "\n", p->base);
      fprintf(m, "bo_base_va=0x%" PRIx64 "\n", mem->addr.dev);
      fprintf(m, "bo_size_B=%" PRIu64 "\n", (uint64_t)pan_kmod_bo_size(mem->bo));
      fprintf(m, "mem_offset_B=%" PRIu64 "\n", r->iplane->mem_offset);
      /* what the pass asked for and what the fix did. */
      fprintf(m, "load_op=%u\n", r->load_op);
      fprintf(m, "store_op=%u\n", r->store_op);
      fprintf(m, "crc_header_addr=0x%" PRIx64 "\n", r->crc_header_addr);
      fprintf(m, "vk_image=0x%" PRIx64 "\n", r->vk_image);
      fprintf(m, "vk_image_view=0x%" PRIx64 "\n", r->vk_image_view);
      fprintf(m, "pass_alias_mask=0x%x\n", r->alias_mask);
      fprintf(m, "pass_written_mask=0x%x\n", r->written_mask);
      fprintf(m, "pass_dropped_mask=0x%x\n", r->dropped_mask);
      fprintf(m, "raw_bo_offset_B=%" PRIu64 "\n", r->raw_off);
      fprintf(m, "raw_len_B=%" PRIu64 "\n", raw_len);
      fprintf(m, "lin_bytes_per_pixel=%" PRIu64 "\n", elemsz_B);
      fprintf(m, "lin_row_stride_B=%" PRIu64 "\n", row_stride_B);
      fprintf(m, "lin_len_B=%" PRIu64 "\n", r->lin_len);
      /* vk_format_get_aspect_format / format description for the converter */
      fprintf(m, "format_block_w=%u\n", fd->block.width);
      fprintf(m, "format_block_h=%u\n", fd->block.height);
      fprintf(m, "format_block_bits=%u\n", fd->block.bits);
      fclose(m);

      /* raw BO bytes */
      void *cpu = pan_kmod_bo_mmap(mem->bo, PROT_READ, MAP_SHARED, NULL);
      if (cpu != MAP_FAILED) {
         if (g_dcap.total_B + raw_len <= g_dcap.max_total_B) {
            char rawpath[1200];

            snprintf(rawpath, sizeof(rawpath), "%s.raw.bin", base);
            FILE *rf = fopen(rawpath, "wb");
            if (rf) {
               const uint8_t *p = (const uint8_t *)cpu + r->raw_off;
               size_t w = fwrite(p, 1, raw_len, rf);
               fclose(rf);
               g_dcap.total_B += raw_len;
               if (w == raw_len)
                  nraw++;
               for (size_t k = 0; k < raw_len; k++)
                  nonzero += p[k] != 0;
            }
         } else {
            g_m412cap_drop.raw_skipped_budget++;
            fprintf(sum, "SKIP raw %s (max_total_B reached)\n", base);
         }
         os_munmap(cpu, pan_kmod_bo_size(mem->bo));
      } else {
         fprintf(sum, "WARN cannot map BO for %s\n", base);
      }

      /* the linear copy (already filled by the GPU when this runs) */
      if (r->lin.cpu) {
         if (g_dcap.total_B + r->lin_len <= g_dcap.max_total_B) {
            snprintf(path, sizeof(path), "%s.lin.bin", base);
            FILE *lf = fopen(path, "wb");
            if (lf) {
               const uint8_t *p = r->lin.cpu;
               size_t w = fwrite(p, 1, r->lin_len, lf);
               fclose(lf);
               g_dcap.total_B += r->lin_len;
               if (w == r->lin_len)
                  nlin++;
               for (size_t k = 0; k < r->lin_len; k++)
                  nonzero += p[k] != 0;
            }
         } else {
            fprintf(sum, "SKIP lin %s (max_total_B reached)\n", base);
         }
      }

      fprintf(sum, "%s level=%u layer=%u fmt=%s extent=%ux%u samples=%u "
                   "raw=%" PRIu64 " lin=%" PRIu64 "\n",
              base, r->level, r->layer,
              util_format_name(r->iplane->image.props.format),
              r->img->vk.extent.width, r->img->vk.extent.height,
              r->img->vk.samples, raw_len, r->lin_len);
   }
   /* every pass's alias story, including the passes that recorded no
    * attachment at all. */
   for (unsigned p = 0; p < PANVK_DIAG_MAX_PASS_MASKS; p++) {
      if (!g_m412cap_pass_masks[p].used)
         continue;
      fprintf(sum, "# pass_masks pass=%u alias_mask=0x%x written_mask=0x%x "
                   "dropped_mask=0x%x\n",
              p, g_m412cap_pass_masks[p].alias_mask,
              g_m412cap_pass_masks[p].written_mask,
              g_m412cap_pass_masks[p].dropped_mask);
   }

   /* / PITFALLS 142: the drop counters of EVERY cap, so a truncated
    * capture can never be read as a complete one again. */
   fprintf(sum, "# limits att_dropped=%" PRIu64 " draw_dropped=%" PRIu64
                " tex_dropped=%" PRIu64 " raw_budget_skipped=%" PRIu64
                " max_passes_hit=%" PRIu64 " max_images_hit=%" PRIu64 "\n",
           g_m412cap_drop.att_overflow, g_m412cap_drop.draw_overflow,
           g_m412cap_drop.tex_overflow, g_m412cap_drop.raw_skipped_budget,
           g_m412cap_drop.max_passes_hit, g_m412cap_drop.max_images_hit);
   fprintf(sum, "# raw files=%u linear files=%u total_B=%" PRIu64
                " nonzero_bytes=%" PRIu64 " zero=%s\n",
           nraw, nlin, g_dcap.total_B, nonzero, nonzero ? "no" : "yes");
   fprintf(sum, "# outdir=%s conf=%s\n", g_dcap.outdir, g_dcap.conf_path);
   fclose(sum);
   M412CAP_EXTRA_META();
   mesa_loge("PANVK-DIAG capture: attempt %u/%u wrote %u attachments (%u raw, "
             "%u linear, nonzero=%" PRIu64 "B) to %s",
             g_dcap.attempt, g_dcap.max_attempts, g_dcap.n, nraw, nlin, nonzero,
             g_dcap.outdir);
   return nonzero != 0;
}

/* Called at the end of every render pass (after the attachment resolve). */
void
panvk_per_arch(panvk_diag_capture_pass)(struct panvk_cmd_buffer *cmdbuf,
                                        struct panvk_device *dev)
{
   pthread_mutex_lock(&g_dcap.lock);
   if (!g_dcap.inited)
      panvk_diag_conf();
   if (!g_dcap.enabled || g_dcap.state == 3) {
      pthread_mutex_unlock(&g_dcap.lock);
      return;
   }

   double now = panvk_diag_now_s();

   switch (g_dcap.state) {
   case 0: /* idle: has the trigger time arrived? */
      if (now < g_dcap.dump_at_s || now < g_dcap.t_next_attempt) {
         pthread_mutex_unlock(&g_dcap.lock);
         return;
      }
      if (now > g_dcap.retry_until_s) {
         mesa_loge("PANVK-DIAG capture: no non-zero frame before t=%.1fs, "
                   "giving up after %u attempts", g_dcap.retry_until_s,
                   g_dcap.attempt);
         g_dcap.state = 3;
         pthread_mutex_unlock(&g_dcap.lock);
         return;
      }
      mesa_loge("PANVK-DIAG capture: triggered at t=%.3fs (dump_at_s=%g), "
                "waiting for the next submit to start a whole frame "
                "(attempt %u/%u)",
                now, g_dcap.dump_at_s, g_dcap.attempt + 1, g_dcap.max_attempts);
      g_dcap.state = 4;
      pthread_mutex_unlock(&g_dcap.lock);
      return;
   case 4: /* finish the frame that is in flight at the trigger */
      pthread_mutex_unlock(&g_dcap.lock);
      return;
   case 5: /* the next frame starts here: open the window on its first pass */
      g_dcap.attempt++;
      g_dcap.state = 1;
      g_dcap.t_open = now;
      g_dcap.n = 0;
      g_dcap.pass_n = 0;
      g_dcap.pass_seq = 0;
      g_dcap.total_B = 0;
      break;
   case 1: /* capturing: bound by time and pass count, NOT by the next submit
            * -- Eden submits once per render pass, so "until the next submit"
            * captured exactly one pass (first real frame). */
      if ((now - g_dcap.t_open) * 1000.0 > g_dcap.window_ms ||
          g_dcap.pass_seq >= g_dcap.max_passes) {
         if (g_dcap.pass_seq >= g_dcap.max_passes)
            g_m412cap_drop.max_passes_hit++;
         g_dcap.state = 2;
         g_dcap.t_closed = now;
         pthread_mutex_unlock(&g_dcap.lock);
         return;
      }
      break;
   case 2: /* frame submitted: wait a moment for the GPU, then dump it */
      if ((now - g_dcap.t_closed) * 1000.0 < 20.0) {
         pthread_mutex_unlock(&g_dcap.lock);
         return;
      }
      if (panvk_diag_write_files()) {
         g_dcap.state = 3;
      } else if (g_dcap.attempt < g_dcap.max_attempts) {
         /* All-zero frame: this happens while the game is still booting (the
          * trigger clock runs from driver load, which is long before the game
          * renders anything).  Try the next frame instead of shipping a dump
          * that says nothing. */
         mesa_loge("PANVK-DIAG capture: attempt %u was all-zero, re-arming in "
                   "%.1fs (deadline t=%.1fs)", g_dcap.attempt,
                   g_dcap.retry_interval_s, g_dcap.retry_until_s);
         g_dcap.t_next_attempt = now + g_dcap.retry_interval_s;
         g_dcap.state = 4;
      } else {
         mesa_loge("PANVK-DIAG capture: %u attempts all zero, giving up",
                   g_dcap.attempt);
         g_dcap.state = 3;
      }
      pthread_mutex_unlock(&g_dcap.lock);
      return;
   default: /* 3 = done */
      pthread_mutex_unlock(&g_dcap.lock);
      return;
   }

   unsigned pass = g_dcap.pass_seq++;
   M412CAP_PASS_NOTE(pass);
   g_dcap.pass_n = 0;
   struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;

   /* the pass's alias story. alias_mask = colour attachments sharing
    * memory, written_mask = written by some draw, dropped_mask = store turned
    * off by the fix. */
   g_m412cap_cur_masks.alias_mask = render->color_alias_mask;
   g_m412cap_cur_masks.written_mask = render->color_written;
   g_m412cap_cur_masks.dropped_mask = render->color_dropped;
   m412cap_note_pass_masks(pass, render->color_alias_mask, render->color_written,
                           render->color_dropped);

   for (unsigned i = 0; i < MAX_RTS; i++) {
      struct panvk_image_view *iv = render->color_attachments.iviews[i];
      if (!iv)
         continue;
      char kind[PANVK_DIAG_KIND_LEN];
      snprintf(kind, sizeof(kind), "color%u", i);
      panvk_diag_add(cmdbuf, dev, iv, kind, pass, i);
   }
   if (render->z_attachment.iview) {
      char kind[PANVK_DIAG_KIND_LEN];
      snprintf(kind, sizeof(kind), "depth");
      panvk_diag_add(cmdbuf, dev, render->z_attachment.iview, kind, pass,
                     MAX_RTS + 0);
   }
   if (render->s_attachment.iview &&
       render->s_attachment.iview != render->z_attachment.iview) {
      char kind[PANVK_DIAG_KIND_LEN];
      snprintf(kind, sizeof(kind), "stencil");
      panvk_diag_add(cmdbuf, dev, render->s_attachment.iview, kind, pass,
                     MAX_RTS + 1);
   }

   pthread_mutex_unlock(&g_dcap.lock);
}

/* Called from vkQueueSubmit: a queue submit ends the triggered frame, so the
 * capture window closes here; the dump follows once the frame had time to
 * finish (and never before, so the raw reads see completed GPU writes). */
void
panvk_per_arch(panvk_diag_notify_submit)(void)
{
   pthread_mutex_lock(&g_dcap.lock);
   if (!g_dcap.inited)
      panvk_diag_conf();
   if (!g_dcap.enabled || g_dcap.state == 3) {
      pthread_mutex_unlock(&g_dcap.lock);
      return;
   }
   double now = panvk_diag_now_s();
   M412CAP_NOTE_SUBMIT();
   if (g_dcap.state == 4) {
      /* the trigger frame is over; the *next* frame will be captured whole */
      g_dcap.state = 5;
   } else if (g_dcap.state == 2 &&
              (now - g_dcap.t_closed) * 1000.0 >= 20.0) {
      if (panvk_diag_write_files()) {
         g_dcap.state = 3;
      } else if (g_dcap.attempt < g_dcap.max_attempts) {
         mesa_loge("PANVK-DIAG capture: attempt %u was all-zero, re-arming in "
                   "%.1fs", g_dcap.attempt, g_dcap.retry_interval_s);
         g_dcap.t_next_attempt = panvk_diag_now_s() + g_dcap.retry_interval_s;
         g_dcap.state = 4;
      } else {
         g_dcap.state = 3;
      }
   }
   pthread_mutex_unlock(&g_dcap.lock);
}

#define M412CAP_MAX_TEX      4096
#define M412CAP_MAX_DRAW     1024
#define M412CAP_MAX_ATT      96
#define M412CAP_MAX_ELEM     8
#define M412CAP_MAX_PASS     64
#define M412CAP_RAW_LIMIT_B  (16u << 20)
/* The depth linear-copy guarantee: at most this many re-dumps and this many
 * extra bytes when the normal budget skipped a depth/stencil linear dump. */
#define M412CAP_DEPTH_REDUMP_MAX 8
#define M412CAP_DEPTH_REDUMP_B   (64u << 20)

struct m412cap_att {
   unsigned idx;          /* index into g_dcap.imgs[] */
   unsigned pass;         /* pass index inside the capture window */
   unsigned att;
   uint64_t frame_index;  /* queue-submit counter AT RECORD TIME */
   uint64_t bo_va;
   uint64_t bo_size;
   uint64_t raw_off;
   double t_record_ms;
   /* the tile-buffer geometry the framebuffer descriptor of this pass is
    * built from. Recorded here and not on the draw record because the tile size
    * is chosen lazily: at the draw hook of the first draw of a pass it is still
    * 0, while at the end of the pass (where the attachments are recorded) it is
    * final. */
   uint16_t tile_size_px;
   uint32_t tile_rt_alloc_B, tile_rt_budget_B, tile_z_budget_B;
   uint8_t fb_rt_count, fb_sample_count;
};

struct m412cap_tex {
   struct panvk_image *img;
   struct panvk_image_plane *iplane;
   struct panvk_image_view *view;
   unsigned draw;         /* window-wide draw sequence number */
   unsigned pass;
   unsigned idx_in_draw;
   unsigned set, binding, elem;
   unsigned user_stages;  /* stages whose shader references the set */
   VkDescriptorType type;
   uint64_t frame_index;  /* queue-submit counter at the draw */
   uint64_t raw_off, raw_len;

   /* the bytes the GPU actually reads for this binding (the texture
    * descriptor and, for a combined image sampler, the sampler descriptor),
    * copied out of the descriptor set's own mapped memory, plus the answer to
    * "is that address / is the image's plane base inside a BO we still own?".
    * The device run could only say "this texture's bytes are right in
    * memory"; these fields say whether the descriptor the GPU sees points at
    * that memory at all.
    */
   uint32_t tdesc_idx;    /* slot panvk_get_desc_index() says we should read */
   int32_t slot_plane_va; /* first slot whose bytes contain the plane base VA */
   int32_t slot_extent;   /* first slot whose Texture Width/Height match this image */
   uint8_t tdesc[PANVK_DESCRIPTOR_SIZE];
   uint8_t sdesc[PANVK_DESCRIPTOR_SIZE];
   bool has_tdesc, has_sdesc;
   uint64_t tdesc_dev;    /* GPU address of the texture descriptor slot */
   bool plane_in_bo;      /* plane base is inside a live BO */
   bool desc_va_in_bo;    /* some VA-looking word in tdesc is a live BO VA */
   uint64_t desc_va_hit;  /* that word (0 when none) */
   bool desc_va_suspect;  /* a VA-looking word that is NOT in any live BO */
   uint64_t desc_va_miss; /* the first such word */

   /* The genxml decode of the texture descriptor the GPU fetches, and of the
    * plane descriptor its `Surfaces` word points at.  The texture descriptor
    * alone cannot say which memory a texture reads: the address lives in the
    * plane descriptor, one indirection further.  Both are decoded against
    * src/panfrost/genxml/v15.xml, not against this tool's field names.
    * Texture: Width-1 word1[0:15], Height-1 word1[16:31],
    * Levels-1 word2[16:20], Surfaces word4[0:63]
    * Plane Header: Type/Plane type word0[0:7]
    * (Generic|AFBC|AFRC|Chroma) Plane: Pointer word2[0:47]
    */
   int32_t  gx_width, gx_height, gx_levels;  /* -1 when the slot is not a Texture */
   bool     gx_extent_ok;      /* decoded extent == this image's extent */
   uint64_t surf_va;           /* Texture.Surfaces, 0 when not decodable */
   bool     plane_read;        /* the plane descriptor could be mapped+read */
   uint32_t plane_type;        /* Plane Header.Plane type */
   uint64_t plane_ptr;         /* Plane.Pointer from the plane descriptor */
   bool     plane_ptr_is_base; /* plane_ptr == this image plane's base VA */
   bool     plane_ptr_in_bo;   /* plane_ptr is inside a live BO */

   /* What the sampled data looks like: the bytes this tool actually read out of
    * the plane, and how many of them are non-zero.  A texture whose memory is
    * entirely zero samples as zero no matter what the descriptor says, which is
    * what separates "the descriptor/address is wrong" from "the data is not
    * there". */
   uint64_t raw_read_B, raw_nonzero_B;
   unsigned raw_nonzero_permille;
};

struct m412cap_draw {
   unsigned seq;          /* window-wide draw sequence number */
   unsigned pass;
   uint64_t frame_index;
   uint32_t used_sets;
   unsigned n_sets;
   unsigned push_sets;    /* of n_sets, how many came from push descriptors */
   unsigned n_color_att;  /* color attachments of this draw's render pass */
   unsigned n_tex;
   unsigned n_tex_bound;
   unsigned vertex_count, instance_count;
   bool vk_meta;
   bool fs_can_discard;
   bool fs_discard, fs_terminate, fs_demote, has_nir;

   /* the colour-output side of this draw.
    *
    * The capture could only count colour attachments, so "RT1..RT4 of the
    * G-buffer pass hold nothing" had no way to distinguish "the store was never
    * programmed" from "the GPU dropped the render target". These fields answer
    * that from the dump alone:
    * - which image each colour attachment is (format, extent, modifier,
    * usage, plane base VA) -- an attachment that aliases another one's BO
    * stops the dump from being read as if it were a fresh render target;
    * - the pipeline's colour write mask and blend enable for that attachment,
    * which is what the framebuffer descriptor writer consumes;
    * - the blend descriptor bytes the driver emitted for it;
    * - the tile-buffer geometry the framebuffer descriptor is built from;
    * - the gl_frag_result locations the fragment shader writes.
    */
   struct m412cap_rt {
      int32_t vk_format;
      uint32_t width, height;
      uint64_t modifier;
      uint64_t usage;
      uint64_t plane_va;
      uint64_t bo_size;
      uint64_t blend_desc;
      uint8_t present, afbc, write_mask, blend_enable, blend_desc_enable, has_plane;
   } rt[MAX_RTS];
   uint64_t fs_outputs_written;
   uint64_t fs_nir_outputs_written;
};

static struct m412cap_att g_m412cap_att[M412CAP_MAX_ATT];
static unsigned g_m412cap_att_n;
static struct m412cap_tex g_m412cap_tex[M412CAP_MAX_TEX];
static unsigned g_m412cap_tex_n;
static struct m412cap_draw g_m412cap_draw[M412CAP_MAX_DRAW];
static unsigned g_m412cap_draw_n;
static unsigned g_m412cap_draw_total;
static unsigned g_m412cap_tex_total;
static unsigned g_m412cap_tex_too_big;
static uint64_t g_m412cap_tex_raw_B;
static uint64_t g_m412cap_submits;
static uint64_t g_m412cap_er_seq;
/* EndRendering counter per pass, stamped with the window it belongs to.  It is
 * NOT cleared by m412cap_reset(): panvk_diag_capture_pass() notes pass 0 before
 * the first attachment of the window is recorded, so a reset triggered from
 * that recording would wipe it.  Stale entries are filtered by window id. */
static struct {
   unsigned win;
   unsigned seq;
} g_m412cap_pass_er[M412CAP_MAX_PASS];
static unsigned g_m412cap_win = ~0u;
static _Thread_local bool g_m412cap_in_extra;

/* N textures per draw: the conf file's max_tex_per_draw (default 4). */
static unsigned
m412cap_max_tex_per_draw(void)
{
   return g_m412cap_max_tex;
}

static void
m412cap_reset(unsigned win)
{
   g_m412cap_win = win;
   g_m412cap_att_n = 0;
   g_m412cap_tex_n = 0;
   g_m412cap_draw_n = 0;
   g_m412cap_draw_total = 0;
   g_m412cap_tex_total = 0;
   g_m412cap_tex_too_big = 0;
   g_m412cap_tex_raw_B = 0;
   /* the drop counters and the per-pass masks belong to the window. */
   memset(&g_m412cap_drop, 0, sizeof(g_m412cap_drop));
   memset(g_m412cap_pass_masks, 0, sizeof(g_m412cap_pass_masks));
}

/* The EndRendering sequence number of a pass of the CURRENT window (0 when the
 * pass belongs to an older window or was never noted). */
static unsigned
m412cap_pass_id(unsigned pass)
{
   if (pass >= M412CAP_MAX_PASS || g_m412cap_pass_er[pass].win != g_dcap.attempt)
      return 0;
   return g_m412cap_pass_er[pass].seq;
}

/* Does this draw's fragment shader contain discard/terminate?
 *
 * pan_shader_info.fs.can_discard is the always-available answer: it is
 * nir_shader_info.fs.uses_discard, which nir_gather_info sets for every discard
 * form of this tree (demote/demote_if and terminate/terminate_if).  The NIR
 * scan separates demote from terminate, but it only ran when the shader was
 * actually compiled from NIR -- a warm on-disk shader cache
 * (ENABLE_SHADER_CACHE is on) reuses the compiled variant without calling
 * panvk_compile_nir(), and then only can_discard is available. */
static unsigned
m412cap_has_discard(const struct m412cap_draw *d)
{
   if (d->has_nir)
      return (d->fs_discard || d->fs_terminate) ? 1u : 0u;
   return d->fs_can_discard ? 1u : 0u;
}

static const char *
m412cap_desc_type_name(VkDescriptorType t)
{
   switch (t) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return "SAMPLER";
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return "COMBINED_IMAGE_SAMPLER";
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      return "SAMPLED_IMAGE";
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      return "STORAGE_IMAGE";
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return "INPUT_ATTACHMENT";
   default:
      return "?";
   }
}

static bool
m412cap_is_image_type(VkDescriptorType t)
{
   return t == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
          t == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
          t == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
          t == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}

void
panvk_per_arch(panvk_m412_cap_note_submit)(void)
{
   __atomic_add_fetch(&g_m412cap_submits, 1, __ATOMIC_RELAXED);
}

/* Stamp a pass with a process-global sequence number, unless this window
 * already stamped it. Two callers race to be first on purpose: the draw hook
 * (a pass is known as soon as its first draw is recorded) and
 * panvk_diag_capture_pass() (a pass with no draw at all). The idempotence
 * matters because the pass that CLOSES the window returns from
 * panvk_diag_capture_pass() before the code reaches its pass_note line,
 * so without the draw-side stamp that pass would stay at render_pass_id=0. */
static void
m412cap_note_pass(unsigned pass)
{
   uint64_t seq;

   if (pass >= M412CAP_MAX_PASS)
      return;
   if (g_m412cap_pass_er[pass].win == g_dcap.attempt)
      return;   /* already stamped by the other caller -- do not burn a number */
   seq = __atomic_add_fetch(&g_m412cap_er_seq, 1, __ATOMIC_RELAXED);
   g_m412cap_pass_er[pass].win = g_dcap.attempt;
   g_m412cap_pass_er[pass].seq = (unsigned)seq;
}

void
panvk_per_arch(panvk_m412_cap_pass_note)(unsigned pass)
{
   m412cap_note_pass(pass);
}

/* caller holds g_dcap.lock */
static bool
m412cap_record_tex(struct m412cap_draw *d, unsigned set_idx,
                   const struct panvk_descriptor_set *set,
                   const struct panvk_descriptor_set_layout *set_layout,
                   unsigned binding,
                   unsigned elem, const void *ivh, VkDescriptorType type,
                   unsigned user_stages)
{
   VK_FROM_HANDLE(panvk_image_view, view, (VkImageView)(uintptr_t)ivh);
   struct panvk_image *img;
   struct panvk_image_plane *ip;
   struct m412cap_tex *t;
   VkImageAspectFlags aspect;
   unsigned plane;

   if (!view || !view->vk.image)
      return false;

   img = container_of(view->vk.image, struct panvk_image, vk);
   aspect = view->vk.aspects;
   if (aspect == 0)
      aspect = vk_format_is_depth_or_stencil(img->vk.format)
                  ? VK_IMAGE_ASPECT_DEPTH_BIT
                  : VK_IMAGE_ASPECT_COLOR_BIT;
   plane = panvk_plane_index(img, aspect);
   if (plane >= img->plane_count)
      return false;
   ip = &img->planes[plane];
   if (!ip->mem)
      return false;
   if (g_m412cap_tex_n >= M412CAP_MAX_TEX) {
      g_m412cap_drop.tex_overflow++;
      return false;
   }

   t = &g_m412cap_tex[g_m412cap_tex_n++];
   memset(t, 0, sizeof(*t));
   t->img = img;
   t->iplane = ip;
   t->view = view;
   t->draw = d->seq;
   t->pass = d->pass;
   t->idx_in_draw = d->n_tex;
   t->set = set_idx;
   t->binding = binding;
   t->elem = elem;
   t->user_stages = user_stages;
   t->type = type;
   t->frame_index = __atomic_load_n(&g_m412cap_submits, __ATOMIC_RELAXED);
   t->raw_off = ip->mem_offset;
   t->raw_len = ip->plane.layout.data_size_B;
   if (t->raw_len == 0)
      t->raw_len = MAX2(ip->plane.layout.slices[0].size_B, 1);

   /* the descriptor bytes the GPU reads. The offsets come from the same
    * panvk_get_desc_index() the descriptor writers use, so this is the slot the
    * GPU fetches, not a re-emission.
    *
    * (1b) self-check: the container run of 2026-09-30 showed that slot
    * holding a *different* texture than the recorded draw (Width-1=64/Height-1=32
    * for a 65x33 image while the draw recorded 256x128/mips=9), so the assumed
    * index is not automatically the slot the GPU fetches. These three fields
    * make that checkable from the dump alone: where the plane base VA actually
    * appears, and which slot carries this image's extent.
    */
   {
      const struct panvk_descriptor_set_binding_layout *bl =
         &set_layout->bindings[binding];
      struct pan_kmod_dev *kdev = view->vk.base.device
                                     ? to_panvk_device(view->vk.base.device)->kmod.dev
                                     : NULL;

      t->plane_in_bo = kdev && pan_kmod_bo_va_is_live(kdev, ip->plane.base);

      t->tdesc_idx = panvk_get_desc_index(bl, elem, TEX_SUBDESC(0));
      t->slot_plane_va = -1;
      t->slot_extent = -1;
      if (set->descs.host) {
         const uint32_t ti = panvk_get_desc_index(bl, elem, TEX_SUBDESC(0));

         /* (1b): is the plane base anywhere in this set at all? */
         for (unsigned j = 0; j < set_layout->desc_count && t->slot_plane_va < 0; j++) {
            const uint8_t *sj = (const uint8_t *)set->descs.host +
                                (size_t)j * PANVK_DESCRIPTOR_SIZE;

            for (unsigned w = 0; w + 8 <= PANVK_DESCRIPTOR_SIZE; w += 8) {
               uint64_t v;

               memcpy(&v, sj + w, 8);
               if (v == ip->plane.base) {
                  t->slot_plane_va = (int32_t)j;
                  break;
               }
            }
         }
         /* ... and which slot carries this image's extent (v15 Texture: Width at
          * word 1 bits 0..15, Height at bits 16..31, both minus one)? */
         for (unsigned j = 0; j < set_layout->desc_count && t->slot_extent < 0; j++) {
            const uint8_t *sj = (const uint8_t *)set->descs.host +
                                (size_t)j * PANVK_DESCRIPTOR_SIZE;
            uint32_t w1;

            memcpy(&w1, sj + 4, 4);
            if (((w1 & 0xffff) + 1) == img->vk.extent.width &&
                ((w1 >> 16) + 1) == img->vk.extent.height)
               t->slot_extent = (int32_t)j;
         }
         if (ti < set_layout->desc_count) {
            memcpy(t->tdesc, (const char *)set->descs.host + ti * PANVK_DESCRIPTOR_SIZE,
                   sizeof(t->tdesc));
            t->has_tdesc = true;
            t->tdesc_dev = set->descs.dev + (uint64_t)ti * PANVK_DESCRIPTOR_SIZE;
            if (kdev) {
               for (unsigned w = 0; w + 8 <= sizeof(t->tdesc); w += 8) {
                  uint64_t v;
                  memcpy(&v, t->tdesc + w, sizeof(v));
                  /* A VA candidate: page aligned, at least one page, inside the
                   * 48-bit space this process maps. */
                  if (v < 0x1000 || (v & 0xfff) || v >= (1ull << 48))
                     continue;
                  if (pan_kmod_bo_va_is_live(kdev, v)) {
                     t->desc_va_in_bo = true;
                     if (!t->desc_va_hit)
                        t->desc_va_hit = v;
                  } else if (!t->desc_va_suspect) {
                     t->desc_va_suspect = true;
                     t->desc_va_miss = v;
                  }
               }
            }
         }
         if (bl->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
             bl->type == VK_DESCRIPTOR_TYPE_SAMPLER) {
            const uint32_t si = panvk_get_desc_index(bl, elem, SAMPLER_SUBDESC(0));
            if (si < set_layout->desc_count) {
               memcpy(t->sdesc, (const char *)set->descs.host + si * PANVK_DESCRIPTOR_SIZE,
                      sizeof(t->sdesc));
               t->has_sdesc = true;
            }
         }
      }
   }
   return true;
}

void
panvk_per_arch(panvk_m412_cap_draw)(struct panvk_cmd_buffer *cmdbuf,
                                    const struct panvk_draw_info *draw)
{
   struct panvk_cmd_graphics_state *gfx;
   struct panvk_descriptor_state *ds;
   const struct panvk_shader_variant *fsv;
   struct m412cap_draw *d;
   unsigned used = 0;
   unsigned max_tex;
   double now;

   pthread_mutex_lock(&g_dcap.lock);
   if (!g_dcap.inited)
      panvk_diag_conf();
   if (!g_dcap.enabled || g_dcap.state == 3) {
      pthread_mutex_unlock(&g_dcap.lock);
      return;
   }
   now = panvk_diag_now_s();
   if (g_dcap.state == 5) {
      /* The frame after the trigger frame starts here.  panvk_diag_capture_pass()
       * does the same for a frame whose first pass has no draw; both guard on
       * state == 5, so exactly one of them opens the window. */
      g_dcap.attempt++;
      g_dcap.state = 1;
      g_dcap.t_open = now;
      g_dcap.n = 0;
      g_dcap.pass_n = 0;
      g_dcap.pass_seq = 0;
      g_dcap.total_B = 0;
   }
   if (g_dcap.state != 1) {
      pthread_mutex_unlock(&g_dcap.lock);
      return;
   }
   if (g_m412cap_win != g_dcap.attempt)
      m412cap_reset(g_dcap.attempt);

   if (g_m412cap_draw_n >= M412CAP_MAX_DRAW) {
      g_m412cap_drop.draw_overflow++;
      g_m412cap_draw_total++;
      pthread_mutex_unlock(&g_dcap.lock);
      return;
   }

   gfx = &cmdbuf->state.gfx;
   d = &g_m412cap_draw[g_m412cap_draw_n];
   memset(d, 0, sizeof(*d));
   d->seq = g_m412cap_draw_total++;
   d->pass = g_dcap.pass_seq;
   m412cap_note_pass(d->pass);
   d->frame_index = __atomic_load_n(&g_m412cap_submits, __ATOMIC_RELAXED);
   d->vk_meta = gfx->vk_meta;
   if (draw) {
      d->vertex_count = draw->vertex.count;
      d->instance_count = draw->instance.count;
   }

   if (gfx->vs.shader)
      used |= gfx->vs.shader->desc_info.used_set_mask;
   if (gfx->fs.shader)
      used |= gfx->fs.shader->desc_info.used_set_mask;
   d->used_sets = used;

   for (unsigned i = 0; i < MAX_RTS; i++) {
      struct panvk_image_view *iv = gfx->render.color_attachments.iviews[i];
      struct m412cap_rt *rt = &d->rt[i];

      if (!iv)
         continue;
      d->n_color_att++;
      rt->present = 1;
      rt->vk_format = (int32_t)iv->vk.format;
      rt->width = iv->vk.image ? iv->vk.image->extent.width : 0;
      rt->height = iv->vk.image ? iv->vk.image->extent.height : 0;
      rt->usage = iv->vk.image ? (uint64_t)iv->vk.image->usage : 0;
      rt->write_mask = (uint8_t)cmdbuf->vk.dynamic_graphics_state.cb
                                  .attachments[i].write_mask;
      rt->blend_enable = cmdbuf->vk.dynamic_graphics_state.cb
                            .attachments[i].blend_enable ? 1 : 0;
      /* The 64-bit shader-half blend descriptor the driver pushes for this
       * location (see panvk_vX_blend.c: it is BLEND.opaque[2..3], i.e. the
       * Internal part; the hardware half with Blend.Enable lives in the
       * framebuffer descriptor's blend array). */
      rt->blend_desc = gfx->fs.blend_descs[i];
      if (iv->vk.image) {
         struct panvk_image *img = container_of(iv->vk.image, struct panvk_image, vk);

         rt->modifier = img->planes[0].image.props.modifier;
         rt->afbc = drm_is_afbc(rt->modifier) ? 1 : 0;
         if (img->plane_count && img->planes[0].mem) {
            rt->has_plane = 1;
            rt->plane_va = img->planes[0].mem->addr.dev;
            rt->bo_size = (uint64_t)pan_kmod_bo_size(img->planes[0].mem->bo);
         }
      }
   }

   fsv = gfx->fs.shader ? panvk_shader_hw_variant(gfx->fs.shader) : NULL;
   if (fsv) {
      d->fs_can_discard = fsv->info.fs.can_discard;
      d->has_nir = panvk_m412_cap_nir_flags(fsv, MESA_SHADER_FRAGMENT,
                                            &d->fs_discard, &d->fs_terminate,
                                            &d->fs_demote);
      /* which gl_frag_result locations this fragment shader writes.
       * The value comes from the compiled shader's own pan_shader_info, so it is
       * available even when the process never compiled the NIR (the device run
       * of 2026-10-01 12:0x had a warm on-disk shader cache and the NIR census
       * missed on all 1024 draws); fs_nir_outputs_written keeps the NIR answer
       * for the case where both exist. */
      d->fs_outputs_written = fsv->info.outputs_written;
      d->fs_nir_outputs_written = panvk_m412_cap_nir_outputs(fsv, MESA_SHADER_FRAGMENT);
   }

   max_tex = m412cap_max_tex_per_draw();
   ds = &gfx->desc_state;
   for (unsigned s = 0; s < MAX_SETS; s++) {
      const struct panvk_descriptor_set *set = NULL;
      const struct panvk_descriptor_set_layout *set_layout = NULL;

      if (!(used & (1u << s)))
         continue;
      set = ds->sets[s] ? ds->sets[s] : ds->push_sets[s];
      if (!set)
         continue;
      /* A push set carries no layout at draw time -- the push path assigns one
       * for the duration of the write and clears it again -- so the set alone
       * cannot be walked.  The push hook kept a copy; use it, otherwise every
       * texture a push descriptor binds is invisible to this tool. */
      set_layout =
         set->layout
            ? set->layout
            : (const struct panvk_descriptor_set_layout *)
                 panvk_m412_cap_push_layout(set);
      if (!set_layout)
         continue;
      d->n_sets++;
      if (!set->layout)
         d->push_sets++;
      for (unsigned b = 0; b < set_layout->binding_count; b++) {
         const struct panvk_descriptor_set_binding_layout *bl =
            &set_layout->bindings[b];
         unsigned hits = 0;

         if (!m412cap_is_image_type(bl->type))
            continue;
         for (unsigned e = 0; e < M412CAP_MAX_ELEM; e++) {
            const void *ivh =
               panvk_m412_cap_lookup_iview(set, set_layout, b, e);
            unsigned stages = 0;

            if (!ivh) {
               if (hits)
                  break;
               continue;
            }
            hits++;
            d->n_tex_bound++;
            g_m412cap_tex_total++;
            if (d->n_tex >= max_tex)
               continue;
            if (gfx->fs.shader)
               stages |= 2;
            if (gfx->vs.shader)
               stages |= 1;
            if (m412cap_record_tex(d, s, set, set_layout, b, e, ivh, bl->type,
                                   stages))
               d->n_tex++;
         }
      }
   }
   g_m412cap_draw_n++;
   pthread_mutex_unlock(&g_dcap.lock);
}

void
panvk_per_arch(panvk_m412_cap_att_note)(unsigned idx, unsigned pass,
                                        unsigned att)
{
   struct panvk_diag_cap_img *r;
   struct m412cap_att *a;

   if (g_m412cap_win != g_dcap.attempt)
      m412cap_reset(g_dcap.attempt);
   if (idx >= PANVK_DIAG_MAX_CAP || g_m412cap_att_n >= M412CAP_MAX_ATT)
      return;

   r = &g_dcap.imgs[idx];
   a = &g_m412cap_att[g_m412cap_att_n++];
   memset(a, 0, sizeof(*a));
   a->idx = idx;
   a->pass = pass;
   a->att = att;
   a->frame_index = __atomic_load_n(&g_m412cap_submits, __ATOMIC_RELAXED);
   a->raw_off = r->raw_off;
   if (r->iplane && r->iplane->mem) {
      a->bo_va = r->iplane->mem->addr.dev;
      a->bo_size = (uint64_t)pan_kmod_bo_size(r->iplane->mem->bo);
   }
   a->t_record_ms = (panvk_diag_now_s() - g_dcap.t_open) * 1000.0;
   a->tile_size_px = g_m412cap_cur_fb.tile_size_px;
   a->tile_rt_alloc_B = g_m412cap_cur_fb.tile_rt_alloc_B;
   a->tile_rt_budget_B = g_m412cap_cur_fb.tile_rt_budget_B;
   a->tile_z_budget_B = g_m412cap_cur_fb.tile_z_budget_B;
   a->fb_rt_count = g_m412cap_cur_fb.fb_rt_count;
   a->fb_sample_count = g_m412cap_cur_fb.fb_sample_count;
}

/* ------------------------------------------------------------ the dump ---- */

/* One bit field out of a packed descriptor, little-endian, endian-neutral.
 * `start_bit` is the absolute bit position: genxml writes a field as
 * start="word:bit", i.e. word * 32 + bit. */
static uint64_t
m412cap_bits(const uint8_t *p, unsigned start_bit, unsigned bits)
{
   uint64_t v = 0;

   for (unsigned i = 0; i < bits; i++) {
      const unsigned b = start_bit + i;

      v |= (uint64_t)((p[b >> 3] >> (b & 7)) & 1u) << i;
   }
   return v;
}

/* Decode the descriptor the GPU really fetches and follow its indirection.
 *
 * The texture descriptor is only half the answer: its `Surfaces` word is an
 * address, and the memory a texture reads is named by the *plane descriptor*
 * that address points at.  Both are decoded against src/panfrost/genxml/v15.xml
 * (Texture / Plane Header / Generic|AFBC|AFRC|Chroma Plane), and the plane
 * pointer is then compared with the image plane's own base VA -- that is the
 * check "does the descriptor point at the memory we think this image owns". */
static void
m412cap_decode_desc(struct m412cap_tex *t, struct pan_kmod_dev *kdev)
{
   const uint8_t *d = t->tdesc;
   uint64_t off = 0, map_size = 0;
   void *map;
   const uint8_t *p;

   t->gx_width = t->gx_height = t->gx_levels = -1;
   if (!t->has_tdesc ||
       m412cap_bits(d, 0, 4) != 2 /* Descriptor Type: Texture */)
      return;

   t->gx_width = (int32_t)m412cap_bits(d, 32, 16) + 1;
   t->gx_height = (int32_t)m412cap_bits(d, 48, 16) + 1;
   t->gx_levels = (int32_t)m412cap_bits(d, 80, 5) + 1;
   t->gx_extent_ok =
      (uint32_t)t->gx_width ==
         MAX2(t->img->vk.extent.width >> t->view->vk.base_mip_level, 1u) &&
      (uint32_t)t->gx_height ==
         MAX2(t->img->vk.extent.height >> t->view->vk.base_mip_level, 1u);
   t->surf_va = m412cap_bits(d, 128, 64);
   if (!t->surf_va || !kdev)
      return;

   map = kbase_kmod_bo_map_va(kdev, t->surf_va, 32, &off, &map_size);
   if (!map || map == MAP_FAILED)
      return;

   p = (const uint8_t *)map + off;
   t->plane_read = true;
   t->plane_type = (uint32_t)m412cap_bits(p, 4, 4);
   /* The address field sits at word 2 for every plane type v15 has (Generic 1,
    * ASTC 4/5, AFBC 6, Chroma 2p 8, AFRC 10/11). */
   t->plane_ptr = m412cap_bits(p, 64, 48);
   t->plane_ptr_is_base = (t->plane_ptr == t->iplane->plane.base);
   t->plane_ptr_in_bo = pan_kmod_bo_va_is_live(kdev, t->plane_ptr);
   os_munmap(map, map_size);
}

static void
m412cap_hex(const uint8_t *p, unsigned n, char *out, size_t out_len)
{
   size_t off = 0;

   out[0] = 0;
   for (unsigned i = 0; i < n && off + 3 < out_len; i++)
      off += (size_t)snprintf(out + off, out_len - off, "%02x", p[i]);
}

/* Local copy of the usage-bit names: panvk_physical_device.c has the same
 * helper for the histogram, but it is file-static and this file is compiled
 * once per arch. */
static void
m412cap_usage_str(uint64_t usage, char *buf, size_t len)
{
   static const struct {
      uint64_t bit;
      const char *name;
   } names[] = {
      {VK_IMAGE_USAGE_TRANSFER_SRC_BIT, "TRANSFER_SRC"},
      {VK_IMAGE_USAGE_TRANSFER_DST_BIT, "TRANSFER_DST"},
      {VK_IMAGE_USAGE_SAMPLED_BIT, "SAMPLED"},
      {VK_IMAGE_USAGE_STORAGE_BIT, "STORAGE"},
      {VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, "COLOR_ATTACHMENT"},
      {VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, "DEPTH_STENCIL_ATTACHMENT"},
      {VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, "TRANSIENT_ATTACHMENT"},
      {VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, "INPUT_ATTACHMENT"},
   };
   size_t off = 0;

   buf[0] = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(names); i++) {
      if (!(usage & names[i].bit))
         continue;
      off += (size_t)snprintf(buf + off, off < len ? len - off : 0, "%s%s",
                              off ? "|" : "", names[i].name);
      usage &= ~names[i].bit;
   }
   if (usage)
      snprintf(buf + off, off < len ? len - off : 0, "%s0x%" PRIx64,
               off ? "|" : "", usage);
   if (!off)
      snprintf(buf, len, "0");
}

/* The decode the 1b report could not do: a depth attachment's *linear* copy is
 * a plain row-major array, so give its value range here instead of leaving the
 * reader to guess a format.  AFBC raw stays undecodable in-tree (there is no
 * AFBC block decoder in mesa; see the note in frame.txt). */
static void
m412cap_depth_lin_stats(const struct panvk_diag_cap_img *r, FILE *f)
{
   const struct util_format_description *fd =
      vk_format_description(r->img->vk.format);
   const enum pipe_format pf = r->iplane->image.props.format;
   const bool is_depth =
      (r->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;

   if (!is_depth)
      return;
   fprintf(f, "depth_lin_present=%u\n", r->lin.cpu && r->lin_len ? 1u : 0u);
   if (!r->lin.cpu || !r->lin_len)
      return;
   fprintf(f, "depth_lin_len_B=%" PRIu64 "\n", r->lin_len);
   fprintf(f, "depth_lin_row_stride_B=%" PRIu64 "\n",
           (uint64_t)DIV_ROUND_UP(MAX2(r->img->vk.extent.width >> r->level, 1u),
                                  fd->block.width) *
              (fd->block.bits / 8));

   if (pf == PIPE_FORMAT_Z32_FLOAT || pf == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
      const float *v = r->lin.cpu;
      const uint64_t n = r->lin_len / 4;
      float mn = 0.0f, mx = 0.0f;
      uint64_t nz = 0;

      if (!n)
         return;
      mn = mx = v[0];
      for (uint64_t i = 0; i < n; i++) {
         if (v[i] < mn)
            mn = v[i];
         if (v[i] > mx)
            mx = v[i];
         if (v[i] != 0.0f)
            nz++;
      }
      fprintf(f, "depth_decode=linear_f32_row_major\n");
      fprintf(f, "depth_lin_elems=%" PRIu64 "\n", n);
      fprintf(f, "depth_min=%.6g\n", mn);
      fprintf(f, "depth_max=%.6g\n", mx);
      fprintf(f, "depth_nonzero=%" PRIu64 "\n", nz);
   } else if (pf == PIPE_FORMAT_Z16_UNORM || pf == PIPE_FORMAT_Z16_UNORM_S8_UINT) {
      const uint16_t *v = r->lin.cpu;
      const uint64_t n = r->lin_len / 2;
      uint32_t mn = 0, mx = 0;
      uint64_t nz = 0;

      if (!n)
         return;
      mn = mx = v[0];
      for (uint64_t i = 0; i < n; i++) {
         if (v[i] < mn)
            mn = v[i];
         if (v[i] > mx)
            mx = v[i];
         if (v[i] != 0)
            nz++;
      }
      fprintf(f, "depth_decode=linear_u16_row_major\n");
      fprintf(f, "depth_lin_elems=%" PRIu64 "\n", n);
      fprintf(f, "depth_min=%.6f\n", (double)mn / 65535.0);
      fprintf(f, "depth_max=%.6f\n", (double)mx / 65535.0);
      fprintf(f, "depth_nonzero=%" PRIu64 "\n", nz);
   } else {
      fprintf(f, "depth_decode=none(format %s not handled here)\n",
              util_format_name(pf));
   }
}

void
panvk_per_arch(panvk_m412_cap_extra_meta)(void)
{
   char path[768];
   char base[640];
   char hex[80];
   char usage[192];
   const double t_dump_ms = (panvk_diag_now_s() - g_dcap.t_open) * 1000.0;
   const uint64_t frame_index =
      __atomic_load_n(&g_m412cap_submits, __ATOMIC_RELAXED);
   uint64_t depth_redump_B = 0;
   unsigned depth_redump_n = 0;
   FILE *f;

   if (g_m412cap_in_extra)
      return;
   g_m412cap_in_extra = true;
   if (g_m412cap_win != g_dcap.attempt)
      m412cap_reset(g_dcap.attempt);
   if (!g_dcap.outdir[0]) {
      g_m412cap_in_extra = false;
      return;
   }

   /* ---- 1. the two fields the 1b report asked for, per attachment -------- */
   for (unsigned i = 0; i < g_m412cap_att_n; i++) {
      const struct m412cap_att *a = &g_m412cap_att[i];
      const struct panvk_diag_cap_img *r = &g_dcap.imgs[a->idx];
      unsigned aliases = 0;

      for (unsigned j = 0; j < g_m412cap_att_n; j++) {
         if (g_m412cap_att[j].bo_va == a->bo_va)
            aliases++;
      }

      snprintf(path, sizeof(path), "%s/pass%u-att%u-%s.meta", g_dcap.outdir,
               r->pass, r->att, r->kind);
      f = fopen(path, "a");
      if (!f)
         continue;
      fprintf(f, "# ---  2-cap: frame/pass identity ---\n");
      fprintf(f, "frame_index=%" PRIu64 "\n", a->frame_index);
      fprintf(f, "frame_index_at_dump=%" PRIu64 "\n", frame_index);
      fprintf(f, "render_pass_id=%u\n",
              m412cap_pass_id(a->pass));
      fprintf(f, "end_rendering_seq=%u\n",
              m412cap_pass_id(a->pass));
      fprintf(f, "pass_in_window=%u\n", a->pass);
      fprintf(f, "window_id=%u\n", g_dcap.attempt);
      fprintf(f, "record_seq=%u\n", i);
      fprintf(f, "t_record_ms=%.3f\n", a->t_record_ms);
      fprintf(f, "t_raw_read_ms=%.3f\n", t_dump_ms);
      fprintf(f, "bo_base_va2=0x%" PRIx64 "\n", a->bo_va);
      fprintf(f, "bo_size2_B=%" PRIu64 "\n", a->bo_size);
      fprintf(f, "bo_alias_count=%u\n",
              aliases);   /* how many attachments of this window alias this BO */

      /* AFBC: the header bytes are the only part the raw dump lets a reader
       * check without a block decoder; the fields we DO understand are already
       * in the original meta above. */
      if (r->iplane && r->iplane->mem && drm_is_afbc(r->iplane->image.props.modifier)) {
         void *cpu = pan_kmod_bo_mmap(r->iplane->mem->bo, PROT_READ, MAP_SHARED,
                                      NULL);

         if (cpu != MAP_FAILED) {
            const uint64_t n = MIN2((uint64_t)32, r->raw_len);

            m412cap_hex((const uint8_t *)cpu + a->raw_off, (unsigned)n, hex,
                        sizeof(hex));
            fprintf(f, "afbc_slice_first32_hex=%s\n", hex);
            os_munmap(cpu, pan_kmod_bo_size(r->iplane->mem->bo));
         }
      }
      m412cap_depth_lin_stats(r, f);
      fclose(f);

      /* The depth linear copy is the only decodable form of an AFBC depth
       * attachment; never let the generic budget drop it. */
      if ((r->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) &&
          r->lin.cpu && r->lin_len && depth_redump_n < M412CAP_DEPTH_REDUMP_MAX &&
          depth_redump_B + r->lin_len <= M412CAP_DEPTH_REDUMP_B) {
         struct stat st;

         snprintf(path, sizeof(path), "%s/pass%u-att%u-%s.lin.bin",
                  g_dcap.outdir, r->pass, r->att, r->kind);
         if (stat(path, &st) != 0 || st.st_size <= 0) {
            FILE *lf = fopen(path, "wb");

            if (lf) {
               if (fwrite(r->lin.cpu, 1, r->lin_len, lf) == r->lin_len) {
                  depth_redump_B += r->lin_len;
                  depth_redump_n++;
               }
               fclose(lf);
            }
         }
      }
   }

   /* ---- 2. one meta per draw + one meta (and maybe raw) per texture ------ */
   for (unsigned i = 0; i < g_m412cap_draw_n; i++) {
      const struct m412cap_draw *d = &g_m412cap_draw[i];

      snprintf(path, sizeof(path), "%s/draw%u.meta", g_dcap.outdir, d->seq);
      f = fopen(path, "w");
      if (!f)
         continue;
      fprintf(f, "#  2-cap: per-draw capture record\n");
      fprintf(f, "draw=%u\n", d->seq);
      fprintf(f, "window_id=%u\n", g_dcap.attempt);
      fprintf(f, "frame_index=%" PRIu64 "\n", d->frame_index);
      fprintf(f, "pass_in_window=%u\n", d->pass);
      fprintf(f, "render_pass_id=%u\n",
              m412cap_pass_id(d->pass));
      fprintf(f, "driver_meta_draw=%u\n", d->vk_meta);
      fprintf(f, "vertex_count=%u\n", d->vertex_count);
      fprintf(f, "instance_count=%u\n", d->instance_count);
      fprintf(f, "used_sets_mask=0x%x\n", d->used_sets);
      fprintf(f, "bound_sets=%u\n", d->n_sets);
      fprintf(f, "bound_push_sets=%u\n", d->push_sets);
      fprintf(f, "color_attachments=%u\n", d->n_color_att);
      fprintf(f, "gbuffer_pass=%u\n", d->n_color_att >= 4 ? 1u : 0u);
      /* the colour-output side. fb_* is what the framebuffer descriptor
       * is built from, rt<i>_* identifies the image behind each colour
       * attachment and the state the driver emitted for it, and
       * fs_outputs_written is the NIR answer to "does the shader write
       * location >= 1 at all". */
      fprintf(f, "fs_outputs_written=0x%" PRIx64 "\n", d->fs_outputs_written);
      fprintf(f, "fs_nir_outputs_written=0x%" PRIx64 "\n", d->fs_nir_outputs_written);
      for (unsigned i = 0; i < MAX_RTS; i++) {
         const struct m412cap_rt *rt = &d->rt[i];

         if (!rt->present)
            continue;
         fprintf(f, "rt%u_present=1 vk_format=%d extent=%ux%u modifier=0x%" PRIx64
                    " afbc=%u usage=0x%" PRIx64 "\n",
                 i, rt->vk_format, rt->width, rt->height, rt->modifier,
                 rt->afbc, rt->usage);
         fprintf(f, "rt%u_state=write_mask=0x%x blend_enable=%u "
                    "blend_desc=0x%" PRIx64 "\n",
                 i, rt->write_mask, rt->blend_enable, rt->blend_desc);
         fprintf(f, "rt%u_plane=has_plane=%u va=0x%" PRIx64 " bo_size_B=%" PRIu64
                    "\n",
                 i, rt->has_plane, rt->plane_va, rt->bo_size);
      }
      fprintf(f, "textures_bound=%u\n", d->n_tex_bound);
      fprintf(f, "textures_recorded=%u\n", d->n_tex);
      fprintf(f, "max_tex_per_draw=%u\n", m412cap_max_tex_per_draw());
      /* Item 2: does this draw's fragment shader contain discard/terminate? */
      fprintf(f, "fs_can_discard=%u\n", d->fs_can_discard);
      fprintf(f, "fs_has_discard=%u\n", m412cap_has_discard(d));
      fprintf(f, "fs_discard_source=%s\n",
              d->has_nir ? "nir_scan" : "pan_shader_info.can_discard");
      fprintf(f, "fs_nir_demote=%u\n", d->fs_demote);
      fprintf(f, "fs_nir_terminate=%u\n", d->fs_terminate);
      fprintf(f, "fs_nir_scan_ok=%u\n", d->has_nir);
      for (unsigned k = 0; k < g_m412cap_tex_n; k++) {
         const struct m412cap_tex *t = &g_m412cap_tex[k];

         if (t->draw != d->seq)
            continue;
         fprintf(f, "tex%u_file=draw%u-tex%u\n", t->idx_in_draw, t->draw,
                 t->idx_in_draw);
         fprintf(f, "tex%u_set=%u binding=%u elem=%u type=%s stages=0x%x\n",
                 t->idx_in_draw, t->set, t->binding, t->elem,
                 m412cap_desc_type_name(t->type), t->user_stages);
         fprintf(f, "tex%u_fmt=%s vk_format=%d extent=%ux%ux%u mips=%u layers=%u "
                    "samples=%u tiling=%s\n",
                 t->idx_in_draw,
                 util_format_name(t->iplane->image.props.format),
                 (int)t->img->vk.format, t->img->vk.extent.width,
                 t->img->vk.extent.height, t->img->vk.extent.depth,
                 t->img->vk.mip_levels, t->img->vk.array_layers,
                 t->img->vk.samples,
                 t->img->vk.tiling == VK_IMAGE_TILING_LINEAR ? "LINEAR" : "OPTIMAL");
         fprintf(f, "tex%u_modifier=0x%" PRIx64 " afbc=%u afrc=%u "
                    "usage=0x%" PRIx64 " create_flags=0x%" PRIx64 "\n",
                 t->idx_in_draw, t->iplane->image.props.modifier,
                 (unsigned)drm_is_afbc(t->iplane->image.props.modifier),
                 (unsigned)drm_is_afrc(t->iplane->image.props.modifier),
                 (uint64_t)t->img->vk.usage, (uint64_t)t->img->vk.create_flags);
         fprintf(f, "tex%u_raw_len_B=%" PRIu64 " raw_bo_offset_B=%" PRIu64
                    " too_big=%u\n",
                 t->idx_in_draw, t->raw_len, t->raw_off,
                 t->raw_len > M412CAP_RAW_LIMIT_B ? 1u : 0u);
      }
      fclose(f);
   }

   for (unsigned i = 0; i < g_m412cap_tex_n; i++) {
      struct m412cap_tex *t = &g_m412cap_tex[i];
      const struct panvk_image_plane *ip = t->iplane;
      const uint64_t raw_cap = MIN2(t->raw_len, (uint64_t)M412CAP_RAW_LIMIT_B);
      const bool too_big = t->raw_len > M412CAP_RAW_LIMIT_B;
      bool wrote_raw = false;

      snprintf(base, sizeof(base), "%s/draw%u-tex%u", g_dcap.outdir, t->draw,
               t->idx_in_draw);
      snprintf(path, sizeof(path), "%s.meta", base);
      f = fopen(path, "w");
      if (!f)
         continue;
      m412cap_usage_str((uint64_t)t->img->vk.usage, usage, sizeof(usage));
      fprintf(f, "#  2-cap: a texture sampled by draw%u\n", t->draw);
      fprintf(f, "draw=%u\n", t->draw);
      fprintf(f, "tex=%u\n", t->idx_in_draw);
      fprintf(f, "window_id=%u\n", g_dcap.attempt);
      fprintf(f, "frame_index=%" PRIu64 "\n", t->frame_index);
      fprintf(f, "frame_index_at_dump=%" PRIu64 "\n", frame_index);
      fprintf(f, "pass_in_window=%u\n", t->pass);
      fprintf(f, "render_pass_id=%u\n",
              m412cap_pass_id(t->pass));
      fprintf(f, "set=%u\n", t->set);
      fprintf(f, "binding=%u\n", t->binding);
      fprintf(f, "elem=%u\n", t->elem);
      fprintf(f, "descriptor_type=%s\n", m412cap_desc_type_name(t->type));
      fprintf(f, "set_used_by_stages_mask=0x%x\n", t->user_stages);
      fprintf(f, "vk_format=%d\n", (int)t->img->vk.format);
      fprintf(f, "pipe_format=%s\n",
              util_format_name(ip->image.props.format));
      fprintf(f, "image_type=%d\n", (int)t->img->vk.image_type);
      fprintf(f, "extent_w=%u\n", t->img->vk.extent.width);
      fprintf(f, "extent_h=%u\n", t->img->vk.extent.height);
      fprintf(f, "extent_d=%u\n", t->img->vk.extent.depth);
      fprintf(f, "mip_levels=%u\n", t->img->vk.mip_levels);
      fprintf(f, "array_layers=%u\n", t->img->vk.array_layers);
      fprintf(f, "samples=%u\n", t->img->vk.samples);
      fprintf(f, "tiling=%u\n", (unsigned)t->img->vk.tiling);
      fprintf(f, "tiling_name=%s\n",
              t->img->vk.tiling == VK_IMAGE_TILING_LINEAR ? "LINEAR"
              : t->img->vk.tiling == VK_IMAGE_TILING_OPTIMAL ? "OPTIMAL"
                                                             : "OTHER");
      fprintf(f, "usage=0x%" PRIx64 "\n", (uint64_t)t->img->vk.usage);
      fprintf(f, "usage_bits=%s\n", usage);
      fprintf(f, "create_flags=0x%" PRIx64 "\n", (uint64_t)t->img->vk.create_flags);
      fprintf(f, "modifier=0x%" PRIx64 "\n", ip->image.props.modifier);
      fprintf(f, "mod_is_afbc=%u\n",
              (unsigned)drm_is_afbc(ip->image.props.modifier));
      fprintf(f, "mod_is_afrc=%u\n",
              (unsigned)drm_is_afrc(ip->image.props.modifier));
      fprintf(f, "view_base_mip_level=%u\n", t->view->vk.base_mip_level);
      fprintf(f, "view_base_array_layer=%u\n", t->view->vk.base_array_layer);
      fprintf(f, "view_aspects=0x%x\n", (unsigned)t->view->vk.aspects);
      fprintf(f, "set_used_by_stages=%s\n",
              t->user_stages == 3 ? "VS|FS" : t->user_stages == 2 ? "FS" : "VS");
      fprintf(f, "plane_data_size_B=%" PRIu64 "\n", ip->plane.layout.data_size_B);
      fprintf(f, "plane_array_stride_B=%" PRIu64 "\n",
              ip->plane.layout.array_stride_B);
      fprintf(f, "plane_base_va=0x%" PRIx64 "\n", ip->plane.base);
      fprintf(f, "mem_offset_B=%" PRIu64 "\n", ip->mem_offset);
      fprintf(f, "bo_base_va=0x%" PRIx64 "\n", ip->mem->addr.dev);
      fprintf(f, "bo_size_B=%" PRIu64 "\n", (uint64_t)pan_kmod_bo_size(ip->mem->bo));
      fprintf(f, "raw_bo_offset_B=%" PRIu64 "\n", t->raw_off);
      fprintf(f, "raw_len_B=%" PRIu64 "\n", t->raw_len);
      fprintf(f, "raw_written_B=%" PRIu64 "\n", too_big ? 0 : raw_cap);
      fprintf(f, "too_big=%u\n", too_big ? 1u : 0u);
      /* the GPU-side descriptors and the live-BO verdict. hex is the
       * raw 32 bytes as they sit in the descriptor set's memory, so a review
       * can decode them without trusting this tool's field names. */
      {
         char hex[2 * PANVK_DESCRIPTOR_SIZE + 1];

         fprintf(f, "plane_in_live_bo=%d\n", t->plane_in_bo ? 1 : 0);
         fprintf(f, "tdesc_idx=%u\nslot_with_plane_va=%d\nslot_with_extent=%d\n",
                 t->tdesc_idx, (int)t->slot_plane_va, (int)t->slot_extent);
         if (t->has_tdesc) {
            for (unsigned i = 0; i < sizeof(t->tdesc); i++)
               snprintf(hex + 2 * i, 3, "%02x", t->tdesc[i]);
            hex[2 * sizeof(t->tdesc)] = 0;
            fprintf(f, "tdesc_dev=0x%" PRIx64 "\ntdesc_hex=%s\n"
                       "tdesc_addr_in_live_bo=%d\ntdesc_addr_hit=0x%" PRIx64 "\n"
                       "tdesc_addr_suspect=%d\ntdesc_addr_miss=0x%" PRIx64 "\n",
                    t->tdesc_dev, hex, t->desc_va_in_bo ? 1 : 0, t->desc_va_hit,
                    t->desc_va_suspect ? 1 : 0, t->desc_va_miss);
         }
         if (t->has_sdesc) {
            for (unsigned i = 0; i < sizeof(t->sdesc); i++)
               snprintf(hex + 2 * i, 3, "%02x", t->sdesc[i]);
            hex[2 * sizeof(t->sdesc)] = 0;
            fprintf(f, "sdesc_hex=%s\n", hex);
         }
      }
      fclose(f);

      /* The descriptor decode: which memory does this binding really name?
       * It reads the descriptor and the plane descriptor out of GPU-visible
       * memory, so it does NOT depend on the raw dump and therefore runs for
       * every recorded texture -- including the ones whose raw bytes are
       * skipped (larger than max_raw_B, or the window's byte budget is used
       * up).  The device run of 2026-10-01 showed 209 of 514 textures with no
       * decode at all because this used to sit behind those two checks. */
      {
         struct pan_kmod_dev *kdev =
            t->view->vk.base.device
               ? to_panvk_device(t->view->vk.base.device)->kmod.dev
               : NULL;

         m412cap_decode_desc(t, kdev);
         /* `path` was reused for the .raw.bin name above; rebuild the meta
          * path instead of appending the decode to the raw dump. */
         snprintf(path, sizeof(path), "%s.meta", base);
         f = fopen(path, "a");
         if (f) {
            fprintf(f, "desc_texture_type=%d\n",
                    t->has_tdesc ? (int)m412cap_bits(t->tdesc, 0, 4) : -1);
            fprintf(f, "desc_texture_width=%d\ndesc_texture_height=%d\n"
                       "desc_texture_levels=%d\ndesc_extent_matches_image=%d\n",
                    t->gx_width, t->gx_height, t->gx_levels,
                    t->gx_extent_ok ? 1 : 0);
            fprintf(f, "desc_surfaces_va=0x%" PRIx64 "\n", t->surf_va);
            fprintf(f, "plane_desc_read=%d\nplane_desc_type=%u\n"
                       "plane_desc_pointer=0x%" PRIx64 "\n"
                       "plane_desc_pointer_is_plane_base=%d\n"
                       "plane_desc_pointer_delta_B=%" PRId64 "\n"
                       "plane_desc_pointer_in_live_bo=%d\n",
                    t->plane_read ? 1 : 0, t->plane_type, t->plane_ptr,
                    t->plane_ptr_is_base ? 1 : 0,
                    (int64_t)(t->plane_ptr - ip->plane.base),
                    t->plane_ptr_in_bo ? 1 : 0);
            fclose(f);
         }
      }
      if (too_big) {
         g_m412cap_tex_too_big++;
         continue;
      }
      if (g_dcap.total_B + raw_cap > g_dcap.max_total_B)
         continue;

      {
         void *cpu = pan_kmod_bo_mmap(ip->mem->bo, PROT_READ, MAP_SHARED, NULL);

         if (cpu != MAP_FAILED) {
            char rawpath[1200];

            snprintf(rawpath, sizeof(rawpath), "%s.raw.bin", base);
            FILE *rf = fopen(rawpath, "wb");
            const uint8_t *bytes = (const uint8_t *)cpu + t->raw_off;

            if (rf) {
               const size_t w = fwrite(bytes, 1, raw_cap, rf);

               fclose(rf);
               wrote_raw = w == raw_cap;
               if (wrote_raw) {
                  g_dcap.total_B += raw_cap;
                  g_m412cap_tex_raw_B += raw_cap;
               }
            }
            /* How much of the sampled memory is actually non-zero.  A texture
             * whose bytes are all zero samples as zero whatever its descriptor
             * says, so this is what separates "the descriptor/address is wrong"
             * from "there is nothing in that memory".  Measured over the bytes
             * this tool read (raw_cap), not over the whole plane. */
            t->raw_read_B = raw_cap;
            for (uint64_t k = 0; k < raw_cap; k++) {
               if (bytes[k])
                  t->raw_nonzero_B++;
            }
            t->raw_nonzero_permille =
               raw_cap ? (unsigned)((t->raw_nonzero_B * 1000ull) / raw_cap) : 0;
            os_munmap(cpu, pan_kmod_bo_size(ip->mem->bo));
         }
      }
      if (!wrote_raw)
         g_m412cap_tex_too_big++;

      /* The raw non-zero ratio needs the bytes, so it is appended after the
       * dump attempt (and is absent when the raw was skipped). */
      if (t->raw_read_B) {
         f = fopen(path, "a");
         if (f) {
            fprintf(f, "raw_nonzero_B=%" PRIu64 "\nraw_nonzero_permille=%u\n",
                    t->raw_nonzero_B, t->raw_nonzero_permille);
            fclose(f);
         }
      }

   }

   /* ---- 3. frame.txt: summary + the process VkImage histogram ------------ */
   snprintf(path, sizeof(path), "%s/frame.txt", g_dcap.outdir);
   f = fopen(path, "a");
   if (!f) {
      g_m412cap_in_extra = false;
      return;
   }
   fprintf(f, "# ---  2-cap: per-draw sampled textures ---\n");
   fprintf(f, "# window_id=%u frame_index=%" PRIu64 " draws=%u textures=%u "
              "textures_bound=%u tex_raw_B=%" PRIu64 " tex_too_big=%u "
              "max_tex_per_draw=%u (conf key max_tex_per_draw)\n",
           g_dcap.attempt, frame_index, g_m412cap_draw_total,
           g_m412cap_tex_n, g_m412cap_tex_total, g_m412cap_tex_raw_B,
           g_m412cap_tex_too_big, m412cap_max_tex_per_draw());
   for (unsigned i = 0; i < g_m412cap_draw_n; i++) {
      const struct m412cap_draw *d = &g_m412cap_draw[i];

      fprintf(f, "draw%u pass=%u pass_id=%u frame_index=%" PRIu64
                 " sets=%u push_sets=%u colors=%u gbuffer=%u tex=%u/%u "
                 "fs_can_discard=%u fs_discard=%u fs_terminate=%u verts=%u\n",
              d->seq, d->pass,
              m412cap_pass_id(d->pass),
              d->frame_index, d->n_sets, d->push_sets, d->n_color_att,
              d->n_color_att >= 4 ? 1u : 0u, d->n_tex, d->n_tex_bound,
              d->fs_can_discard, m412cap_has_discard(d), d->fs_terminate,
              d->vertex_count);
   }
   for (unsigned i = 0; i < g_m412cap_tex_n; i++) {
      const struct m412cap_tex *t = &g_m412cap_tex[i];

      m412cap_usage_str((uint64_t)t->img->vk.usage, usage, sizeof(usage));
      fprintf(f, "draw%u-tex%u set=%u bind=%u elem=%u type=%s fmt=%s "
                 "extent=%ux%u mips=%u layers=%u tiling=%s mod=0x%" PRIx64
                 " usage=0x%" PRIx64 "(%s) raw=%" PRIu64 " too_big=%u\n",
              t->draw, t->idx_in_draw, t->set, t->binding, t->elem,
              m412cap_desc_type_name(t->type),
              util_format_name(t->iplane->image.props.format),
              t->img->vk.extent.width, t->img->vk.extent.height,
              t->img->vk.mip_levels, t->img->vk.array_layers,
              t->img->vk.tiling == VK_IMAGE_TILING_LINEAR ? "LINEAR" : "OPTIMAL",
              t->iplane->image.props.modifier, (uint64_t)t->img->vk.usage, usage,
              t->raw_len, t->raw_len > M412CAP_RAW_LIMIT_B ? 1u : 0u);
   }
   fprintf(f, "# ---  2-cap: attachment frame/pass identity ---\n");
   fprintf(f, "# frame_index is the queue-submit counter AS SEEN WHEN THE RECORD "
              "WAS TAKEN, so two records share it exactly when they were "
              "recorded before the same submit (= same frame).  p10..p13 with "
              "the same frame_index are passes of ONE frame; different values "
              "mean the one window caught more than one frame.  "
              "render_pass_id/end_rendering_seq is a process-global "
              "EndRendering counter (consecutive numbers = consecutive passes "
              "in submission order).  bo_alias_count counts how many "
              "attachments of this window share a BO base VA: raw bytes are "
              "read ONCE after the window, so every aliasing attachment gets "
              "the LAST writer's picture -- that is the mechanism behind "
              "\"pass11/12/13 have byte-identical raw\".  t_record_ms is when "
              "the attachment was recorded (the lin copy is made then) and "
              "t_raw_read_ms when its raw bytes were read, i.e. the age gap "
              "that makes raw newer than lin.\n");
   for (unsigned i = 0; i < g_m412cap_att_n; i++) {
      const struct m412cap_att *a = &g_m412cap_att[i];
      const struct panvk_diag_cap_img *r = &g_dcap.imgs[a->idx];
      unsigned aliases = 0;

      for (unsigned j = 0; j < g_m412cap_att_n; j++) {
         if (g_m412cap_att[j].bo_va == a->bo_va)
            aliases++;
      }
      fprintf(f, "att pass=%u att=%u kind=%s pass_id=%u frame_index=%" PRIu64
                 " bo=0x%" PRIx64 " raw_off=%" PRIu64 " aliases=%u "
                 "t_record_ms=%.3f\n",
              a->pass, a->att, r->kind,
              m412cap_pass_id(a->pass),
              a->frame_index, a->bo_va, a->raw_off, aliases, a->t_record_ms);
      /* the framebuffer descriptor's tile geometry for this pass. */
      fprintf(f, "att_fb rt_count=%u samples=%u tile_size_px=%u "
                 "tile_rt_alloc_B=%u tile_rt_budget_B=%u tile_z_budget_B=%u\n",
              a->fb_rt_count, a->fb_sample_count, a->tile_size_px,
              a->tile_rt_alloc_B, a->tile_rt_budget_B, a->tile_z_budget_B);
   }
   fprintf(f, "# fs_can_discard/fs_discard: pan_shader_info.fs.can_discard is "
              "nir uses_discard (set for demote AND terminate).  "
              "fs_nir_demote/fs_nir_terminate come from scanning the NIR at "
              "compile time and are only available when this process actually "
              "compiled the shader; with a warm on-disk shader cache "
              "fs_nir_scan_ok=0 and fs_discard falls back to can_discard.\n");
   fprintf(f, "# ---  2-cap: depth decode ---\n");
   fprintf(f, "# AFBC depth raw bytes are NOT decodable in-tree: mesa has no "
              "AFBC block decoder (pan_tiling.c has no AFBC code), so the only "
              "decodable form is the .lin.bin copy made by the driver's own "
              "compute blit, which this step guarantees for every depth/stencil "
              "attachment (depth_redump_n=%u this window).  The .meta carries "
              "depth_decode/depth_min/depth_max and the AFBC header bytes.\n",
           depth_redump_n);

   panvk_m412_cap_hist_dump(f);
   fclose(f);
   g_m412cap_in_extra = false;
}

/* ==========================================================================
 * The submit-path timeline (DIAG only; see panvk_physical_device.h).
 *
 * panvk-diag.conf's `timeline_at_s` seconds after the driver loaded open the
 * window and `timeline_window_ms` (default 3000) closes it; the records are
 * then written as one text file.  No conf key means no timeline.
 * ========================================================================== */
#define M421_TL_CAP (1u << 19)

struct m421_tl_rec {
   uint64_t t_ns;
   uint64_t a;
   uint64_t b;
   uint64_t c;
   uint32_t seq;
   uint32_t tid;
   uint16_t type;
   uint16_t aux;
};

static struct {
   struct m421_tl_rec *rec;
   uint32_t n, before_window, overflows;
   double at_s, window_ms;
   int state;              /* 0 = not opened, 1 = recording, 2 = dumped, -1 = off */
   char path[600];
   pthread_mutex_t lock;
} g_m421tl = { .lock = PTHREAD_MUTEX_INITIALIZER };

/* The sequence number of the submit the current thread is running. */
static _Thread_local uint32_t g_m421_tl_seq;

static const char *const m421_tl_name[] = {
   [PANVK_M421_TL_SUBMIT_ENTER] = "SUBMIT_ENTER",
   [PANVK_M421_TL_SUBMIT_EXIT] = "SUBMIT_EXIT",
   [PANVK_M421_TL_WAIT_BEGIN] = "WAIT_BEGIN",
   [PANVK_M421_TL_WAIT_END] = "WAIT_END",
   [PANVK_M421_TL_WRAP_BEGIN] = "WRAP_BEGIN",
   [PANVK_M421_TL_WRAP_END] = "WRAP_END",
   [PANVK_M421_TL_RING_BEGIN] = "RING_BEGIN",
   [PANVK_M421_TL_RING_END] = "RING_END",
   [PANVK_M421_TL_SIGNAL_BEGIN] = "SIGNAL_BEGIN",
   [PANVK_M421_TL_SIGNAL_END] = "SIGNAL_END",
   [PANVK_M421_TL_PASS_BEGIN] = "PASS_BEGIN",
   [PANVK_M421_TL_PASS_END] = "PASS_END",
   [PANVK_M421_TL_PRESENT] = "PRESENT",
   [PANVK_M421_TL_WRAPPER] = "WRAPPER",
   [PANVK_M421_TL_SIGNAL_OBJ] = "SIGNAL_OBJ",
   [PANVK_M421_TL_APPWAIT_ENTER] = "APPWAIT_ENTER",
   [PANVK_M421_TL_APPWAIT_EXIT] = "APPWAIT_EXIT",
   [PANVK_M422C_TL_ACQUIRE] = "ACQUIRE",
};

static void
panvk_m421_tl_open(void)
{
   pthread_mutex_lock(&g_dcap.lock);
   if (!g_dcap.inited)
      panvk_diag_conf();
   g_m421tl.at_s = g_dcap.tl_at_s;
   g_m421tl.window_ms = g_dcap.tl_window_ms > 0.0 ? g_dcap.tl_window_ms : 3000.0;
   pthread_mutex_unlock(&g_dcap.lock);

   if (g_m421tl.at_s < 0.0) {
      /* -1 keeps it off; re-reading the conf on every record would fopen. */
      g_m421tl.state = -1;
      return;
   }
   /* The window's first hardware sample (step 2). */
   kbase_m422c_hw_now();
   g_m421tl.rec = calloc(M421_TL_CAP, sizeof(*g_m421tl.rec));
   g_m421tl.state = g_m421tl.rec ? 1 : 2;
}

static void
panvk_m421_tl_dump(void)
{
   g_m421tl.state = 2;
   if (!g_m421tl.rec)
      return;

   /* The driver runs inside the app, so it can create its own files dir. On the
    * device the directory did not exist and the dump returned silently, which
    * cost a whole 3-minute run: create it, and if the write still
    * fails say so and fall back to the app's files dir itself. */
   if (mkdir(g_dcap.outdir, 0770) != 0 && errno != EEXIST)
      mesa_loge("PANVK-DIAG M421 timeline: mkdir(%s): %s", g_dcap.outdir,
                strerror(errno));
   snprintf(g_m421tl.path, sizeof(g_m421tl.path), "%s/m421-timeline.txt",
            g_dcap.outdir);
   FILE *f = fopen(g_m421tl.path, "w");
   if (!f) {
      char alt[700];

      snprintf(alt, sizeof(alt), "%s/../m421-timeline.txt", g_dcap.outdir);
      f = fopen(alt, "w");
      if (f)
         snprintf(g_m421tl.path, sizeof(g_m421tl.path), "%s", alt);
   }
   if (!f) {
      mesa_loge("PANVK-DIAG M421 timeline: cannot write %s: %s -- no timeline "
                "this window", g_m421tl.path, strerror(errno));
      return;
   }

   fprintf(f, "# submit-path timeline (DIAG build)\n");
   fprintf(f, "# clock=CLOCK_MONOTONIC ns, absolute; the GPU wrapper timestamps use the same axis\n");
   fprintf(f, "# window at_s=%.3f window_ms=%.0f records=%u before_window=%u overflows=%u\n",
           g_m421tl.at_s, g_m421tl.window_ms, g_m421tl.n, g_m421tl.before_window,
           g_m421tl.overflows);
   fprintf(f, "# actual span first=%" PRIu64 " last=%" PRIu64 " (%.3f s)\n",
           g_m421tl.n ? g_m421tl.rec[0].t_ns : 0,
           g_m421tl.n ? g_m421tl.rec[g_m421tl.n - 1].t_ns : 0,
           g_m421tl.n ? (double)(g_m421tl.rec[g_m421tl.n - 1].t_ns -
                                 g_m421tl.rec[0].t_ns) / 1e9 : 0.0);
   fprintf(f, "# fields: t_ns tid type seq a b c aux\n");
   fprintf(f, "# WRAPPER    seq a=n (tracker index) b=subqueue|index<<8 c=completion target aux=1 empty (no CALL) / 0 has a CALL\n");
   fprintf(f, "# SIGNAL_OBJ seq a=sync pointer b=timeline value aux=0 binary / 1 timeline\n");
   fprintf(f, "# APPWAIT    a=object b=value waited aux=kind (0 fences, 1 semaphores, 2 counter)\n");
   for (uint32_t i = 0; i < g_m421tl.n; i++) {
      const struct m421_tl_rec *r = &g_m421tl.rec[i];
      const char *name =
         (r->type < ARRAY_SIZE(m421_tl_name) && m421_tl_name[r->type])
            ? m421_tl_name[r->type] : "?";

      fprintf(f, "%" PRIu64 " %u %s %u %" PRIu64 " %" PRIu64 " %" PRIu64
              " %u\n",
              r->t_ns, r->tid, name, r->seq, r->a, r->b, r->c, r->aux);
   }
   /* The per-wrapper timestamps live in their own table, keyed by `n`; it is
    * written after the 50 ms settle inside panvk_m421_track_dump(). */
   panvk_m421_track_dump(f); panvk_m422c_dump();
   fclose(f);
   mesa_loge("PANVK-DIAG M421 timeline: %s (%u records, %u before-window, %u overflows)",
             g_m421tl.path, g_m421tl.n, g_m421tl.before_window,
             g_m421tl.overflows);
}

/* Records arrive from the submitting thread, from the render threads and from
 * whatever thread observes a completion, so the ring append has to be atomic:
 * two threads incrementing `n` without the lock write into the same slot and
 * the dump then contains a mix of two events (a torn record looks like a
 * plausible one and is silently wrong). */
static void
m421_tl_put(uint16_t type, uint32_t seq, uint64_t a, uint64_t b, uint64_t c,
            uint16_t aux)
{
   const uint64_t now = os_time_get_nano();

   pthread_mutex_lock(&g_m421tl.lock);
   if (g_m421tl.state == 0)
      panvk_m421_tl_open();
   if (g_m421tl.state != 1) {
      pthread_mutex_unlock(&g_m421tl.lock);
      return;
   }

   const uint64_t open_ns = g_diag_t0_ns + (uint64_t)(g_m421tl.at_s * 1e9);
   const uint64_t close_ns = open_ns + (uint64_t)(g_m421tl.window_ms * 1e6);

   if (now < open_ns) {
      g_m421tl.before_window++;
      pthread_mutex_unlock(&g_m421tl.lock);
      return;
   }
   if (now >= close_ns) {
      panvk_m421_tl_dump();
      pthread_mutex_unlock(&g_m421tl.lock);
      return;
   }
   if (g_m421tl.n >= M421_TL_CAP) {
      /* The ring is full: close the window here instead of punching a hole in
       * it, so what was dumped is a continuous span (the analysis prints how
       * long it actually is). */
      g_m421tl.overflows++;
      panvk_m421_tl_dump();
      pthread_mutex_unlock(&g_m421tl.lock);
      return;
   }

   struct m421_tl_rec *r = &g_m421tl.rec[g_m421tl.n++];

   r->t_ns = now;
   r->a = a;
   r->b = b;
   r->c = c;
   r->seq = seq;
   r->tid = (uint32_t)pthread_self();
   r->type = type;
   r->aux = aux;
   pthread_mutex_unlock(&g_m421tl.lock);
}

void
panvk_m421_tl(unsigned type, uint64_t a, uint64_t b, uint32_t aux)
{
   m421_tl_put((uint16_t)type, g_m421_tl_seq, a, b, 0, (uint16_t)aux);
}

uint32_t
panvk_m421_tl_submit_begin(uint32_t cmdbuf_count)
{
   static uint32_t next;

   g_m421_tl_seq = __atomic_add_fetch(&next, 1, __ATOMIC_RELAXED);
   panvk_m421_tl(PANVK_M421_TL_SUBMIT_ENTER, cmdbuf_count, 0, 0);
   return g_m421_tl_seq;
}

void
panvk_m421_tl_wrapper(unsigned subqueue, unsigned index, uint32_t n,
                      uint64_t target, bool empty)
{
   /* One record per wrapper (the previous version emitted one per command
    * buffer and the analysis summed them, which read as 30 wrappers per submit
    * instead of 12 -- issues.md I-27).  `n` is the tracker index the timestamps
    * are keyed by, so the record and the TS table join exactly. */
   m421_tl_put(PANVK_M421_TL_WRAPPER, g_m421_tl_seq, n,
               (uint64_t)subqueue | ((uint64_t)index << 8), target,
               (uint16_t)(empty ? 1 : 0));
}

void
panvk_m421_tl_signal_obj(const void *sync, uint64_t value)
{
   panvk_m421_tl(PANVK_M421_TL_SIGNAL_OBJ, (uint64_t)(uintptr_t)sync, value, 0);
}

void
panvk_m421_tl_appwait_enter(unsigned what, uint64_t obj, uint64_t value)
{
   panvk_m421_tl(PANVK_M421_TL_APPWAIT_ENTER, obj, value, what & 3);
}

void
panvk_m421_tl_appwait_exit(unsigned what, uint64_t result)
{
   panvk_m421_tl(PANVK_M421_TL_APPWAIT_EXIT, result, 0, what & 3);
}

/* ==========================================================================
 * The per-wrapper timestamp tracker (DIAG only, see panvk_physical_device.h).
 *
 * Each wrapper owns one 64 B entry of a dedicated BO, taken from a global
 * sequence, so its five GPU timestamps cannot be overwritten by another
 * wrapper.  A reader (the 5 s line, the timeline dump) always takes the entry
 * the *record* names -- never "whatever the block happens to hold now", which
 * is how the previous version read a later wrapper's values under an earlier
 * wrapper's label.  Every count this file prints says how many wrappers it
 * covers, so a lossy window cannot read as a complete one.
 * ========================================================================== */
#define M421_TRK_ENTRIES 65536u
#define M421_TRK_STRIDE 64u
#define M421_TRK_TS 5u
#define M421_TRK_SIZE ((uint64_t)M421_TRK_ENTRIES * M421_TRK_STRIDE)
/* 8192 x 1 ms grid, anchored on the first interval of the window (B.262). */
#define M421_BM_BITS 8192u
#define M421_BM_BYTES (M421_BM_BITS / 8u)

struct m421_trk_meta {
   uint64_t target;
   uint64_t kick_ns;
   uint32_t n;
   uint32_t subqueue;
   uint32_t index;
   uint8_t empty;
};

static struct {
   struct panvk_priv_bo *bo;
   uint64_t dev_va;
   volatile uint64_t *host;
   struct m421_trk_meta *meta;
   uint32_t n_next;            /* the next global wrapper index */
   uint32_t loss;              /* trackers dropped because no BO was available */
   /* the 5 s line's own cursor into the same index space */
   uint32_t tick_first, tick_last;
   uint8_t bm[M421_BM_BYTES];
   bool bm_anchor_set;
   uint64_t bm_anchor;
   uint64_t bm_marks;
   uint64_t bm_over;
   uint32_t tick_total, tick_stamped, tick_lost;
   bool inited;
   pthread_mutex_t lock;
} g_m421trk = { .lock = PTHREAD_MUTEX_INITIALIZER };

/* Handed out by the submitting thread and consumed by the doorbell stamp. */
#define M421_TRK_PEND 128
static _Thread_local uint32_t g_m421trk_pend[M421_TRK_PEND];
static _Thread_local unsigned g_m421trk_pend_n;

/* caller holds g_m421trk.lock */
static bool
panvk_m421_track_ensure(struct panvk_device *dev)
{
   if (g_m421trk.inited)
      return g_m421trk.bo != NULL;

   g_m421trk.inited = true;

   if (panvk_priv_bo_create(dev, M421_TRK_SIZE, 0,
                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE,
                            &g_m421trk.bo) != VK_SUCCESS || !g_m421trk.bo) {
      mesa_loge("PANVK-DIAG M421 tracker: no BO (%llu B) -- per-wrapper "
                "timestamps are off", (unsigned long long)M421_TRK_SIZE);
      g_m421trk.bo = NULL;
      return false;
   }
   g_m421trk.host = (volatile uint64_t *)g_m421trk.bo->addr.host;
   g_m421trk.dev_va = g_m421trk.bo->addr.dev;
   g_m421trk.meta = calloc(M421_TRK_ENTRIES, sizeof(*g_m421trk.meta));
   if (!g_m421trk.meta) {
      g_m421trk.bo = NULL;
      return false;
   }
   /* Start from an all-zero entry set: "tw0 == 0" then means "not started". */
   memset((void *)g_m421trk.host, 0, M421_TRK_SIZE);
   mesa_loge("PANVK-DIAG M421 tracker: %u entries x %u B at 0x%" PRIx64,
             M421_TRK_ENTRIES, M421_TRK_STRIDE, g_m421trk.dev_va);
   return true;
}

uint64_t
panvk_m421_track_wrapper(struct panvk_device *dev, unsigned subqueue,
                         unsigned index, uint64_t target, bool empty)
{
   pthread_mutex_lock(&g_m421trk.lock);

   if (!panvk_m421_track_ensure(dev)) {
      g_m421trk.loss++;
      pthread_mutex_unlock(&g_m421trk.lock);
      return 0;
   }

   const uint32_t n = g_m421trk.n_next++;
   const uint32_t e = n % M421_TRK_ENTRIES;
   volatile uint64_t *ts = g_m421trk.host + (uint64_t)e * (M421_TRK_STRIDE / 8);

   /* Clear *this* entry before the GPU writes it, so a value left by an older
    * wrapper can never be mistaken for this one's. */
   for (unsigned k = 0; k < M421_TRK_TS; k++)
      ts[k] = 0;

   struct m421_trk_meta *m = &g_m421trk.meta[e];

   m->target = target;
   m->kick_ns = 0;
   m->n = n;
   m->subqueue = (uint32_t)subqueue;
   m->index = (uint32_t)index;
   m->empty = empty ? 1 : 0;

   if (g_m421trk_pend_n < M421_TRK_PEND)
      g_m421trk_pend[g_m421trk_pend_n++] = n;

   const uint64_t va = g_m421trk.dev_va + (uint64_t)e * M421_TRK_STRIDE;

   pthread_mutex_unlock(&g_m421trk.lock);

   /* The record is emitted here (not at the call site) so the sequence number
    * and the tracker index it carries are the same pair the TS table is keyed
    * by; the call site only needs the GPU address. */
   panvk_m421_tl_wrapper(subqueue, index, n, target, empty);
   return va;
}

void
panvk_m421_track_kick(void)
{
   if (g_m421trk_pend_n == 0)
      return;

   const uint64_t now = os_time_get_nano();

   pthread_mutex_lock(&g_m421trk.lock);
   for (unsigned i = 0; i < g_m421trk_pend_n; i++) {
      struct m421_trk_meta *m =
         &g_m421trk.meta[g_m421trk_pend[i] % M421_TRK_ENTRIES];

      if (m->n == g_m421trk_pend[i])
         m->kick_ns = now;
   }
   pthread_mutex_unlock(&g_m421trk.lock);
   g_m421trk_pend_n = 0;
}

/* Read one entry; returns false when it does not describe `n` any more. */
static bool
m421_trk_read(uint32_t n, const struct m421_trk_meta **out_m,
              uint64_t ts[M421_TRK_TS], const char **state)
{
   const uint32_t e = n % M421_TRK_ENTRIES;
   const struct m421_trk_meta *m = &g_m421trk.meta[e];

   if (m->n != n) {
      *state = "reused";
      return false;
   }
   for (unsigned k = 0; k < M421_TRK_TS; k++)
      ts[k] = g_m421trk.host[(uint64_t)e * (M421_TRK_STRIDE / 8) + k];

   if (ts[0] == 0) {
      *state = "nostamp";
   } else {
      *state = "ok";
      for (unsigned k = 1; k < M421_TRK_TS; k++) {
         if (ts[k] < ts[k - 1]) {
            *state = "nonmono";
            break;
         }
      }
   }
   *out_m = m;
   return true;
}

void
panvk_m421_track_line(char *buf, size_t len, double win_ms)
{
   pthread_mutex_lock(&g_m421trk.lock);

   uint32_t lo = g_m421trk.tick_first;
   const uint32_t hi = g_m421trk.n_next;
   uint32_t clamped = 0;

   if (hi - lo > M421_TRK_ENTRIES) {
      clamped = (hi - lo) - M421_TRK_ENTRIES;
      lo = hi - M421_TRK_ENTRIES;
   }
   g_m421trk.tick_total = hi - lo;
   g_m421trk.tick_lost = clamped;
   g_m421trk.tick_stamped = 0;

   for (uint32_t n = lo; n < hi; n++) {
      const struct m421_trk_meta *m;
      uint64_t ts[M421_TRK_TS];
      const char *state = NULL;

      if (!m421_trk_read(n, &m, ts, &state)) {
         g_m421trk.tick_lost++;
         continue;
      }
      if (strcmp(state, "ok") != 0)
         continue;

      g_m421trk.tick_stamped++;
      if (!g_m421trk.bm_anchor_set) {
         g_m421trk.bm_anchor = ts[0];
         g_m421trk.bm_anchor_set = true;
      }
      const uint64_t a = ts[0] >= g_m421trk.bm_anchor
                            ? (ts[0] - g_m421trk.bm_anchor) / 1000000ull : 0;
      const uint64_t b = ts[M421_TRK_TS - 1] >= g_m421trk.bm_anchor
                            ? (ts[M421_TRK_TS - 1] - g_m421trk.bm_anchor) / 1000000ull : 0;

      if (b >= M421_BM_BITS) {
         g_m421trk.bm_over++;
         continue;
      }
      /* Count the bits that were NOT set (the union), never the sum of the
       * interval lengths: a 5 s tick on the device holds wrappers whose
       * intervals overlap heavily (three subqueues in parallel), and summing
       * the lengths then reports e.g. 19 812 ms of "busy" inside a 5 002 ms
       * window.  Found by the first device run of this line. */
      for (uint64_t i = a; i <= b; i++) {
         const uint64_t w = i >> 3, bit = 1ull << (i & 7);

         if (!(g_m421trk.bm[w] & bit)) {
            g_m421trk.bm[w] |= (uint8_t)bit;
            g_m421trk.bm_marks++;
         }
      }
   }

   const uint64_t busy_ms = g_m421trk.bm_marks;
   const uint64_t over = g_m421trk.bm_over;
   const uint32_t total = g_m421trk.tick_total;
   const uint32_t stamped = g_m421trk.tick_stamped;
   const uint32_t lost = g_m421trk.tick_lost;

   memset(g_m421trk.bm, 0, sizeof(g_m421trk.bm));
   g_m421trk.bm_marks = 0;
   g_m421trk.bm_over = 0;
   g_m421trk.bm_anchor_set = false;
   g_m421trk.tick_first = hi;

   pthread_mutex_unlock(&g_m421trk.lock);

   /* The old line's anchor was the 1 ms grid of the tick; keep that meaning
    * (busy_ms/on_1ms_grid) but say where the numbers come from. */
   if (over > 0)
      snprintf(buf, len,
               "gpu_busy=SAT(over=%" PRIu64 ") wrappers_in_window=%u stamped=%u "
               "lost=%u", over, total, stamped, lost);
   else
      snprintf(buf, len,
               "gpu_busy=%.1f%% (busy_ms=%.1f win_ms=%.0f on_1ms_grid=%" PRIu64
               " wrappers_in_window=%u stamped=%u lost=%u)",
               win_ms > 0.0 ? 100.0 * (double)busy_ms / win_ms : 0.0,
               (double)busy_ms, win_ms, busy_ms, total, stamped, lost);
}

void
panvk_m421_track_dump(void *file)
{
   FILE *f = file;

   if (!f || !g_m421trk.meta)
      return;

   /* The window is closed: give the last wrappers time to write their entry
    * (the previous version read while the GPU was still running, which is how
    * a later wrapper's values got a label). */
   os_time_sleep(50000);

   pthread_mutex_lock(&g_m421trk.lock);

   /* Walk exactly the wrappers the timeline recorded, so the table and the
    * WRAPPER records cover the same set -- the tracker allocates an index for
    * every wrapper of the process, and reading its whole ring would mix in
    * wrappers from outside the window. */
   uint32_t ok = 0, nostamp = 0, nonmono = 0, reused = 0, span = 0;
   uint32_t first = 0, last = 0;

   fprintf(f, "# TS table: one line per wrapper, keyed by n\n");
   fprintf(f, "# fields: TS n kick_ns tw0 tw1 ta tb tc state\n");
   for (uint32_t i = 0; i < g_m421tl.n; i++) {
      const struct m421_tl_rec *r = &g_m421tl.rec[i];

      if (r->type != PANVK_M421_TL_WRAPPER)
         continue;
      const uint32_t n = (uint32_t)r->a;
      const struct m421_trk_meta *m;
      uint64_t ts[M421_TRK_TS];
      const char *state = NULL;

      span++;
      if (first == 0)
         first = n;
      last = n;

      if (!m421_trk_read(n, &m, ts, &state)) {
         reused++;
         fprintf(f, "TS %u 0 0 0 0 0 0 reused\n", n);
         continue;
      }
      if (strcmp(state, "ok") == 0)
         ok++;
      else if (strcmp(state, "nostamp") == 0)
         nostamp++;
      else
         nonmono++;
      fprintf(f, "TS %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
              " %" PRIu64 " %" PRIu64 " %s\n",
              n, m->kick_ns, ts[0], ts[1], ts[2], ts[3], ts[4], state);
   }

   /* Index reuse inside the window means the ring is too small for it: those
    * entries hold a later wrapper's data, so they are marked, never read as
    * this window's tail. */
   const bool overflowed = span > 0 && (last - first) + 1 > M421_TRK_ENTRIES;
   fprintf(f, "# TS summary: wrappers=%u ok=%u nostamp=%u nonmono=%u reused=%u "
           "tracker_size=%u%s\n",
           span, ok, nostamp, nonmono, reused, M421_TRK_ENTRIES,
           overflowed ? " OVERFLOW" : "");
   if (overflowed || reused) {
      fprintf(f, "# TS loss: the window held more wrappers than the tracker has "
              "entries; at least %u of them are gone\n",
              overflowed ? ((last - first) + 1) - M421_TRK_ENTRIES : reused);
   }
   mesa_loge("PANVK-DIAG M421 tracker: window=%u wrappers ok=%u nostamp=%u "
            "nonmono=%u reused=%u", span, ok, nostamp, nonmono, reused);

   pthread_mutex_unlock(&g_m421trk.lock);
}

#endif /* PANVK_KBASE_DIAG */


/* ==========================================================================
 * the render pass as the unit the frame is made of.
 *
 * The submit-path timeline answers "where does one vkQueueSubmit spend its
 * time"; it cannot answer "where does one frame spend its GPU time", because a
 * frame is a few hundred render passes that all live inside the same CALLed
 * chunk. This block gives every pass
 *
 * V0 the tiler subqueue reaches the pass (CmdBeginRendering)
 * V1 the pass's tiling is finished, before the fragment queue is notified
 * F0 the fragment subqueue reaches the pass, before it waits for tiling
 * F1 the wait for tiling is over, before RUN_FRAGMENT
 * F2 this pass's fragment job completed
 *
 * one 64 B entry of a dedicated 16 MiB BO (a global pass index locates it, the
 * same way the wrapper tracker works -- see PITFALLS 155), and records the
 * pass's identity next to it: every attachment (image, format, extent, mip,
 * base layer, layer count, image type, samples, load/store op), the render
 * area, the draw and CmdClearAttachments counts, whether an FBD was emitted,
 * whether the pass was recorded inside a vk_meta operation, the commands that
 * were recorded between this pass and the previous pass of the same command
 * buffer, and whether the attachment set is identical to the previous pass's
 * (and to the one before that).
 *
 * APPENDED AT THE VERY END OF THIS FILE ON PURPOSE, and with its own
 * PANVK_KBASE_DIAG guard: with the switch off not one existing line moves. The
 * call sites in csf/panvk_vX_cmd_draw.c, panvk_vX_cmd_meta.c, panvk_vX_cmd_*.c,
 * panvk_android.c and panvk_physical_device.c each hold the hook on a line of
 * its own, and every hook is a no-op outside the timeline window, so the
 * instrumentation costs nothing in normal operation.
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG

#include <stdlib.h>
#include <string.h>

#define M422C_TS_STRIDE 80u
#define M422C_TS_ENTRIES 262144u /* 262144 * 80 B = 20 MiB */
/* The five V/F slots, then the stamps and V1D. The entry
 * stride is 80 B (an exact multiple of 8, so the stores stay 8-byte aligned)
 * because nine slots no longer fit in the 64 B the table used to reserve. */
#define M422C_TS_ORIG 5u
#define M422C_TS_COUNT 9u
#define M422C_TS_SIZE ((uint64_t)M422C_TS_ENTRIES * M422C_TS_STRIDE)

#define M422C_MAX_ATT 10u
#define M422C_MAX_RECS 65536u
/* The per-cmdbuf record slots grow on demand: a fixed full table used to drop
 * every pass of a command buffer that had no slot, silently (29 % of a window on
 * the device).  Eviction only happens at the cap and only for a slot with no
 * pass in flight, so the pass table cannot lose records. */
#define M422C_CMDBUFS_INIT 64u
#define M422C_CMDBUFS_MAX 65536u

/* Register 66+44 = 110/111 on v12+; the pass stream's own scratch use stops at
 * index 17, so this pair is never live at a pass boundary. */
#if PAN_ARCH >= 12
#define M422C_TS_REG(b) cs_scratch_reg64((b), 44)
#else
#define M422C_TS_REG(b) cs_scratch_reg64((b), 16)
#endif

enum m422c_slot {
   M422C_SLOT_V0 = 0,
   M422C_SLOT_V1,
   M422C_SLOT_F0,
   M422C_SLOT_F1,
   M422C_SLOT_F2,
   /* the three stamps the four-part split of a pass is read from. */
   M422C_SLOT_VA,
   M422C_SLOT_FA,
   M422C_SLOT_FB,
   /* the same job's completion, so a pass can be split at the real end
    * of its tiling job instead of at the sync point that launches it. */
   M422C_SLOT_V1D,
};

#define M422C_EV_V0 BITFIELD_BIT(M422C_SLOT_V0)
#define M422C_EV_V1 BITFIELD_BIT(M422C_SLOT_V1)
#define M422C_EV_F0 BITFIELD_BIT(M422C_SLOT_F0)
#define M422C_EV_F1 BITFIELD_BIT(M422C_SLOT_F1)
#define M422C_EV_F2 BITFIELD_BIT(M422C_SLOT_F2)
#define M422C_EV_VA BITFIELD_BIT(M422C_SLOT_VA)
#define M422C_EV_FA BITFIELD_BIT(M422C_SLOT_FA)
#define M422C_EV_FB BITFIELD_BIT(M422C_SLOT_FB)
#define M422C_EV_V1D BITFIELD_BIT(M422C_SLOT_V1D)
#define M422C_EV_PASS (M422C_EV_V0 | M422C_EV_F0)

struct m422c_att_rec {
   uint64_t image;
   uint32_t view_format;
   uint16_t width, height;
   uint16_t base_layer, layer_count;
   uint8_t mip, image_type, samples, kind, load_op, store_op, att_idx;
};

struct m422c_pass_rec {
   uint64_t t_ns;
   uint32_t index;   /* the global pass index the timestamps are keyed by */
   uint32_t seq;     /* position in this window */
   uint32_t flags;
   uint16_t ra_x, ra_y, ra_w, ra_h;
   uint32_t layer_count;
   uint32_t draws, clears;
   uint16_t cmd_count[PANVK_M422C_CMD_COUNT];
   uint16_t cmds;
   uint8_t n_att;
   uint8_t fbd, vk_meta;
   uint8_t same_prev, same_prev2, no_job;
   uint16_t emit; /* which of the timestamp slots this pass emitted */
   struct m422c_att_rec att[M422C_MAX_ATT];
};

static struct {
   struct panvk_priv_bo *bo;
   uint64_t va;
   volatile uint64_t *host;
   struct {
      uint32_t n;
   } *meta;
   uint32_t n_next;
   bool inited, failed;
} g_m422c_ts;

/* Guarded by g_m422c_cb_lock like the rest of this path: a record is only ever
 * written from panvk_m422c_pass_end(). */
static struct {
   struct m422c_pass_rec *rec;
   uint32_t n, cap, dropped, dropped_no_slot, evicted, skipped, tail_skipped;
   uint64_t win_open_ns;
   bool inited;
} g_m422c_log;

/* One record per barrier that reached the command stream. `after` is
 * the global pass index this barrier follows, so the dump can print it between
 * that pass and the next one; UINT32_MAX means "before the first pass". */
struct m422c_bar_rec {
   uint32_t seq;
   uint32_t after;
   uint32_t src_stage, dst_stage;
   uint32_t cond_mask;
   uint32_t dst_wait[PANVK_SUBQUEUE_COUNT];
   uint32_t src_wait[PANVK_SUBQUEUE_COUNT];
   uint32_t l2, lsc, other;
   uint32_t crc_count;
   uint8_t prev_cmd;
   uint8_t n_edge;
};

#define M422C_BARRIERS_MAX 262144u

static struct {
   struct m422c_bar_rec *rec;
   uint32_t n, cap, dropped;
} g_m422c_bars;

/* One record per barrier *emission*. `kind` 0 is a merged union
 * reaching the stream once for however many barriers it folded, 1 is the
 * invalidation a subqueue performs for itself right before its next job. */
struct m422c_bemit_rec {
   uint32_t seq;
   uint32_t after;
   uint32_t kind;
   uint32_t mask;
};

#define M422C_BEMITS_MAX 262144u

static struct {
   struct m422c_bemit_rec *rec;
   uint32_t n, cap, dropped;
} g_m422c_bemits;

static struct m422c_cb {
   struct panvk_cmd_buffer *cb;
   uint32_t pass_n, stamp;
   uint64_t ts_va;
   uint64_t att_hash, prev_hash, prev2_hash;
   uint32_t flags;
   uint32_t draws, clears;
   uint16_t cnt[PANVK_M422C_CMD_COUNT];
   uint16_t xq[PANVK_M422C_XQ_COUNT];
   uint16_t ev;
   uint8_t has_job, active;
   /* barrier records: the command before this one (so a barrier can say
    * what preceded it) and the stage masks of the app's dependency info, which
    * the emit path itself no longer carries. */
   uint8_t last_cmd, prev_cmd;
   uint32_t bar_src_stage, bar_dst_stage;
   uint32_t last_done; /* global pass index of this cmdbuf's last ended pass */
} *g_m422c_cb;
static uint32_t g_m422c_cb_used, g_m422c_cb_cap, g_m422c_cb_stamp;
static pthread_mutex_t g_m422c_cb_lock = PTHREAD_MUTEX_INITIALIZER;

/* 1 while the timeline window is open.  Set from the one place that can afford a
 * clock read per pass (panvk_m422c_pass_begin), so the per-command hooks below
 * only load a flag: os_time_get_nano() is a vDSO call on the device but a
 * ptrace-trapped syscall in the container, and paying it per draw/dispatch
 * would be measurable there (PITFALLS 1). */
static int g_m422c_win_on;

static bool
m422c_window(void)
{
   if (g_m421tl.state != 1)
      return false;
   const uint64_t now = os_time_get_nano();
   const uint64_t open_ns = g_diag_t0_ns + (uint64_t)(g_m421tl.at_s * 1e9);
   const uint64_t close_ns = open_ns + (uint64_t)(g_m421tl.window_ms * 1e6);

   return now >= open_ns && now < close_ns;
}

static bool
m422c_active(void)
{
   return __atomic_load_n(&g_m422c_win_on, __ATOMIC_RELAXED) != 0;
}

/* caller holds g_m422c_cb_lock */
static struct m422c_cb *
m422c_cb_get(struct panvk_cmd_buffer *cb, bool create)
{
   uint32_t empty = UINT32_MAX, lru = UINT32_MAX;

   for (uint32_t i = 0; i < g_m422c_cb_used; i++) {
      struct m422c_cb *s = &g_m422c_cb[i];

      if (s->cb == cb) {
         s->stamp = ++g_m422c_cb_stamp;
         return s;
      }
      if (!s->cb) {
         if (empty == UINT32_MAX)
            empty = i;
      } else if (!s->active &&
                 (lru == UINT32_MAX || s->stamp < g_m422c_cb[lru].stamp)) {
         lru = i;
      }
   }
   if (!create)
      return NULL;

   if (empty == UINT32_MAX) {
      if (g_m422c_cb_cap < M422C_CMDBUFS_MAX) {
         uint32_t ncap = g_m422c_cb_cap ? g_m422c_cb_cap * 2 : M422C_CMDBUFS_INIT;
         struct m422c_cb *nt;

         if (ncap > M422C_CMDBUFS_MAX)
            ncap = M422C_CMDBUFS_MAX;
         nt = realloc(g_m422c_cb, (size_t)ncap * sizeof(*nt));
         if (!nt)
            return NULL;
         g_m422c_cb = nt;
         g_m422c_cb_cap = ncap;
         empty = g_m422c_cb_used++;
      } else if (lru != UINT32_MAX) {
         /* Cap reached: reuse the idle slot that has waited longest.  Only the
          * "same attachment set as the previous pass" flags of a command buffer
          * that comes back after this are affected. */
         empty = lru;
         g_m422c_log.evicted++;
      } else {
         return NULL;
      }
   }

   struct m422c_cb *s = &g_m422c_cb[empty];

   memset(s, 0, sizeof(*s));
   s->cb = cb;
   s->last_done = ~0u;
   s->pass_n = ~0u;
   s->stamp = ++g_m422c_cb_stamp;
   return s;
}

static bool
m422c_ts_ensure(struct panvk_device *dev)
{
   if (g_m422c_ts.inited)
      return g_m422c_ts.bo != NULL;

   g_m422c_ts.inited = true;
   if (panvk_priv_bo_create(dev, M422C_TS_SIZE, 0,
                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE,
                            &g_m422c_ts.bo) != VK_SUCCESS ||
       !g_m422c_ts.bo) {
      mesa_loge("PANVK-DIAG M422C tracker: no BO (%llu B) -- per-pass "
                "timestamps are off", (unsigned long long)M422C_TS_SIZE);
      g_m422c_ts.bo = NULL;
      g_m422c_ts.failed = true;
      return false;
   }
   g_m422c_ts.host = (volatile uint64_t *)g_m422c_ts.bo->addr.host;
   g_m422c_ts.va = g_m422c_ts.bo->addr.dev;
   g_m422c_ts.meta = calloc(M422C_TS_ENTRIES, sizeof(*g_m422c_ts.meta));
   if (!g_m422c_ts.meta) {
      g_m422c_ts.bo = NULL;
      g_m422c_ts.failed = true;
      return false;
   }
   memset((void *)g_m422c_ts.host, 0, M422C_TS_SIZE);
   mesa_loge("PANVK-DIAG M422C tracker: %u pass entries x %u B at 0x%" PRIx64,
             M422C_TS_ENTRIES, M422C_TS_STRIDE, g_m422c_ts.va);
   return true;
}

/* One SYSTEM_TIMESTAMP store into this pass's slot.  The store itself is
 * synchronous (STORE_STATE is not an async opcode), exactly like the wrapper
 * timestamps, so it needs no new scoreboard and cannot perturb the wait
 * structure this round is trying to measure. */
static void
m422c_store_ts(struct cs_builder *b, uint64_t va, enum m422c_slot slot)
{
   struct cs_index addr = M422C_TS_REG(b);

   cs_move64_to(b, addr, va + (uint64_t)slot * 8ull);
   cs_store_state(b, addr, 0, MALI_CS_STATE_TIMESTAMP, cs_now());
}

void
panvk_m422c_pass_begin(struct panvk_cmd_buffer *cb)
{
   struct panvk_device *dev = to_panvk_device(cb->vk.base.device);
   const bool win = m422c_window();

   __atomic_store_n(&g_m422c_win_on, win ? 1 : 0, __ATOMIC_RELAXED);

   if (!win || !m422c_ts_ensure(dev)) {
      pthread_mutex_lock(&g_m422c_cb_lock);
      struct m422c_cb *s = m422c_cb_get(cb, false);

      if (s)
         s->active = 0;
      if (g_m421tl.state == 2)
         g_m422c_log.skipped++;
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }

   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, true);

   if (!s) {
      /* No slot at all: the pass is lost, and the self-proof in
       * tools/timeline/m422c-passes.py compares this count against the
       * timeline's PASS_BEGIN records. */
      g_m422c_log.dropped++;
      g_m422c_log.dropped_no_slot++;
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }

   const uint32_t n = g_m422c_ts.n_next++;
   const uint32_t e = n % M422C_TS_ENTRIES;
   volatile uint64_t *ts = g_m422c_ts.host + (uint64_t)e * (M422C_TS_STRIDE / 8);

   for (unsigned k = 0; k < M422C_TS_COUNT; k++)
      ts[k] = 0;
   g_m422c_ts.meta[e].n = n;

   s->pass_n = n;
   s->ts_va = g_m422c_ts.va + (uint64_t)e * M422C_TS_STRIDE;
   s->ev = 0;
   s->has_job = 0;
   s->active = 1;
   s->flags = cb->state.gfx.render.flags;

   struct cs_builder *vt = panvk_get_cs_builder(cb, PANVK_SUBQUEUE_VERTEX_TILER);
   struct cs_builder *fr = panvk_get_cs_builder(cb, PANVK_SUBQUEUE_FRAGMENT);

   m422c_store_ts(vt, s->ts_va, M422C_SLOT_V0);
   s->ev |= M422C_EV_V0;
   m422c_store_ts(fr, s->ts_va, M422C_SLOT_F0);
   s->ev |= M422C_EV_F0;

   pthread_mutex_unlock(&g_m422c_cb_lock);
}

void
panvk_m422c_pass_tiling_end(struct panvk_cmd_buffer *cb)
{
   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, false);

   if (!s || !s->active) {
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }
   struct cs_builder *vt = panvk_get_cs_builder(cb, PANVK_SUBQUEUE_VERTEX_TILER);

   m422c_store_ts(vt, s->ts_va, M422C_SLOT_V1);
   s->ev |= M422C_EV_V1;
   s->has_job = 1;
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

void
panvk_m422c_pass_frag_wait_end(struct panvk_cmd_buffer *cb)
{
   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, false);

   if (!s || !s->active) {
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }
   struct cs_builder *fr =
      panvk_get_cs_builder(cb, PANVK_SUBQUEUE_FRAGMENT);

   m422c_store_ts(fr, s->ts_va, M422C_SLOT_F1);
   s->ev |= M422C_EV_F1;
   s->has_job = 1;
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

/* the three stamps the four-part split of a pass is read from.
 *
 * va the VT job hook is over, before this pass's first IDVS command
 * fa issue_fragment_jobs() entry: the union and the invalidations are out
 * fb immediately before the fragment job waits for the tiling to finish
 *
 * One stamp per pass each; `active` and the per-pass ev bits are the same
 * guard the V/F stamps use. The stores are synchronous SYSTEM_TIMESTAMP
 * stores, so they add no scoreboard and cannot change what they measure. */
static void
m422c_stamp(struct panvk_cmd_buffer *cb, enum m422c_slot slot, uint16_t ev,
            bool once)
{
   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, false);

   if (!s || !s->active || (once && (s->ev & ev))) {
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }
   struct cs_builder *b = panvk_get_cs_builder(
      cb, slot == M422C_SLOT_VA ? PANVK_SUBQUEUE_VERTEX_TILER
                                : PANVK_SUBQUEUE_FRAGMENT);

   m422c_store_ts(b, s->ts_va, slot);
   s->ev |= ev;
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

void
panvk_m422c_stamp_va(struct panvk_cmd_buffer *cb)
{
   m422c_stamp(cb, M422C_SLOT_VA, M422C_EV_VA, true);
}

void
panvk_m422c_stamp_fa(struct panvk_cmd_buffer *cb)
{
   m422c_stamp(cb, M422C_SLOT_FA, M422C_EV_FA, false);
}

void
panvk_m422c_stamp_fb(struct panvk_cmd_buffer *cb)
{
   m422c_stamp(cb, M422C_SLOT_FB, M422C_EV_FB, false);
}

/* F2 = this pass's own fragment job is done.
 *
 * It is emitted right after the fragment iteration's `cs_iter_sb_update` loop
 * (issue_fragment_jobs), where the loop's own end has left SB_MASK_WAIT set to
 * exactly the scoreboard that this pass's FINISH_FRAGMENT signals.  So an
 * indirect deferral hangs the store on THIS pass's job and signals LS, without
 * waiting for the other in-flight iterations -- deferring on
 * `all_iters_mask` instead made every pass drain the whole fragment subqueue
 * (issues.md I-32), which both serialised dependent pass chains and made the
 * stamp mean "everything finished" rather than "this job finished". */
void
panvk_m422c_pass_f2(struct panvk_cmd_buffer *cb)
{
   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, false);

   if (!s || !s->active) {
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }
   struct cs_builder *fr =
      panvk_get_cs_builder(cb, PANVK_SUBQUEUE_FRAGMENT);
   struct cs_index addr = M422C_TS_REG(fr);

   cs_set_state_imm32(fr, MALI_CS_SET_STATE_TYPE_SB_SEL_DEFERRED, SB_ID(LS));
   cs_move64_to(fr, addr, s->ts_va + (uint64_t)M422C_SLOT_F2 * 8ull);
   cs_store_state(fr, addr, 0, MALI_CS_STATE_TIMESTAMP, cs_defer_indirect());
   s->ev |= M422C_EV_F2;
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

/* V1D = this pass's own tiling job is done.
 *
 * The V1 stamp is written where the VT stream reaches flush_tiling(), i.e. when
 * the tiling is issued, not when it has run; V1D is the delayed stamp that marks
 * the job's real completion.  It uses the deferral F2 uses: emitted right after
 * panvk_cs_sb_mask_wait_job(), so SB_MASK_WAIT holds exactly this pass's tiling
 * job mask and an indirect deferral hangs the store on that job.  The deferral
 * signals LS here, so SB_SEL_DEFERRED is put back for the two users that follow
 * (vt_end and the handoff increment). */
void
panvk_m422c_pass_tiling_done(struct panvk_cmd_buffer *cb)
{
   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, false);

   if (!s || !s->active || (s->ev & M422C_EV_V1D)) {
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }
   struct cs_builder *vt =
      panvk_get_cs_builder(cb, PANVK_SUBQUEUE_VERTEX_TILER);
   struct cs_index addr = M422C_TS_REG(vt);

   cs_set_state_imm32(vt, MALI_CS_SET_STATE_TYPE_SB_SEL_DEFERRED, SB_ID(LS));
   cs_move64_to(vt, addr, s->ts_va + (uint64_t)M422C_SLOT_V1D * 8ull);
   cs_store_state(vt, addr, 0, MALI_CS_STATE_TIMESTAMP, cs_defer_indirect());
   cs_set_state_imm32(vt, MALI_CS_SET_STATE_TYPE_SB_SEL_DEFERRED,
                      SB_ID(DEFERRED_SYNC));
   s->ev |= M422C_EV_V1D;
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

static void
m422c_att_add(struct m422c_pass_rec *r, struct panvk_image_view *iv,
              unsigned kind, unsigned att_idx, unsigned load_op,
              unsigned store_op, uint64_t *hash)
{
   if (r->n_att >= M422C_MAX_ATT)
      return;

   struct m422c_att_rec *a = &r->att[r->n_att++];
   const struct vk_image_view *v = &iv->vk;

   a->image = (uint64_t)(uintptr_t)v->image;
   a->view_format = (uint32_t)v->view_format;
   a->width = (uint16_t)MIN2(v->image->extent.width, 0xffffu);
   a->height = (uint16_t)MIN2(v->image->extent.height, 0xffffu);
   a->base_layer = (uint16_t)MIN2(v->base_array_layer, 0xffffu);
   a->layer_count = (uint16_t)MIN2(v->layer_count, 0xffffu);
   a->mip = (uint8_t)v->base_mip_level;
   a->image_type = (uint8_t)v->image->image_type;
   a->samples = (uint8_t)v->image->samples;
   a->kind = (uint8_t)kind;
   a->load_op = (uint8_t)load_op;
   a->store_op = (uint8_t)store_op;
   a->att_idx = (uint8_t)att_idx;

   /* The attachment-set identity that decides the "same as the previous pass"
    * flags: what the pass renders into, not how big the render area is. */
   *hash = *hash * 1099511628211ull + a->image;
   *hash = *hash * 1099511628211ull + ((uint64_t)a->view_format << 32) +
           ((uint64_t)a->mip << 24) + ((uint64_t)a->base_layer << 8) +
           a->layer_count;
}

void
panvk_m422c_pass_end(struct panvk_cmd_buffer *cb)
{
   struct panvk_rendering_state *render = &cb->state.gfx.render;

   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, false);

   if (!s || !s->active) {
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }

   struct m422c_pass_rec r;
   memset(&r, 0, sizeof(r));
   uint64_t hash = 1469598103934665603ull;

   r.t_ns = os_time_get_nano();
   r.index = s->pass_n;
   r.flags = s->flags;
   r.ra_x = render->fb.layout.render_area_px.min_x;
   r.ra_y = render->fb.layout.render_area_px.min_y;
   r.ra_w = (uint16_t)(render->fb.layout.render_area_px.max_x -
                       render->fb.layout.render_area_px.min_x + 1);
   r.ra_h = (uint16_t)(render->fb.layout.render_area_px.max_y -
                       render->fb.layout.render_area_px.min_y + 1);
   r.layer_count = render->layer_count;
   r.draws = s->draws;
   r.clears = s->clears;
   r.cmds = 0;
   for (unsigned i = 0; i < PANVK_M422C_CMD_COUNT; i++) {
      r.cmd_count[i] = s->cnt[i];
      if (s->cnt[i])
         r.cmds |= (uint16_t)BITFIELD_BIT(i);
   }
   r.fbd = render->fbd_filled ? 1 : 0;
   r.vk_meta = cb->state.gfx.vk_meta ? 1 : 0;
   r.no_job = s->has_job ? 0 : 1;
   r.emit = s->ev;

   for (unsigned i = 0; i < MAX_RTS; i++) {
      if (!render->color_attachments.iviews[i])
         continue;
      m422c_att_add(&r, render->color_attachments.iviews[i], 0, i,
                    render->fb.load.rts[i].in_bounds_load,
                    render->fb.store.rts[i].store ? 1 : 0, &hash);
   }
   if (render->z_attachment.iview)
      m422c_att_add(&r, render->z_attachment.iview, 1, MAX_RTS,
                    render->fb.load.z.in_bounds_load,
                    render->fb.store.zs.store ? 1 : 0, &hash);
   if (render->s_attachment.iview &&
       render->s_attachment.iview != render->z_attachment.iview)
      m422c_att_add(&r, render->s_attachment.iview, 2, MAX_RTS + 1,
                    render->fb.load.s.in_bounds_load,
                    render->fb.store.s.store ? 1 : 0, &hash);

   r.same_prev = (s->prev_hash == hash && s->prev_hash != 0) ? 1 : 0;
   r.same_prev2 = (s->prev2_hash == hash) ? 1 : 0;
   s->prev2_hash = s->prev_hash;
   s->prev_hash = hash;

   /* Only passes recorded inside the window get a record and a sequence
    * number; the counters are reset for every pass so the first recorded pass
    * of a window does not inherit the whole command buffer. */
   const uint64_t open_ns = g_diag_t0_ns + (uint64_t)(g_m421tl.at_s * 1e9);

   if (!g_m422c_log.inited) {
      g_m422c_log.cap = M422C_MAX_RECS;
      g_m422c_log.rec = calloc(g_m422c_log.cap, sizeof(*g_m422c_log.rec));
      if (!g_m422c_log.rec)
         g_m422c_log.cap = 0;
      g_m422c_log.inited = true;
   }
   if (g_m422c_log.win_open_ns != open_ns) {
      g_m422c_log.win_open_ns = open_ns;
      g_m422c_log.n = 0;
      g_m422c_log.dropped = 0;
      g_m422c_log.dropped_no_slot = 0;
      g_m422c_log.evicted = 0;
      g_m422c_log.tail_skipped = 0;
   }
   /* A pass recorded in the last 20 ms of the window may not have been
    * submitted when the dump runs 50 ms later, so it would be reported as
    * "recorded but never executed" although the instrument is fine.  Those
    * passes are not logged at all, and the header says how many. */
   const uint64_t close_ns =
      open_ns + (uint64_t)(g_m421tl.window_ms * 1e6);

   if (r.t_ns + 20000000ull > close_ns) {
      g_m422c_log.tail_skipped++;
   } else if (g_m422c_log.rec && g_m422c_log.n < g_m422c_log.cap) {
      r.seq = g_m422c_log.n;
      g_m422c_log.rec[g_m422c_log.n++] = r;
   } else if (g_m422c_log.rec) {
      g_m422c_log.dropped++;
   }

   s->active = 0;
   s->last_done = s->pass_n;
   s->pass_n = ~0u;
   s->draws = 0;
   s->clears = 0;
   memset(s->cnt, 0, sizeof(s->cnt));
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

/* The per-cmdbuf command counters are only meaningful inside the window, so
 * everything outside it is dropped rather than accumulated. */
void
panvk_m422c_cmd(struct panvk_cmd_buffer *cb, unsigned what)
{
   if (what >= PANVK_M422C_CMD_COUNT || !m422c_active())
      return;

   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, true);

   if (s) {
      if (s->cnt[what] < 0xffff)
         s->cnt[what]++;
      s->prev_cmd = s->last_cmd;
      s->last_cmd = (uint8_t)what;
   }
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

void
panvk_m422c_draw(struct panvk_cmd_buffer *cb, unsigned n_draws)
{
   if (!m422c_active())
      return;

   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, true);

   if (s)
      s->draws += n_draws;
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

void
panvk_m422c_clear_att(struct panvk_cmd_buffer *cb)
{
   if (!m422c_active())
      return;

   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, true);

   if (s)
      s->clears++;
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

/* the stage masks of the vkCmdPipelineBarrier2 that is about to emit.
 * Kept on the cmdbuf until the barrier record consumes them, because the emit
 * path itself only sees the normalized per-subqueue dependencies. */
void
panvk_m422c_stage_masks(struct panvk_cmd_buffer *cb, uint32_t src, uint32_t dst)
{
   if (!m422c_active())
      return;

   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, true);

   if (s) {
      s->bar_src_stage |= src;
      s->bar_dst_stage |= dst;
   }
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

void
panvk_m422c_barrier(struct panvk_cmd_buffer *cb, const struct panvk_cs_deps *deps)
{
   if (!m422c_active())
      return;

   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, true);

   if (!s) {
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }

   if (!g_m422c_bars.rec) {
      g_m422c_bars.rec = calloc(M422C_BARRIERS_MAX, sizeof(*g_m422c_bars.rec));
      g_m422c_bars.cap = g_m422c_bars.rec ? M422C_BARRIERS_MAX : 0;
   }
   if (g_m422c_bars.n >= g_m422c_bars.cap) {
      g_m422c_bars.dropped++;
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }

   struct m422c_bar_rec *r = &g_m422c_bars.rec[g_m422c_bars.n];
   memset(r, 0, sizeof(*r));
   r->seq = g_m422c_bars.n++;
   r->after = s->last_done;
   r->src_stage = s->bar_src_stage;
   r->dst_stage = s->bar_dst_stage;
   s->bar_src_stage = s->bar_dst_stage = 0;
   r->prev_cmd = s->prev_cmd;
   r->crc_count = deps->crc.count;
   for (uint32_t i = 0; i < PANVK_SUBQUEUE_COUNT; i++) {
      r->dst_wait[i] = deps->dst[i].wait_subqueue_mask;
      r->src_wait[i] = deps->src[i].wait_sb_mask;
      if (deps->dst[i].conditional)
         r->cond_mask |= BITFIELD_BIT(i);
      if (deps->dst[i].wait_subqueue_mask)
         r->n_edge++;
      r->l2 = MAX2(r->l2, (uint32_t)deps->src[i].cache_flush.l2);
      r->lsc = MAX2(r->lsc, (uint32_t)deps->src[i].cache_flush.lsc);
      r->other = MAX2(r->other, (uint32_t)deps->src[i].cache_flush.others);
   }
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

/* kind 0: a barrier union reached the stream (it may have folded several
 * barriers into one emission).  kind 1: a subqueue emitted the invalidation it
 * owed before its next job. */
void
panvk_m422c_barrier_emit(struct panvk_cmd_buffer *cb, uint32_t kind,
                         uint32_t mask)
{
   if (!m422c_active())
      return;

   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, true);

   if (!s) {
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }

   if (!g_m422c_bemits.rec) {
      g_m422c_bemits.rec =
         calloc(M422C_BEMITS_MAX, sizeof(*g_m422c_bemits.rec));
      g_m422c_bemits.cap = g_m422c_bemits.rec ? M422C_BEMITS_MAX : 0;
   }
   if (g_m422c_bemits.n >= g_m422c_bemits.cap) {
      g_m422c_bemits.dropped++;
      pthread_mutex_unlock(&g_m422c_cb_lock);
      return;
   }

   struct m422c_bemit_rec *r = &g_m422c_bemits.rec[g_m422c_bemits.n];
   r->seq = g_m422c_bemits.n++;
   r->after = s->last_done;
   r->kind = kind;
   r->mask = mask;
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

void
panvk_m422c_xq_wait(struct panvk_cmd_buffer *cb, unsigned what)
{
   if (what >= PANVK_M422C_XQ_COUNT || !m422c_active())
      return;

   pthread_mutex_lock(&g_m422c_cb_lock);
   struct m422c_cb *s = m422c_cb_get(cb, true);

   if (s && s->xq[what] < 0xffff)
      s->xq[what]++;
   pthread_mutex_unlock(&g_m422c_cb_lock);
}

static const char *const m422c_cmd_name[PANVK_M422C_CMD_COUNT] = {
   [PANVK_M422C_CMD_BARRIER] = "barrier",
   [PANVK_M422C_CMD_COPY_B2I] = "copy_b2i",
   [PANVK_M422C_CMD_COPY_I2I] = "copy_i2i",
   [PANVK_M422C_CMD_COPY_I2B] = "copy_i2b",
   [PANVK_M422C_CMD_COPY_B2B] = "copy_b2b",
   [PANVK_M422C_CMD_BLIT] = "blit",
   [PANVK_M422C_CMD_RESOLVE] = "resolve",
   [PANVK_M422C_CMD_CLEAR_IMAGE] = "clear_image",
   [PANVK_M422C_CMD_DISPATCH] = "dispatch",
   [PANVK_M422C_CMD_FILL_UPDATE] = "fill_update",
   [PANVK_M422C_CMD_QUERY] = "query",
   [PANVK_M422C_CMD_EVENT] = "event",
};

/* The window is closed: give the last passes time to write their slots (the
 * dump runs after panvk_m421_track_dump()'s settle, see panvk_m421_tl_dump()). */
void
panvk_m422c_dump(void)
{
   if (!g_m422c_log.rec || g_m422c_log.n == 0 || !g_m422c_ts.meta) {
      mesa_loge("PANVK-DIAG M422C passes: none recorded (skipped=%u)",
                g_m422c_log.skipped);
      return;
   }

   char path[700];
   const uint64_t open_ns_for_dump =
      g_diag_t0_ns + (uint64_t)(g_m421tl.at_s * 1e9);

   if (mkdir(g_dcap.outdir, 0770) != 0 && errno != EEXIST)
      mesa_loge("PANVK-DIAG M422C passes: mkdir(%s): %s", g_dcap.outdir,
                strerror(errno));
   snprintf(path, sizeof(path), "%s/m422c-passes.txt", g_dcap.outdir);
   FILE *f = fopen(path, "w");
   if (!f) {
      char alt[700];

      snprintf(alt, sizeof(alt), "%s/../m422c-passes.txt", g_dcap.outdir);
      f = fopen(alt, "w");
      if (f)
         snprintf(path, sizeof(path), "%s", alt);
   }
   if (!f) {
      mesa_loge("PANVK-DIAG M422C passes: cannot write %s: %s -- no pass table",
                path, strerror(errno));
      return;
   }

   fprintf(f, "#  per-pass identity and GPU timestamps (DIAG build)\n");
   fprintf(f, "# clock=CLOCK_MONOTONIC ns, same axis as the GPU timestamps\n");
   fprintf(f, "# passes=%u dropped=%u dropped_no_slot=%u evicted=%u "
              "tail_skipped=%u skipped_after_close=%u\n",
           g_m422c_log.n, g_m422c_log.dropped, g_m422c_log.dropped_no_slot,
           g_m422c_log.evicted, g_m422c_log.tail_skipped,
           g_m422c_log.skipped);
   fprintf(f, "# PASS seq t_ns index flags ra_x ra_y ra_w ra_h layers draws "
              "clears fbd vk_meta same_prev same_prev2 no_job emit cmds cmdcnt\n");
   fprintf(f, "#   cmdcnt is one name:count pair per set bit of cmds\n");
   fprintf(f, "# ATT  seq att kind image view_format width height mip "
              "base_layer layer_count image_type samples load_op store_op\n");
   fprintf(f, "# TS   index v0 v1 f0 f1 f2 state\n");
   fprintf(f, "#   state: ok / nostamp / nonmono / reused\n");
   fprintf(f, "# BARRIER seq after prev src_stage dst_stage w0 w1 w2 s0 s1 s2 "
              "cond l2 lsc other crc edges\n");
   fprintf(f, "#   after = the global pass index this barrier follows "
              "(4294967295 = before the first pass);\n");
   fprintf(f, "#   wN = dst[N].wait_subqueue_mask, sN = src[N].wait_sb_mask, "
              "cond = bitmask of conditional dsts;\n");
   fprintf(f, "#   prev = the command recorded immediately before it "
              "(BARRIER/COPY_B2B/...); l2/lsc/other are the flush modes "
              "(0 none, 1 clean, 2 clean+invalidate)\n");

   uint32_t ok = 0, nostamp = 0, nonmono = 0, reused = 0;
   uint32_t bar_next = 0;

   /* Barriers that were emitted before the first pass of the window (or
    * before any pass at all: UINT32_MAX). */
   while (bar_next < g_m422c_bars.n &&
          (g_m422c_bars.rec[bar_next].after == ~0u ||
           g_m422c_bars.rec[bar_next].after == 0)) {
      const struct m422c_bar_rec *br = &g_m422c_bars.rec[bar_next];

      fprintf(f, "BARRIER %u %u %s 0x%08x 0x%08x %u %u %u %u %u %u 0x%x "
                 "%u %u %u %u %u\n",
              br->seq, br->after, m422c_cmd_name[br->prev_cmd], br->src_stage,
              br->dst_stage, br->dst_wait[0], br->dst_wait[1], br->dst_wait[2],
              br->src_wait[0], br->src_wait[1], br->src_wait[2],
              br->cond_mask, br->l2, br->lsc, br->other, br->crc_count,
              br->n_edge);
      bar_next++;
   }

   for (uint32_t i = 0; i < g_m422c_log.n; i++) {
      const struct m422c_pass_rec *r = &g_m422c_log.rec[i];

      fprintf(f, "PASS %u %" PRIu64 " %u %u %u %u %u %u %u %u %u %u %u %u %u "
                 "%u %u",
              r->seq, r->t_ns, r->index, r->flags, r->ra_x, r->ra_y, r->ra_w,
              r->ra_h, r->layer_count, r->draws, r->clears, r->fbd, r->vk_meta,
              r->same_prev, r->same_prev2, r->no_job, r->emit);
      fprintf(f, " 0x%04x", r->cmds);
      for (unsigned c = 0; c < PANVK_M422C_CMD_COUNT; c++) {
         if (r->cmd_count[c])
            fprintf(f, " %s:%u", m422c_cmd_name[c], r->cmd_count[c]);
      }
      fprintf(f, "\n");

      for (unsigned a = 0; a < r->n_att; a++) {
         const struct m422c_att_rec *at = &r->att[a];

         fprintf(f, "ATT %u %u %u 0x%" PRIx64 " %u %u %u %u %u %u %u %u %u %u\n",
                 r->seq, at->att_idx, at->kind, at->image, at->view_format,
                 at->width, at->height, at->mip, at->base_layer,
                 at->layer_count, at->image_type, at->samples, at->load_op,
                 at->store_op);
      }

      const uint32_t e = r->index % M422C_TS_ENTRIES;
      uint64_t ts[M422C_TS_COUNT];
      const char *state;

      if (g_m422c_ts.meta[e].n != r->index) {
         state = "reused";
         memset(ts, 0, sizeof(ts));
         reused++;
      } else {
         for (unsigned k = 0; k < M422C_TS_COUNT; k++)
            ts[k] = g_m422c_ts.host[(uint64_t)e * (M422C_TS_STRIDE / 8) + k];

         /* A slot this pass did not emit is left at zero on purpose, so the
          * ordering check must only look at the slots the pass really wrote:
          * comparing against a zero would call every "V1 absent, F0 present"
          * pass non-monotone. */
         const uint8_t em = r->emit;
         bool any = false, mono = true;

         for (unsigned k = 0; k < M422C_TS_ORIG; k++) {
            if ((em & BITFIELD_BIT(k)) && ts[k])
               any = true;
         }
         /* Only the two chains this round has to prove: the tiler chain
          * V0 <= V1 <= F1 and the fragment chain F0 <= F1 <= F2.  V1 and F0
          * are on different subqueues and run in parallel, so no order between
          * them is required (or observed). */
         static const uint8_t chains[2][3] = {
            { M422C_SLOT_V0, M422C_SLOT_V1, M422C_SLOT_F1 },
            { M422C_SLOT_F0, M422C_SLOT_F1, M422C_SLOT_F2 },
         };
         for (unsigned c = 0; c < 2; c++) {
            bool have = false;
            uint64_t prev = 0;

            for (unsigned k = 0; k < 3; k++) {
               const unsigned s = chains[c][k];

               if (!(em & BITFIELD_BIT(s)) || !ts[s])
                  continue;
               if (have && ts[s] < prev)
                  mono = false;
               prev = ts[s];
               have = true;
            }
         }
         if (!any) {
            state = "nostamp";
            nostamp++;
         } else if (!mono) {
            state = "nonmono";
            nonmono++;
         } else {
            state = "ok";
            ok++;
         }
      }
      fprintf(f, "TS %u", r->index);
      for (unsigned k = 0; k < M422C_TS_ORIG; k++)
         fprintf(f, " %" PRIu64, ts[k]);
      fprintf(f, " %s", state);
      for (unsigned k = M422C_TS_ORIG; k < M422C_TS_COUNT; k++)
         fprintf(f, " %" PRIu64, ts[k]);
      fprintf(f, "\n");

      /* the barriers emitted between this pass and the next one. */
      for (uint32_t b = bar_next; b < g_m422c_bars.n; b++) {
         const struct m422c_bar_rec *br = &g_m422c_bars.rec[b];

         if (br->after != r->index)
            break;
         fprintf(f, "BARRIER %u %u %s 0x%08x 0x%08x %u %u %u %u %u %u 0x%x "
                    "%u %u %u %u %u\n",
                 br->seq, br->after, m422c_cmd_name[br->prev_cmd],
                 br->src_stage, br->dst_stage,
                 br->dst_wait[0], br->dst_wait[1], br->dst_wait[2],
                 br->src_wait[0], br->src_wait[1], br->src_wait[2],
                 br->cond_mask, br->l2, br->lsc, br->other, br->crc_count,
                 br->n_edge);
         bar_next = b + 1;
      }
   }

   fprintf(f, "# BARRIER summary: recorded=%u dropped=%u cap=%u\n",
           g_m422c_bars.n, g_m422c_bars.dropped, g_m422c_bars.cap);
   /* Any barrier whose pass never made it into the table still gets a line, so
    * the count in the summary and the lines on disk agree. */
   for (uint32_t b = bar_next; b < g_m422c_bars.n; b++) {
      const struct m422c_bar_rec *br = &g_m422c_bars.rec[b];

      fprintf(f, "BARRIER %u %u %s 0x%08x 0x%08x %u %u %u %u %u %u 0x%x "
                 "%u %u %u %u %u\n",
              br->seq, br->after, m422c_cmd_name[br->prev_cmd], br->src_stage,
              br->dst_stage, br->dst_wait[0], br->dst_wait[1], br->dst_wait[2],
              br->src_wait[0], br->src_wait[1], br->src_wait[2],
              br->cond_mask, br->l2, br->lsc, br->other, br->crc_count,
              br->n_edge);
   }

   fprintf(f, "# BARRIER_EMIT summary: emitted=%u dropped=%u cap=%u\n",
           g_m422c_bemits.n, g_m422c_bemits.dropped, g_m422c_bemits.cap);
   for (uint32_t e = 0; e < g_m422c_bemits.n; e++) {
      const struct m422c_bemit_rec *be = &g_m422c_bemits.rec[e];

      fprintf(f, "BARRIER_EMIT %u %u %u 0x%x\n", be->seq, be->after, be->kind,
              be->mask);
   }

   fprintf(f, "# TS summary: passes=%u ok=%u nostamp=%u nonmono=%u reused=%u "
              "tracker_size=%u\n",
           g_m422c_log.n, ok, nostamp, nonmono, reused, M422C_TS_ENTRIES);

   /* The GPU clock at both ends of this window (and the 5 s ticks around it).
    * This is a hardware signal, unlike the wrapper union: it answers "was the
    * unit running and how fast", not "which block was busy" -- the per-block
    * counters reset across submissions (see evidence/hwcnt.md). */
   kbase_m422c_hw_now();
   const uint64_t hw_open = open_ns_for_dump;
   const uint64_t hw_lo = hw_open > 5000000000ull ? hw_open - 5000000000ull : 0;
   const uint64_t hw_hi = hw_open + (uint64_t)(g_m421tl.window_ms * 1e6) +
                          5000000000ull;

   fprintf(f, "# HW samples=%u\n", kbase_m422c_hw_n());
   for (uint32_t i = 0; i < kbase_m422c_hw_n(); i++) {
      uint64_t t = 0;
      uint32_t mhz = 0;
      const char *st = kbase_m422c_hw_state_name_at(i, &t, &mhz);

      if (!st || t < hw_lo || t > hw_hi)
         continue;
      fprintf(f, "# HW %" PRIu64 " %.1fMHz %s\n", t, mhz / 10.0, st);
   }

   /* One line per command buffer: the cross-subqueue waits it emitted, by
    * reason.  Every emission point in this driver is in this enum (see the
    * header); the native-timeline waits are the only other site and are off
    * unless PANVK_KBASE_NATIVE_TIMELINE is set. */
   fprintf(f, "# XQ cmdbuf=<ptr> waiting=<total> barrier=<n> tiling=<n> "
              "desc_ring=<n> other=<n>\n");
   for (unsigned i = 0; i < g_m422c_cb_used; i++) {
      const struct m422c_cb *s = &g_m422c_cb[i];
      uint64_t total = 0;

      if (!s->cb)
         continue;
      for (unsigned k = 0; k < PANVK_M422C_XQ_COUNT; k++)
         total += s->xq[k];
      if (total == 0)
         continue;
      fprintf(f, "XQ cmdbuf=0x%" PRIx64 " waiting=%" PRIu64, 
              (uint64_t)(uintptr_t)s->cb, total);
      static const char *const xq_name[PANVK_M422C_XQ_COUNT] = {
         "barrier", "tiling", "desc_ring", "other",
      };
      for (unsigned k = 0; k < PANVK_M422C_XQ_COUNT; k++)
         fprintf(f, " %s=%u", xq_name[k], s->xq[k]);
      fprintf(f, "\n");
   }
   fclose(f);
   mesa_loge("PANVK-DIAG M422C passes: %s (%u passes, ok=%u nostamp=%u "
             "nonmono=%u reused=%u)",
             path, g_m422c_log.n, ok, nostamp, nonmono, reused);
}

#endif /* PANVK_KBASE_DIAG */
