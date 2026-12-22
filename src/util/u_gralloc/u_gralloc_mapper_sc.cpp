/*
 * u_gralloc backend on the Android stable-C IMapper (AIMapper V5).
 * the standard-metadata blobs are decoded *structurally*.
 *
 * Why this exists
 * ---------------
 * The platform loader's WSI hands the driver a VkNativeBufferANDROID whose
 * `stride` field it copies from ANativeWindowBuffer::stride
 * (frameworks/native/vulkan/libvulkan/swapchain.cpp:2095). On this device that
 * legacy field is 0, so Mesa's u_gralloc *fallback* backend -- the only one our
 * builds could create -- had `pixel_stride == 0` and returned -EINVAL from
 * stride = hnd->pixel_stride * get_hal_format_bpp(hnd->hal_format);
 * (u_gralloc_fallback.c), which turned vkCreateSwapchainKHR into
 * VK_ERROR_INVALID_EXTERNAL_HANDLE. See facts B.86.
 *
 * The real layout only exists as gralloc *metadata*. Android 12+ exposes it
 * through the stable-C IMapper ABI (AIMapper V5), implemented by the vendor
 * mapper module (/vendor/lib64/hw/mapper.xring.so on this device: it exports
 * AIMapper_loadIMapper and GrallocMapperV5::getStandardMetadata).
 *
 * Blob framing (facts F2)
 * -----------------------
 * Every standard metadata value is returned as
 * u64 nameLen | name | i64 type | payload
 * with name = "android.hardware.graphics.common.StandardMetadataType"
 * (nameLen = 53, so the prefix is 69 bytes) and payload the value itself,
 * little endian. The older code guessed where the value sat inside the blob
 * ("head or tail", with a layout=1/2 mode and a fallback that reinterpreted a
 * too-large STRIDE as a byte pitch). That heuristic read this device's STRIDE
 * -- whose payload is 0x00000000 -- as the *name length* 53, i.e. row_pitch
 * 212, and a linear buffer imported that way gets a wrong pitch. The parsing
 * below validates the prefix and the payload length per type and refuses the
 * metadata when it does not match.
 *
 * Layouts always come from PLANE_LAYOUTS (15), which mapper5 requires for every
 * buffer, linear and AFBC alike. STRIDE (23) is only cross-checked when the
 * vendor actually filled it in (payload != 0) and never overrides the layout.
 *
 * The vendor module is opened the way the platform opens vendor HALs
 * (android_load_sphal_library -> the exported "sphal" namespace); the module
 * name is derived from the device's own properties, with mapper.default.so as
 * the last resort. Every step is logged so the device log shows which path was
 * taken and what the metadata said.
 *
 * Compiled in only with -Du-gralloc-stable-c-mapper=true (the bionic
 * distribution build); glibc development builds keep the previous backend set.
 */
#include <dlfcn.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/system_properties.h>

#include <drm-uapi/drm_fourcc.h>

#include "util/log.h"
#include "util/macros.h"
#include "util/u_memory.h"
#include "u_gralloc_internal.h"

#include <android/hardware/graphics/mapper/IMapper.h>

/* android.hardware.graphics.common.StandardMetadataType (AIDL enum values) */
enum {
   SC_METADATA_WIDTH = 3,
   SC_METADATA_HEIGHT = 4,
   SC_METADATA_LAYER_COUNT = 5,
   SC_METADATA_PIXEL_FORMAT_FOURCC = 7,
   SC_METADATA_PIXEL_FORMAT_MODIFIER = 8,
   SC_METADATA_ALLOCATION_SIZE = 10,
   SC_METADATA_PLANE_LAYOUTS = 15,
   /* "uint32_t, in pixels -- required metadata in mapper5" */
   SC_METADATA_STRIDE = 23,
};

#define SC_STD_NAME "android.hardware.graphics.common.StandardMetadataType"
#define SC_COMP_NAME "android.hardware.graphics.common.PlaneLayoutComponentType"
#define SC_STD_NAME_LEN (sizeof(SC_STD_NAME) - 1)   /* 53 */
#define SC_COMP_NAME_LEN (sizeof(SC_COMP_NAME) - 1) /* 57 */
/* u64 nameLen | name | i64 type */
#define SC_PREFIX_LEN (8 + SC_STD_NAME_LEN + 8)     /* 69 */

#define SC_FOURCC_PAYLOAD_LEN 4
#define SC_STRIDE_PAYLOAD_LEN 4
#define SC_U64_PAYLOAD_LEN 8

/* -ENODATA: the vendor mapper does not answer for this type (the caller may
 * fall back to something it already knows).  -EINVAL: it answered, but the blob
 * is not the documented shape -- that is a hard error (facts F2). */
#define SC_ABSENT (-ENODATA)

struct mapper_sc {
   struct u_gralloc base;
   AIMapper *mapper;
   char module_name[160];
};

static uint32_t fourcc_bytes_per_pixel(uint32_t fourcc);
static int decode_plane_layouts(struct mapper_sc *gr, buffer_handle_t handle,
                                struct u_gralloc_buffer_basic_info *out);

/* The blob for one standard metadata value is LARGER than the value itself:
 * this device returns 73 bytes for the uint32 types and 77 for the uint64 ones,
 * and it only writes when the caller's buffer is at least that big (documented
 * stable-C semantics: "the number of bytes written to destBuffer or which would
 * have been written if destBufferSize was large enough").  So ask for the size
 * first, read the whole blob, log it, and hand the payload to the caller. */
#define SC_BLOB_MAX 256

static int32_t
sc_raw_get(struct mapper_sc *gr, buffer_handle_t handle, int64_t type, const char *name,
           void *out, size_t out_size)
{
   int32_t ret = gr->mapper->v5.getStandardMetadata(handle, type, out, out_size);
   mesa_logi("u_gralloc(sc-mapper): getStandardMetadata(%s=%lld) -> %d (want %zu)", name,
             (long long)type, ret, out_size);
   if (ret >= 0 && (out == NULL || (size_t)ret <= out_size))
      return ret;

   /* getStandardMetadata is documented as "equivalent to getMetadata when passed
    * an AIMapper_MetadataType with name '...StandardMetadataType'"; a vendor may
    * implement only the older entry point. */
   static const char std_name[] = SC_STD_NAME;
   AIMapper_MetadataType mt = { .name = std_name, .value = type };
   ret = gr->mapper->v5.getMetadata(handle, mt, out, out_size);
   mesa_logi("u_gralloc(sc-mapper): getMetadata(%s=%lld) -> %d (want %zu)", name,
             (long long)type, ret, out_size);
   return ret;
}

/* Query + read one whole metadata blob (prefix included).  Returns 0, SC_ABSENT
 * (-ENODATA) when the mapper does not answer for this type, or -EINVAL when the
 * size query itself is nonsense. */
static int
sc_read_blob(struct mapper_sc *gr, buffer_handle_t handle, int64_t type, const char *name,
             uint8_t *buf, size_t buf_size, size_t *out_len)
{
   int32_t need = sc_raw_get(gr, handle, type, name, NULL, 0);
   if (need <= 0)
      return SC_ABSENT;
   if ((size_t)need > buf_size) {
      mesa_loge("u_gralloc(sc-mapper): %s blob needs %d bytes, have %zu", name, need, buf_size);
      return -EINVAL;
   }

   int32_t got = sc_raw_get(gr, handle, type, name, buf, (size_t)need);
   if (got <= 0)
      return SC_ABSENT;
   if ((size_t)got != (size_t)need)
      mesa_logi("u_gralloc(sc-mapper): %s: size query said %d, read returned %d", name, need, got);

   *out_len = (size_t)got;

   char hex[3 * 96 + 1];
   size_t n = MIN2(*out_len, 96), o = 0;
   for (size_t i = 0; i < n; i++)
      o += snprintf(hex + o, sizeof(hex) - o, "%02x", buf[i]);
   mesa_logi("u_gralloc(sc-mapper): %s=%lld blob %zu bytes [%s%s]", name, (long long)type,
             *out_len, hex, *out_len > n ? "..." : "");
   return 0;
}

static uint64_t
rd_le(const uint8_t *p, unsigned n)
{
   uint64_t v = 0;
   for (unsigned i = 0; i < n; i++)
      v |= (uint64_t)p[i] << (8 * i);
   return v;
}

/* The one place that knows the standard-metadata blob framing (facts F2):
 * u64 nameLen(53) | "android.hardware.graphics.common.StandardMetadataType"
 * | i64 type | payload
 * Strictly validates all three prefix fields and hands back the payload slice.
 */
static int
sc_parse_std_blob(const uint8_t *buf, size_t len, int64_t expect_type, const uint8_t **payload,
                  size_t *payload_len)
{
   if (len < SC_PREFIX_LEN) {
      mesa_loge("u_gralloc(sc-mapper): blob is %zu B, shorter than the %u B prefix (type %lld)",
                len, (unsigned)SC_PREFIX_LEN, (long long)expect_type);
      return -EINVAL;
   }

   const uint64_t namelen = rd_le(buf, 8);
   if (namelen != SC_STD_NAME_LEN) {
      mesa_loge("u_gralloc(sc-mapper): blob name length is %llu, expected %u (type %lld)",
                (unsigned long long)namelen, (unsigned)SC_STD_NAME_LEN, (long long)expect_type);
      return -EINVAL;
   }
   if (memcmp(buf + 8, SC_STD_NAME, SC_STD_NAME_LEN) != 0) {
      mesa_loge("u_gralloc(sc-mapper): blob name is not \"%s\" (type %lld)", SC_STD_NAME,
                (long long)expect_type);
      return -EINVAL;
   }
   const int64_t type = (int64_t)rd_le(buf + 8 + SC_STD_NAME_LEN, 8);
   if (type != expect_type) {
      mesa_loge("u_gralloc(sc-mapper): blob carries type %lld, asked for %lld", (long long)type,
                (long long)expect_type);
      return -EINVAL;
   }

   *payload = buf + SC_PREFIX_LEN;
   *payload_len = len - SC_PREFIX_LEN;
   return 0;
}

/* Read + validate one blob, returning its payload. */
static int
sc_read_std(struct mapper_sc *gr, buffer_handle_t handle, int64_t type, const char *name,
            uint8_t *buf, size_t buf_size, const uint8_t **payload, size_t *payload_len,
            size_t *blob_len)
{
   size_t len = 0;
   int ret = sc_read_blob(gr, handle, type, name, buf, buf_size, &len);
   if (ret != 0)
      return ret;

   ret = sc_parse_std_blob(buf, len, type, payload, payload_len);
   if (ret != 0) {
      mesa_loge("u_gralloc(sc-mapper): %s (%lld): blob prefix rejected (%zu B)", name,
                (long long)type, len);
      return ret;
   }
   if (blob_len != NULL)
      *blob_len = len;
   return 0;
}

static int
sc_read_u32(struct mapper_sc *gr, buffer_handle_t handle, int64_t type, const char *name,
            uint32_t *out)
{
   uint8_t buf[SC_BLOB_MAX];
   const uint8_t *payload = NULL;
   size_t payload_len = 0, blob_len = 0;

   int ret = sc_read_std(gr, handle, type, name, buf, sizeof(buf), &payload, &payload_len,
                         &blob_len);
   if (ret != 0)
      return ret;
   if (payload_len != SC_FOURCC_PAYLOAD_LEN) {
      mesa_loge("u_gralloc(sc-mapper): %s (%lld) payload is %zu B, expected %u (u32)", name,
                (long long)type, payload_len, (unsigned)SC_FOURCC_PAYLOAD_LEN);
      return -EINVAL;
   }
   *out = (uint32_t)rd_le(payload, 4);
   mesa_logi("u_gralloc(sc-mapper): %s=%lld -> %u (blob %zu B)", name, (long long)type, *out,
             blob_len);
   return 0;
}

static int
sc_read_u64(struct mapper_sc *gr, buffer_handle_t handle, int64_t type, const char *name,
            uint64_t *out)
{
   uint8_t buf[SC_BLOB_MAX];
   const uint8_t *payload = NULL;
   size_t payload_len = 0, blob_len = 0;

   int ret = sc_read_std(gr, handle, type, name, buf, sizeof(buf), &payload, &payload_len,
                         &blob_len);
   if (ret != 0)
      return ret;
   if (payload_len != SC_U64_PAYLOAD_LEN) {
      mesa_loge("u_gralloc(sc-mapper): %s (%lld) payload is %zu B, expected %u (u64)", name,
                (long long)type, payload_len, (unsigned)SC_U64_PAYLOAD_LEN);
      return -EINVAL;
   }
   *out = rd_le(payload, 8);
   mesa_logi("u_gralloc(sc-mapper): %s=%lld -> %llu (blob %zu B)", name, (long long)type,
             (unsigned long long)*out, blob_len);
   return 0;
}

static bool
known_fourcc(uint32_t f)
{
   switch (f) {
   case DRM_FORMAT_ABGR8888:
   case DRM_FORMAT_XBGR8888:
   case DRM_FORMAT_ARGB8888:
   case DRM_FORMAT_XRGB8888:
   case DRM_FORMAT_RGB565:
   case DRM_FORMAT_ABGR2101010:
   case DRM_FORMAT_ABGR16161616F:
   case DRM_FORMAT_NV12:
      return true;
   default:
      return false;
   }
}

static int
mapper_sc_get_buffer_basic_info(struct u_gralloc *gralloc,
                                struct u_gralloc_buffer_handle *hnd,
                                struct u_gralloc_buffer_basic_info *out)
{
   struct mapper_sc *gr = (struct mapper_sc *)gralloc;

   if (gr->mapper == NULL || hnd->handle == NULL)
      return -EINVAL;

   buffer_handle_t handle = hnd->handle;
   buffer_handle_t imported = NULL;

   /* FOURCC (7) -- a u32 payload.  When the mapper answers for it the blob must
    * be well formed (hard error otherwise); a mapper that does not answer for
    * this handle at all is retried once through stable-C importBuffer, and the
    * HAL format the caller already knows is the last resort. */
   uint32_t fourcc = 0;
   int ret = sc_read_u32(gr, handle, SC_METADATA_PIXEL_FORMAT_FOURCC, "fourcc", &fourcc);
   if (ret == SC_ABSENT) {
      AIMapper_Error ierr = gr->mapper->v5.importBuffer(hnd->handle, &imported);
      mesa_logi("u_gralloc(sc-mapper): importBuffer -> %d (%p)", (int)ierr, (void *)imported);
      if (ierr == AIMAPPER_ERROR_NONE && imported != NULL) {
         handle = imported;
         ret = sc_read_u32(gr, handle, SC_METADATA_PIXEL_FORMAT_FOURCC, "fourcc", &fourcc);
      }
   }
   if (ret == SC_ABSENT) {
      const int mapped = get_fourcc_from_hal_format(hnd->hal_format);
      if (mapped > 0) {
         fourcc = (uint32_t)mapped;
         mesa_logi("u_gralloc(sc-mapper): fourcc from hal_format 0x%x -> 0x%08x",
                   hnd->hal_format, fourcc);
         ret = 0;
      }
   }
   if (ret != 0) {
      if (imported != NULL)
         gr->mapper->v5.freeBuffer(imported);
      mesa_loge("u_gralloc(sc-mapper): no usable PIXEL_FORMAT_FOURCC (%d, hal_format 0x%x)", ret,
                hnd->hal_format);
      return ret;
   }
   if (!known_fourcc(fourcc))
      mesa_logi("u_gralloc(sc-mapper): fourcc 0x%08x is not in the known list", fourcc);

   /* STRIDE (23) -- a u32 payload.  Only a cross-check: on this device the
    * vendor leaves it at 0, and the layout always comes from PLANE_LAYOUTS. */
   uint32_t stride_px = 0;
   ret = sc_read_u32(gr, handle, SC_METADATA_STRIDE, "stride", &stride_px);
   if (ret == SC_ABSENT) {
      stride_px = 0;
   } else if (ret != 0) {
      if (imported != NULL)
         gr->mapper->v5.freeBuffer(imported);
      return ret;
   }

   /* PIXEL_FORMAT_MODIFIER (8) -- a u64 payload; decides linear vs AFBC. */
   uint64_t modifier = DRM_FORMAT_MOD_INVALID;
   ret = sc_read_u64(gr, handle, SC_METADATA_PIXEL_FORMAT_MODIFIER, "modifier", &modifier);
   if (ret == SC_ABSENT) {
      modifier = DRM_FORMAT_MOD_INVALID;
   } else if (ret != 0) {
      if (imported != NULL)
         gr->mapper->v5.freeBuffer(imported);
      return ret;
   }

   /* WIDTH/HEIGHT/ALLOCATION_SIZE -- u64 payloads, logged for the record and
    * used to sanity-check the decoded layout.
    *
    * this table used to be `static const struct {...; uint64_t *v; }
    * extra[]`. A function-local static is initialised on the *first* call only,
    * so its three pointers kept pointing at that first call's `width`/`height`/
    * `alloc_size`; every later call wrote three u64s to whatever lived at those
    * addresses in the *current* frame. With a different call depth that lands
    * on somebody else's locals -- on the device it clobbered the platform
    * loader's stack canary, which aborted the second swapchain creation
    * (facts B.100). The table is now an ordinary automatic (no `static`), so it
    * is re-initialised with the addresses of *this* frame on every call. */
   uint64_t width = 0, height = 0, alloc_size = 0;
   {
      const struct { int64_t type; const char *name; uint64_t *v; } extra[] = {
         { SC_METADATA_WIDTH, "width", &width },
         { SC_METADATA_HEIGHT, "height", &height },
         { SC_METADATA_ALLOCATION_SIZE, "alloc_size", &alloc_size },
      };
      for (unsigned e = 0; e < ARRAY_SIZE(extra); e++) {
         ret = sc_read_u64(gr, handle, extra[e].type, extra[e].name, extra[e].v);
         if (ret == SC_ABSENT) {
            *extra[e].v = 0;
         } else if (ret != 0) {
            if (imported != NULL)
               gr->mapper->v5.freeBuffer(imported);
            return ret;
         }
      }
   }

   memset(out, 0, sizeof(*out));
   out->drm_fourcc = fourcc;
   out->modifier = modifier;
   out->layer_count = 1;
   out->num_planes = 1;
   out->offsets[0] = 0;
   out->fds[0] = hnd->handle->data[0];

   /* The layout: PLANE_LAYOUTS (15), always -- mapper5 requires it for every
    * buffer, linear and AFBC alike. */
   ret = decode_plane_layouts(gr, handle, out);
   if (ret != 0) {
      if (imported != NULL)
         gr->mapper->v5.freeBuffer(imported);
      mesa_loge("u_gralloc(sc-mapper): PLANE_LAYOUTS could not be decoded for modifier "
                "0x%016llx (stride=%u px) -- refusing", (unsigned long long)modifier, stride_px);
      return ret;
   }

   out->drm_fourcc = fourcc;
   out->modifier = modifier;
   mesa_logi("u_gralloc(sc-mapper): fourcc=0x%08x modifier=0x%016llx %d plane(s) from "
             "PLANE_LAYOUTS (stride[0]=%d offset[0]=%d)",
             fourcc, (unsigned long long)modifier, out->num_planes, out->strides[0],
             out->offsets[0]);

   if (width != 0 || height != 0 || alloc_size != 0)
      mesa_logi("u_gralloc(sc-mapper): metadata says %llux%llu alloc=%llu bytes", 
                (unsigned long long)width, (unsigned long long)height,
                (unsigned long long)alloc_size);

   /* Cross-check the legacy STRIDE metadata when the vendor filled it in.  A
    * disagreement is logged, never used: PLANE_LAYOUTS is the authority. */
   if (stride_px != 0) {
      const uint32_t bpp = fourcc_bytes_per_pixel(fourcc);
      const uint64_t from_stride = (uint64_t)stride_px * bpp;
      if (from_stride != (uint64_t)out->strides[0]) {
         mesa_logi("u_gralloc(sc-mapper): STRIDE=%u px (%llu B at bpp %u) disagrees with plane0 "
                   "strideInBytes=%d -- keeping PLANE_LAYOUTS", stride_px,
                   (unsigned long long)from_stride, bpp, out->strides[0]);
      } else {
         mesa_logi("u_gralloc(sc-mapper): STRIDE=%u px agrees with plane0 strideInBytes=%d",
                   stride_px, out->strides[0]);
      }
   }

   if (imported != NULL)
      gr->mapper->v5.freeBuffer(imported);

   return 0;
}

static int
mapper_sc_get_buffer_color_info(struct u_gralloc *gralloc,
                                struct u_gralloc_buffer_handle *hnd,
                                struct u_gralloc_buffer_color_info *out)
{
   (void)gralloc;
   (void)hnd;

   /* The dataspace metadata is not needed for the swapchain layout path this
    * backend exists for (only AHardwareBuffer imports read it); report
    * "unknown" rather than guessing a colour space. */
   memset(out, 0, sizeof(*out));
   return 0;
}

static int
mapper_sc_destroy(struct u_gralloc *gralloc)
{
   free(gralloc);
   return 0;
}

static uint32_t
fourcc_bytes_per_pixel(uint32_t fourcc)
{
   switch (fourcc) {
   case DRM_FORMAT_RGB565:
   case DRM_FORMAT_BGR565:
      return 2;
   case DRM_FORMAT_ABGR16161616F:
   case DRM_FORMAT_ABGR16161616:
      return 8;
   /* single-sample planes of the planar formats */
   case DRM_FORMAT_NV12:
   case DRM_FORMAT_NV21:
   case DRM_FORMAT_YUV420:
   case DRM_FORMAT_YVU420:
   case DRM_FORMAT_P010:
      return 1;
   default:
      return 4;
   }
}

/* Little-endian readers with bounds checks: everything the stable-C mapper
 * returns for the scalar standard metadata types is documented as
 * "N bytes written in little endian". */
static bool
read_u64(const uint8_t *buf, size_t size, size_t *off, uint64_t *out)
{
   if (*off + 8 > size)
      return false;
   uint64_t v = 0;
   for (int i = 7; i >= 0; i--)
      v = (v << 8) | buf[*off + i];
   *off += 8;
   *out = v;
   return true;
}

/* PLANE_LAYOUTS (15) payload.  Measured framing on this device (505 bytes for
 * one RGBA plane including the 69 B prefix, decoded field by field):
 * u64 planeCount
 * per plane: u64 componentCount, then per component (89 B for the 57-char
 * name): u64 nameLen(57) | "android.hardware.graphics.common.
 * PlaneLayoutComponentType" | i64 componentType | i64 offsetInBits
 * | i64 sizeInBits
 * then 8 x i64: offsetInBytes, sampleIncrementInBits, strideInBytes,
 * widthInSamples, heightInSamples, totalSizeInBytes, horizontalSubsampling,
 * verticalSubsampling
 * (1 plane, 4 components: 8 + 8 + 4*89 + 8*8 = 436 payload, + 69 = 505.)
 *
 * Every field is validated: both names must match exactly, the counts must be in
 * range and the parse must consume the payload exactly.  A layout that does not
 * match the blob is worse than no layout at all -- the driver would import the
 * buffer with a wrong pitch and silently render garbage. */
static bool
read_bytes(const uint8_t *buf, size_t size, size_t *off, const char *expect, size_t n,
           const char *what)
{
   if (*off + n > size) {
      mesa_loge("u_gralloc(sc-mapper): %s: need %zu bytes at offset %zu, payload is %zu", what, n,
                *off, size);
      return false;
   }
   if (memcmp(buf + *off, expect, n) != 0) {
      mesa_loge("u_gralloc(sc-mapper): %s: name mismatch at offset %zu", what, *off);
      return false;
   }
   *off += n;
   return true;
}

static int
decode_plane_layouts_payload(const uint8_t *buf, size_t size, buffer_handle_t handle,
                             struct u_gralloc_buffer_basic_info *out)
{
   size_t off = 0;
   uint64_t nplanes = 0;

   if (!read_u64(buf, size, &off, &nplanes) || nplanes == 0 || nplanes > 4) {
      mesa_loge("u_gralloc(sc-mapper): plane_layouts: bad plane count (offset %zu)", off);
      return -EINVAL;
   }

   int fd_index = 0;

   for (uint64_t p = 0; p < nplanes; p++) {
      uint64_t ncomp = 0;
      if (!read_u64(buf, size, &off, &ncomp) || ncomp == 0 || ncomp > 8) {
         mesa_loge("u_gralloc(sc-mapper): plane_layouts: plane %llu bad component count "
                   "(offset %zu)", (unsigned long long)p, off);
         return -EINVAL;
      }
      for (uint64_t c = 0; c < ncomp; c++) {
         uint64_t complen = 0, ctype = 0, obits = 0, sbits = 0;
         if (!read_u64(buf, size, &off, &complen) || complen != SC_COMP_NAME_LEN ||
             !read_bytes(buf, size, &off, SC_COMP_NAME, (size_t)complen, "component name") ||
             !read_u64(buf, size, &off, &ctype) || !read_u64(buf, size, &off, &obits) ||
             !read_u64(buf, size, &off, &sbits)) {
            mesa_loge("u_gralloc(sc-mapper): plane_layouts: plane %llu component %llu malformed "
                      "(offset %zu)", (unsigned long long)p, (unsigned long long)c, off);
            return -EINVAL;
         }
         mesa_logi("u_gralloc(sc-mapper): plane %llu component %llu type=0x%llx "
                   "offsetInBits=%llu sizeInBits=%llu", (unsigned long long)p,
                   (unsigned long long)c, (unsigned long long)ctype,
                   (unsigned long long)obits, (unsigned long long)sbits);
      }

      uint64_t offset = 0, sample_inc = 0, stride = 0;
      uint64_t width = 0, height = 0, total = 0, hsub = 0, vsub = 0;
      if (!read_u64(buf, size, &off, &offset) || !read_u64(buf, size, &off, &sample_inc) ||
          !read_u64(buf, size, &off, &stride) || !read_u64(buf, size, &off, &width) ||
          !read_u64(buf, size, &off, &height) || !read_u64(buf, size, &off, &total) ||
          !read_u64(buf, size, &off, &hsub) || !read_u64(buf, size, &off, &vsub)) {
         mesa_loge("u_gralloc(sc-mapper): plane_layouts: plane %llu truncated (offset %zu)",
                   (unsigned long long)p, off);
         return -EINVAL;
      }

      mesa_logi("u_gralloc(sc-mapper): plane %llu offsetInBytes=%llu sampleIncrementInBits=%llu "
                "strideInBytes=%llu %llux%llu totalSizeInBytes=%llu subsampling=%llu/%llu",
                (unsigned long long)p, (unsigned long long)offset,
                (unsigned long long)sample_inc, (unsigned long long)stride,
                (unsigned long long)width, (unsigned long long)height,
                (unsigned long long)total, (unsigned long long)hsub, (unsigned long long)vsub);

      if (stride == 0 || stride > INT32_MAX || offset > INT32_MAX) {
         mesa_loge("u_gralloc(sc-mapper): plane_layouts: plane %llu unusable (stride %llu "
                   "offset %llu)", (unsigned long long)p, (unsigned long long)stride,
                   (unsigned long long)offset);
         return -EINVAL;
      }

      /* a plane whose offset is 0 (other than the first) lives in another dma-buf */
      if (p > 0 && offset == 0)
         fd_index++;
      if (fd_index >= handle->numFds) {
         mesa_loge("u_gralloc(sc-mapper): plane_layouts: plane %llu wants fd %d, handle has %d",
                   (unsigned long long)p, fd_index, handle->numFds);
         return -EINVAL;
      }

      out->strides[p] = (int)stride;
      out->offsets[p] = (int)offset;
      out->fds[p] = handle->data[fd_index];
   }

   if (off != size) {
      mesa_loge("u_gralloc(sc-mapper): plane_layouts: parsed %zu of %zu payload bytes", off, size);
      return -EINVAL;
   }

   out->num_planes = (int)nplanes;
   return 0;
}

/* Whole PLANE_LAYOUTS blob (prefix + payload) -> layout. */
static int
decode_plane_layouts_blob(const uint8_t *buf, size_t size, buffer_handle_t handle,
                          struct u_gralloc_buffer_basic_info *out)
{
   const uint8_t *payload = NULL;
   size_t payload_len = 0;

   int ret = sc_parse_std_blob(buf, size, SC_METADATA_PLANE_LAYOUTS, &payload, &payload_len);
   if (ret != 0)
      return ret;

   return decode_plane_layouts_payload(payload, payload_len, handle, out);
}

/* Read PLANE_LAYOUTS and decode it. */
static int
decode_plane_layouts(struct mapper_sc *gr, buffer_handle_t handle,
                     struct u_gralloc_buffer_basic_info *out)
{
   uint8_t *buf = (uint8_t *)malloc(8192);
   if (buf == NULL)
      return -ENOMEM;

   const uint8_t *payload = NULL;
   size_t payload_len = 0, len = 0;
   int ret = sc_read_std(gr, handle, SC_METADATA_PLANE_LAYOUTS, "plane_layouts", buf, 8192,
                         &payload, &payload_len, &len);
   mesa_logi("u_gralloc(sc-mapper): plane_layouts blob %zu B, payload %zu B", len, payload_len);
   if (ret == 0)
      ret = decode_plane_layouts_payload(payload, payload_len, handle, out);
   free(buf);
   mesa_logi("u_gralloc(sc-mapper): plane_layouts decode -> %d (blob %zu bytes)", ret, len);
   return ret;
}

static void *
load_vendor_module(const char *name)
{
   /* Preferred: the platform's own vendor-HAL open path (the exported "sphal"
    * namespace).  libvndksupport is already in the process: libhardware.so --
    * a NEEDED dependency of the driver -- links it. */
   typedef void *(*load_sphal_t)(const char *, int);
   load_sphal_t sphal = (load_sphal_t)dlsym(RTLD_DEFAULT, "android_load_sphal_library");

   if (sphal == NULL) {
      void *vndk = dlopen("libvndksupport.so", RTLD_NOW);
      if (vndk != NULL)
         sphal = (load_sphal_t)dlsym(vndk, "android_load_sphal_library");
   }

   void *handle = NULL;

   if (sphal != NULL)
      handle = sphal(name, RTLD_NOW);
   if (handle == NULL)
      handle = dlopen(name, RTLD_NOW);
   if (handle == NULL) {
      char path[256];
      snprintf(path, sizeof(path), "/vendor/lib64/hw/%s", name);
      handle = dlopen(path, RTLD_NOW);
   }

   return handle;
}

/* Candidate module names: mapper.<token>.so for the tokens the device reports,
 * then mapper.default.so.  ro.board.platform is e.g. "xring_o3_asic", whose
 * first token is what this vendor named the module after (mapper.xring.so). */
static const char *
property_token(char *dst, size_t dst_size, const char *value)
{
   size_t n = 0;

   while (value[n] != '\0' && value[n] != '_' && value[n] != '.' && n + 1 < dst_size) {
      dst[n] = value[n];
      n++;
   }
   dst[n] = '\0';
   return n != 0 ? dst : NULL;
}

extern "C" struct u_gralloc *
u_gralloc_mapper_sc_create(void)
{
   static const char *props[] = { "ro.hardware.gralloc", "ro.board.platform", "ro.hardware" };
   char tried[6][160];
   unsigned ntried = 0;

   for (unsigned p = 0; p < ARRAY_SIZE(props); p++) {
      char value[PROP_VALUE_MAX] = { 0 };
      char token[64] = { 0 };
      char cand[2][160];

      if (__system_property_get(props[p], value) <= 0)
         continue;

      const char *names[2] = { NULL, NULL };
      if (property_token(token, sizeof(token), value) != NULL) {
         snprintf(cand[0], sizeof(cand[0]), "mapper.%s.so", token);
         names[0] = cand[0];
      }
      if (strcmp(value, token) != 0) {
         snprintf(cand[1], sizeof(cand[1]), "mapper.%s.so", value);
         names[1] = cand[1];
      }

      for (unsigned c = 0; c < 2; c++) {
         if (names[c] == NULL || ntried >= ARRAY_SIZE(tried))
            continue;
         snprintf(tried[ntried], sizeof(tried[0]), "%s", names[c]);
         ntried++;
      }
   }

   if (ntried < ARRAY_SIZE(tried)) {
      snprintf(tried[ntried], sizeof(tried[0]), "%s", "mapper.default.so");
      ntried++;
   }

   unsigned n_unique = 0;
   for (unsigned i = 0; i < ntried; i++) {
      bool dup = false;
      for (unsigned j = 0; j < n_unique; j++)
         if (strcmp(tried[i], tried[j]) == 0)
            dup = true;
      if (dup)
         continue;
      snprintf(tried[n_unique], sizeof(tried[0]), "%s", tried[i]);
      n_unique++;
   }

   for (unsigned i = 0; i < n_unique; i++) {
      void *handle = load_vendor_module(tried[i]);
      if (handle == NULL) {
         mesa_logi("u_gralloc(sc-mapper): module %s: %s", tried[i], dlerror());
         continue;
      }

      AIMapper_Error (*load)(AIMapper **) =
         (AIMapper_Error (*)(AIMapper **))dlsym(handle, "AIMapper_loadIMapper");
      if (load == NULL) {
         mesa_logi("u_gralloc(sc-mapper): module %s has no AIMapper_loadIMapper", tried[i]);
         continue;
      }

      AIMapper *mapper = NULL;
      AIMapper_Error err = load(&mapper);
      if (err != AIMAPPER_ERROR_NONE || mapper == NULL) {
         mesa_logi("u_gralloc(sc-mapper): module %s AIMapper_loadIMapper -> %d", tried[i],
                   (int)err);
         continue;
      }
      if (mapper->version != AIMAPPER_VERSION_5) {
         mesa_logi("u_gralloc(sc-mapper): module %s reports version %u, need v5", tried[i],
                   (unsigned)mapper->version);
         continue;
      }

      struct mapper_sc *gr = CALLOC_STRUCT(mapper_sc);
      if (gr == NULL)
         return NULL;

      gr->mapper = mapper;
      snprintf(gr->module_name, sizeof(gr->module_name), "%s", tried[i]);
      gr->base.ops.get_buffer_basic_info = mapper_sc_get_buffer_basic_info;
      gr->base.ops.get_buffer_color_info = mapper_sc_get_buffer_color_info;
      gr->base.ops.destroy = mapper_sc_destroy;

      mesa_logi("u_gralloc(sc-mapper): using %s (AIMapper v5)", gr->module_name);
      return &gr->base;
   }

   mesa_logi("u_gralloc(sc-mapper): no stable-C mapper module found");
   return NULL;
}
