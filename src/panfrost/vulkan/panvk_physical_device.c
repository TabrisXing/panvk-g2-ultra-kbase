/*
 * Copyright © 2021 Collabora Ltd.
 * Copyright © 2026 Google LLC
 * Copyright © 2026 Arm Ltd.
 *
 * Derived from tu_device.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include <dirent.h>
#include <execinfo.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <pthread.h>
#include <stdatomic.h>

#include "c11/threads.h"
#include "util/disk_cache.h"
#include "util/list.h"
#include "lib/kmod/kbase_kmod.h"
#include "util/os_time.h"
#include "util/timespec.h"
#include "util/os_misc.h"
#include "util/u_atomic.h"
#include "git_sha1.h"

#include "vk_android.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_device.h"
#include "vk_drm_syncobj.h"
#include "vk_enum_defines.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_util.h"

#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_image.h"
#include "panvk_instance.h"
#include "panvk_physical_device.h"
#include "panvk_wsi.h"

#include "pan_afbc.h"
#include "pan_compiler.h"
#include "pan_props.h"

#include "genxml/gen_macros.h"

#define PER_ARCH_FUNCS(_ver)                                                   \
   void panvk_v##_ver##_get_physical_device_extensions(                        \
      const struct panvk_physical_device *device,                              \
      const struct panvk_instance *instance,                                   \
      struct vk_device_extension_table *ext);                                  \
                                                                               \
   void panvk_v##_ver##_get_physical_device_features(                          \
      const struct panvk_instance *instance,                                   \
      const struct panvk_physical_device *device,                              \
      struct vk_features *features);                                           \
                                                                               \
   void panvk_v##_ver##_get_physical_device_properties(                        \
      const struct panvk_instance *instance,                                   \
      const struct panvk_physical_device *device,                              \
      struct vk_properties *properties);                                       \
                                                                               \
   VkResult panvk_v##_ver##_create_device(                                     \
      struct panvk_physical_device *physical_device,                           \
      const VkDeviceCreateInfo *pCreateInfo,                                   \
      const VkAllocationCallbacks *pAllocator, VkDevice *pDevice);             \
                                                                               \
   void panvk_v##_ver##_destroy_device(                                        \
      struct panvk_device *device, const VkAllocationCallbacks *pAllocator)

/* only v15 is built and dispatched to. */
PER_ARCH_FUNCS(15);

#ifdef HAVE_PAN_KMOD_KBASE
#define PANVK_KBASE_NODE "/dev/mali0"

/* kbase does not register a DRM device: there is no render node, no
 * drmGetVersion() and no driver name to compare against.  The node is
 * recognised by path here and validated by the backend's own version-check
 * ioctl.
 */
static bool
is_kbase_node(const char *path)
{
   return path && !strcmp(path, PANVK_KBASE_NODE);
}
#endif

static VkResult
create_kmod_dev(struct panvk_physical_device *device,
                const struct panvk_instance *instance, drmDevicePtr drm_device)
{
   const char *path = drm_device->nodes[DRM_NODE_RENDER];
   drmVersionPtr version;
   int fd;

   M403_DIAG_LOGE("DIAG kmod: create_kmod_dev ENTER path=%s", path);

   fd = open(path, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      M403_DIAG_LOGE("DIAG kmod: open(%s) FAILED errno=%d", path, errno);
      return panvk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER,
                          "failed to open device %s", path);
   }

   version = drmGetVersion(fd);
   if (!version) {
#ifdef HAVE_PAN_KMOD_KBASE
      if (is_kbase_node(path)) {
         device->is_kbase = true;
         if (PANVK_DEBUG(STARTUP))
            mesa_logi("Found kbase device '%s'.", path);
      } else
#endif
      {
         M403_DIAG_LOGE("DIAG kmod: drmGetVersion(%s) returned NULL and "
                        "the node is not a kbase node -- FAILED", path);
         close(fd);
         return panvk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER,
                             "failed to query kernel driver version for "
                             "device %s", path);
      }
   }

   if (version &&
       strcmp(version->name, "panfrost") && strcmp(version->name, "panthor")
#ifdef HAVE_PAN_KMOD_KBASE
       && !is_kbase_node(path)
#endif
   ) {
      M403_DIAG_LOGE("DIAG kmod: drm version name '%s' is neither "
                     "panfrost/panthor nor a kbase node -- FAILED",
                     version->name ? version->name : "(null)");
      drmFreeVersion(version);
      close(fd);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   if (version)
      drmFreeVersion(version);

   if (PANVK_DEBUG(STARTUP))
      mesa_logi("Found compatible device '%s'.", path);

   uint32_t flags = PAN_KMOD_DEV_FLAG_OWNS_FD;

   if (PANVK_DEBUG(NO_USER_MMAP_SYNC))
      flags |= PAN_KMOD_DEV_FLAG_MMAP_SYNC_THROUGH_KERNEL;

#ifdef HAVE_PAN_KMOD_KBASE
   if (is_kbase_node(path))
      device->is_kbase = true;
#endif

   device->kmod.dev = pan_kmod_dev_create(fd, flags, &instance->kmod.allocator);

   if (!device->kmod.dev) {
      M403_DIAG_LOGE("DIAG kmod: pan_kmod_dev_create FAILED for %s "
                     "(see the kbase_kmod_dev_create line just above)", path);
      close(fd);
      return panvk_errorf(instance, VK_ERROR_OUT_OF_HOST_MEMORY,
                          "cannot create device");
   }

   M403_DIAG_LOGE("DIAG kmod: create_kmod_dev OK path=%s", path);

   return VK_SUCCESS;
}

static VkResult
get_drm_device_ids(struct panvk_physical_device *device,
                   const struct panvk_instance *instance,
                   drmDevicePtr drm_device)
{
   struct stat st;

   if (stat(drm_device->nodes[DRM_NODE_RENDER], &st)) {
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                       "failed to query render node stat");
   }

   device->drm.render_rdev = st.st_rdev;

   if (drm_device->available_nodes & (1 << DRM_NODE_PRIMARY)) {
      if (stat(drm_device->nodes[DRM_NODE_PRIMARY], &st)) {
         return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                          "failed to query primary node stat");
      }

      device->drm.primary_rdev = st.st_rdev;
   }

   return VK_SUCCESS;
}

static void
init_shader_caches(struct panvk_physical_device *device,
                   const struct panvk_instance *instance)
{
   blake3_hasher blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);

   _mesa_blake3_update(&blake3_ctx, instance->driver_build_sha,
                     sizeof(instance->driver_build_sha));

   _mesa_blake3_update(&blake3_ctx, &device->kmod.dev->props.gpu_id,
                     sizeof(device->kmod.dev->props.gpu_id));

   unsigned char blake3[BLAKE3_KEY_LEN];
   _mesa_blake3_final(&blake3_ctx, blake3);

   STATIC_ASSERT(VK_UUID_SIZE <= BLAKE3_KEY_LEN);
   memcpy(device->cache_uuid, blake3, VK_UUID_SIZE);

#ifdef ENABLE_SHADER_CACHE
   const uint64_t gpu_id = device->kmod.dev->props.gpu_id;

   char renderer[25];
   ASSERTED int len =
      snprintf(renderer, sizeof(renderer), "panvk_0x%016" PRIx64, gpu_id);
   assert(len == sizeof(renderer) - 1);

   char timestamp[BLAKE3_HEX_LEN];
   _mesa_blake3_format(timestamp, instance->driver_build_sha);

   const uint64_t driver_flags = pan_get_compiler_flags(pan_arch(gpu_id));
   device->vk.disk_cache = disk_cache_create(renderer, timestamp, driver_flags);
#endif
}

static void
free_disk_cache(struct panvk_physical_device *device)
{
#ifdef ENABLE_SHADER_CACHE
   if (device->vk.disk_cache) {
      disk_cache_destroy(device->vk.disk_cache);
      device->vk.disk_cache = NULL;
   }
#else
   assert(device->vk.disk_cache == NULL);
#endif
}

static VkResult
get_core_mask(struct panvk_physical_device *device,
              const struct panvk_instance *instance, const char *option_name,
              uint64_t opt_mask, uint64_t *mask)
{
   uint64_t present = device->kmod.dev->props.shader_present;
   *mask = opt_mask & present;

   if (!*mask)
      return panvk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                          "None of the cores specified in %s are present. "
                          "Available shader cores are 0x%" PRIx64 ".\n",
                          option_name, present);

   return VK_SUCCESS;
}

static VkResult
get_core_masks(struct panvk_physical_device *device,
               const struct panvk_instance *instance)
{
   VkResult result;

   result = get_core_mask(device, instance, "pan_compute_core_mask",
                          instance->drirc.misc.compute_core_mask,
                          &device->compute_core_mask);
   if (result != VK_SUCCESS)
      return result;
   result = get_core_mask(device, instance, "pan_fragment_core_mask",
                          instance->drirc.misc.fragment_core_mask,
                          &device->fragment_core_mask);

   return result;
}

static VkResult
get_device_heaps(struct panvk_physical_device *device,
                 struct panvk_instance *instance)
{
   int host_coherent_not_cached_idx = -1;
   int host_cached_not_coherent_idx = -1;

   const uint64_t heap_size =
      os_get_gpu_heap_size(instance->drirc.misc.heap_memory_percent,
                           &instance->drirc.misc.heap_memory_percent);

   device->memory.heap_count = 1;
   device->memory.heaps[0] = (VkMemoryHeap){
      .size = heap_size,
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
   };

   device->memory.type_count = 0;

   /* We don't have VRAM, but we expose a device-local only type so we can
    * prevent imported dma-bufs that come from other drivers/subsystems from
    * being CPU-mapped.
    */
   device->memory.types[device->memory.type_count++] = (VkMemoryType) {
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      .heapIndex = 0,
   };

   if (device->kmod.dev->props.is_io_coherent) {
      assert(device->memory.type_count < ARRAY_SIZE(device->memory.types));
      /* If the device is coherent, we just have one memory type that's both
       * host-cached and host-coherent. */
      device->memory.types[device->memory.type_count++] = (VkMemoryType) {
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .heapIndex = 0,
      };
   }

   assert(device->memory.type_count < ARRAY_SIZE(device->memory.types));
   host_coherent_not_cached_idx = device->memory.type_count;
   device->memory.types[device->memory.type_count++] = (VkMemoryType){
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      .heapIndex = 0,
   };

   if (!PANVK_DEBUG(NO_WB_MMAP) &&
       (device->kmod.dev->props.supported_bo_flags & PAN_KMOD_BO_FLAG_WB_MMAP)) {
      assert(device->memory.type_count < ARRAY_SIZE(device->memory.types));
      host_cached_not_coherent_idx = device->memory.type_count;
      device->memory.types[device->memory.type_count++] = (VkMemoryType) {
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
         .heapIndex = 0,
      };
   }

   /* Ideally, we'd place HOST_CACHED first for perf reasons, but there's
    * so many broken CTS tests (missing or invalid flush/invalidate
    * calls), and so many added at each version that it gets impossible to
    * catch up. So, keep things ordered in a way that the first HOST_VISIBLE
    * type is also the one requiring no CPU cache maintenance if we're asked
    * to. The cached_before_coherent debug option is left to help investigate
    * cpu cache related perf issues.
    */
   if (PANVK_DEBUG(CACHED_BEFORE_COHERENT) &&
       host_cached_not_coherent_idx != -1 &&
       host_coherent_not_cached_idx != -1 &&
       host_coherent_not_cached_idx < host_cached_not_coherent_idx) {
      VkMemoryType host_cached_not_coherent_type =
         device->memory.types[host_cached_not_coherent_idx];

      device->memory.types[host_cached_not_coherent_idx] =
         device->memory.types[host_coherent_not_cached_idx];
      device->memory.types[host_coherent_not_cached_idx] =
         host_cached_not_coherent_type;
   }

   const uint64_t request_va =
      PANVK_DEBUG(NO_EXTENDED_VA_RANGE) ? 1ull << 32 : 1ull << 48;
   device->memory.max_supported_va =
      pan_clamp_to_usable_va_range(device->kmod.dev, request_va);

   return VK_SUCCESS;
}


/* ---------------------------------------------------------------------------
 * kbase sync type
 *
 * kbase exposes neither DRM sync objects (/dev/mali0 is not a DRM device) nor
 * sync_file, so both binary and timeline semantics are carried by a CSF 64-bit
 * sync object: 16 bytes of GPU-visible memory whose first word is the counter
 * (BASEP_EVENT64_VAL_OFFSET) that the command stream bumps with SYNC_ADD64 and
 * tests with SYNC_WAIT64.  A timeline is just that counter; a binary sync is
 * the same thing with only value 1 in use.
 *
 * CPU side, per probe/docs/kbase-submit-sync-design.md:
 * wait    poll(/dev/mali0) (which is how the firmware's notification wakes
 * us) then re-read the counter; bounded, and VK_TIMEOUT when the
 * deadline passes.  Never an unbounded spin.
 * signal  write the counter and nudge the firmware with
 * KBASE_IOCTL_CS_EVENT_SIGNAL so pending SYNC_WAIT64s re-evaluate.
 * reset   write the counter.
 * import/export are not possible on this backend (no fd carrier) and fail
 * loudly instead of pretending.
 * ------------------------------------------------------------------------- */

struct panvk_kbase_sync {
   struct vk_sync base;

   /* GPU-visible counter.  Allocated from the device pool so its GPU VA is
    * stable for as long as the sync exists.  Unused when the sync is bound to
    * an object that lives elsewhere (see external_host).
    */
   struct panvk_priv_mem mem;

   /* Set by panvk_kbase_sync_bind(): read this address instead of mem.  The
    * submit path's system-scope SYNC_ADD64 targets the backend's per-queue
    * object, so the vk_sync that observes completion has to look there.
    */
   void *external_host;

   /* W100: warn once if the CQS wait could not be registered. */
   bool cqs_warned;
};

struct panvk_kbase_sync_obj {
   uint64_t seqno;
   uint64_t error;
};

void
panvk_kbase_sync_bind(struct vk_sync *sync, void *host_addr)
{
   struct panvk_kbase_sync *ks =
      container_of(sync, struct panvk_kbase_sync, base);

   ks->external_host = host_addr;
}

static VkResult
panvk_kbase_sync_init(struct vk_device *device, struct vk_sync *sync,
                      uint64_t initial_value)
{
   struct panvk_device *dev = container_of(device, struct panvk_device, vk);
   struct panvk_kbase_sync *ks =
      container_of(sync, struct panvk_kbase_sync, base);
   struct panvk_pool_alloc_info alloc_info = {
      .size = sizeof(struct panvk_kbase_sync_obj),
      .alignment = 64,
   };

   if (ks->external_host) {
      /* Bound to a backend-owned object: nothing to allocate, and the
       * initial value belongs to whoever allocated it.
       */
      return VK_SUCCESS;
   }

   /* From the *uncached* device pool on purpose: on a non-coherent device
    * (this one reports COHERENCY_NONE) the kbase backend leaves
    * BASE_MEM_CACHED_CPU clear, and a cached CPU mapping would hide the GPU's
    * SYNC_ADD64 from us until an explicit MEM_SYNC.  A stale value here would
    * look exactly like "the fence never signals".
    */
   ks->mem = panvk_pool_alloc_mem(&dev->mempools.rw_nc, alloc_info);
   if (!panvk_priv_mem_check_alloc(ks->mem))
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   panvk_priv_mem_write(ks->mem, 0, struct panvk_kbase_sync_obj, obj) {
      *obj = (struct panvk_kbase_sync_obj){ .seqno = initial_value };
   }

   return VK_SUCCESS;
}

static void
panvk_kbase_sync_finish(UNUSED struct vk_device *device,
                        UNUSED struct vk_sync *sync)
{
   /* The allocation belongs to the device pool and goes away with it. */
}

static uint64_t
panvk_kbase_sync_value(const struct panvk_kbase_sync *ks)
{
   if (ks->external_host) {
      struct panvk_kbase_sync_obj obj;

      /* The backend's object is CPU write-combine mapped, so this reads what
       * the GPU wrote -- no invalidate needed (it is deliberately not a cached
       * CPU mapping).
       */
      memcpy(&obj, ks->external_host, sizeof(obj));
      return obj.seqno;
   }

   uint64_t value = 0;

   panvk_priv_mem_readback(ks->mem, 0, struct panvk_kbase_sync_obj, obj) {
      value = obj->seqno;
   }

   return value;
}

static VkResult
panvk_kbase_sync_get_value(struct vk_device *device, struct vk_sync *sync,
                           uint64_t *value)
{
   *value = panvk_kbase_sync_value(container_of(sync, struct panvk_kbase_sync, base));
   return VK_SUCCESS;
}

static VkResult
panvk_kbase_sync_reset(struct vk_device *device, struct vk_sync *sync)
{
   struct panvk_kbase_sync *ks =
      container_of(sync, struct panvk_kbase_sync, base);

   panvk_priv_mem_write(ks->mem, 0, struct panvk_kbase_sync_obj, obj) {
      *obj = (struct panvk_kbase_sync_obj){};
   }

   return VK_SUCCESS;
}

static VkResult
panvk_kbase_sync_signal(struct vk_device *device, struct vk_sync *sync,
                        uint64_t value)
{
   struct panvk_kbase_sync *ks =
      container_of(sync, struct panvk_kbase_sync, base);

   panvk_priv_mem_write(ks->mem, 0, struct panvk_kbase_sync_obj, obj) {
      obj->seqno = (sync->flags & VK_SYNC_IS_TIMELINE) ? value : 1;
   }

   /* Tell the firmware to re-evaluate the SYNC_WAIT64s that are parked on this
    * object.  This is the CPU->GPU direction of the event channel and the
    * whole of vkSignalSemaphore on this backend.
    */
   struct panvk_physical_device *pdev =
      to_panvk_physical_device(device->physical);
   int ret = pan_kmod_dev_cs_event_signal(pdev->kmod.dev);
   if (ret)
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "kbase: CS_EVENT_SIGNAL failed: %m");

   return VK_SUCCESS;
}

static VkResult
panvk_kbase_sync_signal_many(struct vk_device *device, uint32_t signal_count,
                             const struct vk_sync_signal *signals)
{
   for (uint32_t i = 0; i < signal_count; i++) {
      VkResult result =
         panvk_kbase_sync_signal(device, signals[i].sync, signals[i].signal_value);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}


/* The poll timeout for this iteration, in ns.  `ms_out` receives the integer
 * millisecond value for the ms arm and -1 for the us arm, which is what tells
 * the two poll() flavours apart. */
static uint64_t
panvk_kbase_slice_ns(uint64_t left_ns, unsigned slices, int *ms_out)
{
   const unsigned base_us = 100;
   const uint64_t cap_us = (uint64_t)100 * 1000ull;
   const uint64_t backoff = MIN2((uint64_t)base_us << MIN2(slices, 20u),
                                 cap_us);

   *ms_out = -1;
   return MIN2(left_ns, backoff * 1000ull);
}

/* W147 step 1: one poll, either flavour.  A us slice cannot be expressed as an
 * integer millisecond timeout, so the us arm uses ppoll(); the ms arm keeps
 * poll() so its syscall is unchanged. */
static int
panvk_kbase_poll_slice(struct pollfd *pfd, uint64_t ns, int ms)
{
   if (ms >= 0)
      return poll(pfd, 1, ms);

   struct timespec ts = {
      .tv_sec = (time_t)(ns / 1000000000ull),
      .tv_nsec = (long)(ns % 1000000000ull),
   };

   return ppoll(pfd, 1, &ts, NULL);
}

/* W154: the loop below reads either a vk_sync-backed object (ks != NULL) or a
 * bare seqno cell the decoupled submit keeps without any vk_sync on it. */
static inline uint64_t
panvk_kbase_wait_read(const struct panvk_kbase_sync *ks,
                      const volatile uint64_t *cell)
{
   return ks ? panvk_kbase_sync_value(ks) : *cell;
}

/* which subqueue's cell the next wait belongs to. Measurement only, and
 * -1 (unknown) unless kbase_progress_wait() set it. */
static int g_m309_subqueue = -1;

void
panvk_kbase_wait_set_subqueue(int idx)
{
   g_m309_subqueue = idx;
}

static VkResult
panvk_kbase_wait_target(struct vk_device *device, struct panvk_kbase_sync *ks,
                        const volatile uint64_t *cell, uint64_t target,
                        uint64_t abs_timeout_ns)
{
   struct panvk_physical_device *pdev =
      to_panvk_physical_device(device->physical);
         M412_WT_PROLOGUE(ks, cell, target);
   unsigned slices = 0, poll_wakeups = 0;
   const bool reset_on_event = true;
   if (target == 0)
      return VK_SUCCESS;


   /* W100: register the wait with the kernel before blocking.  Without this the
    * CSG SYNC_UPDATE interrupt has nothing of ours to wake and poll() only
    * returns on the slice timeout (W98: 50 ms slice -> 34.8 ms per submit).
    * SAME_VA makes the object's device address equal to its host address, so the
    * bound case can hand over external_host directly.
    */
   const uint64_t wait_obj =
      ks ? (ks->external_host ? (uint64_t)(uintptr_t)ks->external_host
                              : panvk_priv_mem_dev_addr(ks->mem))
         : (uint64_t)(uintptr_t)cell;
   const int cqs_ret =
      pan_kmod_kbase_cqs_wait_operation(pdev->kmod.dev, wait_obj, target);

   if (cqs_ret && ks && !ks->cqs_warned) {
      ks->cqs_warned = true;
      mesa_logw("panvk: kbase CQS_WAIT_OPERATION could not be registered for "
                "0x%" PRIx64 " >= %" PRIu64 "; falling back to slice polling",
                wait_obj, target);
   }

   while (panvk_kbase_wait_read(ks, cell) < target) {
      /* W165: a decoded CSF fatal means the GPU has stopped and this cell will
       * never advance.  Without this check an infinite caller timeout turns a
       * fault into a silent hang forever. */
      if (panvk_kbase_propagate_fault(device, "wait loop")) {
         panvk_kbase_lost_log(device, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                              "fault propagation: wait loop");
         return VK_ERROR_DEVICE_LOST;
      }

      if (os_time_get_absolute_timeout(0) >= abs_timeout_ns)
         return VK_TIMEOUT;

      /* this wait loop is where a KICK_ONE stall actually shows up (a
       * published-but-un-kicked CSI never writes its SYNC_ADD64, so the cell
       * below never reaches its target and the loop spins on the slice
       * timeout). Report a stuck CS_EXTRACT from here: diagnostic only --
       * the probe reads the user-io output page and logs, it cannot complete
       * this wait and it must not (the falsification arm has no fallback).
       * A no-op unless PANVK_KBASE_KICK_ONE=1.
       */
      pan_kmod_kbase_kick_one_probe(pdev->kmod.dev);

      /* the hybrid doorbell arm's safety net -- one KICK for a queue
       * that has been behind and motionless for 1 ms while this caller waits
       * (no-op unless PANVK_KBASE_DOORBELL=1).
       */
      pan_kmod_kbase_doorbell_rescue(pdev->kmod.dev);

      /* Block on the kbase fd for at most one slice, then loop and read the
       * counter again.  The value is re-read on every slice, so this wait does
       * NOT depend on the firmware's notification reaching us: if the GPU ran
       * the SYNC_ADD64, the fence completes within one slice regardless.
       * poll() returning POLLIN is the additional observation that tells us
       * whether the event channel woke us; it is not required for success.
       */
      struct pollfd pfd = { .fd = pdev->kmod.dev->fd, .events = POLLIN };
      const uint64_t now = os_time_get_absolute_timeout(0);
      const uint64_t left = abs_timeout_ns > now ? abs_timeout_ns - now : 0;
      int slice_ms;
      const uint64_t slice_ns = panvk_kbase_slice_ns(left, slices, &slice_ms);

      if (left == 0) {
         mesa_logw("panvk: kbase sync wait timed out after %u slice(s) "
                   "(%u poll wakeups); value is still %" PRIu64 " < %" PRIu64,
                   slices, poll_wakeups, panvk_kbase_wait_read(ks, cell), target);
         return VK_TIMEOUT;
      }

      int ret = panvk_kbase_poll_slice(&pfd, slice_ns, slice_ms);
      if (ret < 0 && errno != EINTR)
         return vk_errorf(device, VK_ERROR_UNKNOWN, "kbase: poll() failed: %m");

      slices++;
      if (ret > 0 && (pfd.revents & (POLLIN | POLLERR | POLLHUP)))
         poll_wakeups++;

      if (ret > 0 && (pfd.revents & POLLIN)) {
         if (reset_on_event)
            slices = 0;
         /* W66: drain through the backend's decoder, never with a raw read().
          * A raw read() consumes the notification WITHOUT decoding it, so the
          * group-error channel -- the only place faults reach userspace on
          * kbase -- silently loses events and a real fault turns into "just a
          * timeout" (W65 reported "27 crashes, 0 faults" because of this).
          */
         pan_kmod_dev_drain_notifications(pdev->kmod.dev);
         /* W165: the drain is where a fatal is decoded -- check right after. */
         if (panvk_kbase_propagate_fault(device, "after drain")) {
            panvk_kbase_lost_log(device, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                                 "fault propagation: after drain");
            return VK_ERROR_DEVICE_LOST;
         }
      }
   }

   /* the same instant for this *subqueue*, plus the five GPU timestamps
    * the wrapper itself wrote into the group sync object's free 4 KiB block
    * (see panvk_cs_builder_kbase_flush()). With the SPINPROBE arm the exit
    * instant IS the moment the cell reached its target (T3c of that subqueue);
    * in the polling arm it is when the loop noticed. Read here and not later
    * because the next submission of this subqueue overwrites the block.
    */
   /* the wrapper timestamps used to be read here, from a 64 B block
    * shared by every wrapper of a subqueue. The next wrapper overwrote it
    * before this read, and the label was the *wait target* rather than the
    * wrapper that had written the values -- so a wait whose target was already
    * complete (almost every slot-reuse wait) produced a later wrapper's
    * timestamps under this wait's name (PITFALLS 155, issues.md I-26).
    *
    * Nothing is read here any more: every wrapper owns an entry in the tracker
    * BO, and the 5 s line and the timeline dump take exactly the entry a record
    * names.
    */
   (void)pdev;

   /* Which of the two mechanisms actually completed the wait: this is the
    * observation that answers the "notification semantics" question.
    */
   /* (1c): per wait (several per frame) -> PANVK_KBASE_TRACE. */
   if (pan_kmod_trace()) {
      mesa_logi("panvk: kbase sync wait: reached %" PRIu64 " after %u slice(s), "
                "poll() woke us %u time(s) -> %s",
                target, slices, poll_wakeups,
                poll_wakeups ? "event channel" : "value re-read (no notification)");
   }
      M412_WT_WAKE(slices, poll_wakeups); /* 1e: counted here (appended to a line with no instruction) */

   return VK_SUCCESS;
}

bool
panvk_kbase_w173_quarantine_on(void)
{
   /* PANVK_KBASE_CMD_QUARANTINE (the W173 arm Q) is deleted; the
    * tolerance path is not part of the one behaviour. */
   return false;
}

/* The command-buffer registry the quarantine arm needs: one entry per in-flight
 * command buffer with the progress cells and targets its submission just wrote.
 * Only populated while PANVK_KBASE_CMD_QUARANTINE=1, so the default path does
 * not touch it at all. */
#define PANVK_W172_MAX_CB 128
#define PANVK_W172_TARGETS 3

struct panvk_w172_cb {
   const void *vk_cb;
   const void *pool;
   const volatile uint64_t *cell[PANVK_W172_TARGETS];
   uint64_t target[PANVK_W172_TARGETS];
   unsigned n;
   bool used;
};

static struct panvk_w172_cb g_w172[PANVK_W172_MAX_CB];

void
panvk_kbase_w172_note_submit(const void *vk_cb, const void *pool,
                             const volatile uint64_t *const *cells,
                             const uint64_t *targets, unsigned n)
{
   if (!panvk_kbase_w173_quarantine_on() || !vk_cb)
      return;

   struct panvk_w172_cb *e = NULL;

   for (unsigned i = 0; i < PANVK_W172_MAX_CB; i++) {
      if (g_w172[i].used && g_w172[i].vk_cb == vk_cb) {
         e = &g_w172[i];
         break;
      }
   }
   if (!e) {
      for (unsigned i = 0; i < PANVK_W172_MAX_CB; i++) {
         if (!g_w172[i].used) {
            e = &g_w172[i];
            break;
         }
      }
   }
   if (!e)
      return;

   memset(e, 0, sizeof(*e));
   e->used = true;
   e->vk_cb = vk_cb;
   e->pool = pool;
   e->n = n > PANVK_W172_TARGETS ? PANVK_W172_TARGETS : n;
   for (unsigned i = 0; i < e->n; i++) {
      e->cell[i] = cells ? cells[i] : NULL;
      e->target[i] = targets ? targets[i] : 0;
   }
}

/* Query the W172 registry for one command buffer.  Returns true when at least
 * one of its targets is still unreached, and fills `targets`/`cells` (either may
 * be NULL) plus the number of valid entries. */
bool
panvk_kbase_w172_pending_info(const void *vk_cb, uint64_t *targets,
                              const volatile uint64_t **cells, unsigned *n)
{
   struct panvk_w172_cb *e = NULL;
   bool pending = false;

   if (!vk_cb)
      return false;

   for (unsigned i = 0; i < PANVK_W172_MAX_CB; i++) {
      if (g_w172[i].used && g_w172[i].vk_cb == vk_cb) {
         e = &g_w172[i];
         break;
      }
   }
   if (!e)
      return false;

   for (unsigned i = 0; i < e->n; i++) {
      if (!e->cell[i] || !e->target[i])
         continue;
      if (*e->cell[i] < e->target[i])
         pending = true;
   }

   if (targets)
      for (unsigned i = 0; i < e->n; i++)
         targets[i] = e->target[i];
   if (cells)
      for (unsigned i = 0; i < e->n; i++)
         cells[i] = e->cell[i];
   if (n)
      *n = e->n;

   return pending;
}

static VkResult
panvk_kbase_sync_wait(struct vk_device *device, struct vk_sync *sync,
                      uint64_t wait_value, UNUSED enum vk_sync_wait_flags wait_flags,
                      uint64_t abs_timeout_ns)
{
   struct panvk_kbase_sync *ks =
      container_of(sync, struct panvk_kbase_sync, base);
   /* W96: a BINARY sync (VkFence, binary VkSemaphore) is signalled when its
    * object reaches 1, and the runtime passes wait_value == 0 for it (see
    * vk_common_GetFenceStatus() and vk_fence_wait(): both wait for value 0 with
    * VK_SYNC_WAIT_COMPLETE).  Treating "target 0" as already satisfied made
    * every fence read as signalled from creation on: dEQP-VK.synchronization.
    * basic.fence.one failed with "Created fence should be in unsignaled state",
    * and fence.multi/multi_waitall_false with "vkWaitForFences should return
    * VK_TIMEOUT" (all three with kicks=0, i.e. pure CPU-side semantics).
    * Timeline syncs keep the caller's value, where 0 is trivially satisfied.
    */
   const uint64_t target = (sync->flags & VK_SYNC_IS_TIMELINE) ? wait_value : 1;
   return panvk_kbase_wait_target(device, ks, NULL, target, abs_timeout_ns);
}

/* W154: the decoupled submit's progress objects are bare seqno cells (the
 * backend owns the BO, the GPU writes it, the CPU reads it).  Wait on one with
 * the same loop the vk_sync path uses. */
VkResult
panvk_kbase_wait_cell(struct vk_device *device, const volatile uint64_t *cell,
                      uint64_t target, uint64_t abs_timeout_ns,
                      const char *tag)
{
   return panvk_kbase_wait_target(device, NULL, cell, target, abs_timeout_ns);
}

struct panvk_kbase_wait_state {
   struct panvk_kbase_sync *ks;
   uint64_t target;
   bool done;
   unsigned done_slices;
   unsigned done_wakeups;
};

/* W110: one wait poll for a whole set of kbase sync objects.
 *
 * kbase's userspace notification is a context-level, coalesced flag: the
 * firmware's CSG sync-update path sets event_count to 1 and read() clears it.
 * Waiting on object 0, draining that one notification, and only then starting
 * to wait on object 1 loses a notification that covered both.  The fix is to
 * register every pending object before blocking, poll once, and re-read every
 * object after each drain before deciding whether another poll is needed.
 *
 * The first read below is deliberately before registration: it keeps already
 * satisfied waits out of the KCPU queue, which is pure CPU-side overhead and
 * does not change the protocol (registration still happens before blocking).
 */
static VkResult
panvk_kbase_sync_wait_many_combined(struct vk_device *device,
                                    uint32_t wait_count,
                                    const struct vk_sync_wait *waits,
                                    uint64_t abs_timeout_ns)
{
   struct panvk_physical_device *pdev =
      to_panvk_physical_device(device->physical);
   STACK_ARRAY(struct panvk_kbase_wait_state, states, wait_count);
   VkResult result = VK_SUCCESS;
   unsigned slices = 0, poll_wakeups = 0;
   bool all_done = false;
   const bool reset_on_event = true;

   for (uint32_t i = 0; i < wait_count; i++) {
      struct panvk_kbase_sync *ks =
         container_of(waits[i].sync, struct panvk_kbase_sync, base);
      const uint64_t target =
         (waits[i].sync->flags & VK_SYNC_IS_TIMELINE) ? waits[i].wait_value : 1;

      states[i] = (struct panvk_kbase_wait_state){
         .ks = ks,
         .target = target,
         .done = target == 0 || panvk_kbase_sync_value(ks) >= target,
         .done_slices = 0,
         .done_wakeups = 0,
      };
   }

   /* Register every object that was not already satisfied.  The KCPU queue
    * consumes these in order, so registering the whole set up front is what
    * makes the later completions visible as notifications too.
    */
   for (uint32_t i = 0; i < wait_count; i++) {
      if (states[i].done)
         continue;

      const uint64_t wait_obj =
         states[i].ks->external_host
            ? (uint64_t)(uintptr_t)states[i].ks->external_host
            : panvk_priv_mem_dev_addr(states[i].ks->mem);
      const int cqs_ret =
         pan_kmod_kbase_cqs_wait_operation(pdev->kmod.dev, wait_obj,
                                           states[i].target);

      if (cqs_ret && !states[i].ks->cqs_warned) {
         states[i].ks->cqs_warned = true;
         mesa_logw("panvk: kbase CQS_WAIT_OPERATION could not be registered "
                   "for 0x%" PRIx64 " >= %" PRIu64 "; falling back to slice "
                   "polling", wait_obj, states[i].target);
      }
   }

   while (true) {
      all_done = true;

      /* Re-read every object, not just the one that looked unfinished last
       * time: a single drain can cover several completions.
       */
      for (uint32_t i = 0; i < wait_count; i++) {
         if (states[i].done)
            continue;

         const uint64_t w147_val = panvk_kbase_sync_value(states[i].ks);
         if (w147_val >= states[i].target) {
            states[i].done = true;
            states[i].done_slices = slices;
            states[i].done_wakeups = poll_wakeups;
         } else {
            all_done = false;
         }
      }


      if (all_done) {
         break;
      }

      const uint64_t now = os_time_get_absolute_timeout(0);
      if (now >= abs_timeout_ns) {
         result = VK_TIMEOUT;
         break;
      }

      const uint64_t left = abs_timeout_ns - now;
      int slice_ms;
      const uint64_t slice_ns = panvk_kbase_slice_ns(left, slices, &slice_ms);

      struct pollfd pfd = {
         .fd = pdev->kmod.dev->fd,
         .events = POLLIN,
      };

      const int ret = panvk_kbase_poll_slice(&pfd, slice_ns, slice_ms);

      if (ret < 0 && errno != EINTR) {
         result = vk_errorf(device, VK_ERROR_UNKNOWN, "kbase: poll() failed: %m");
         break;
      }

      slices++;
      if (ret > 0 && (pfd.revents & (POLLIN | POLLERR | POLLHUP))) {
         poll_wakeups++;
         if (reset_on_event)
            slices = 0;
         if (pfd.revents & POLLIN) {
            pan_kmod_dev_drain_notifications(pdev->kmod.dev);
         }
      }
   }

   if (result == VK_SUCCESS && all_done) {
      /* (1c): the batch variant of the same per-wait line. */
      if (pan_kmod_trace()) {
         for (uint32_t i = 0; i < wait_count; i++) {
            mesa_logi("panvk: kbase sync wait: reached %" PRIu64 " after %u "
                      "slice(s), poll() woke us %u time(s) -> %s",
                      states[i].target, states[i].done_slices,
                      states[i].done_wakeups,
                      states[i].done_wakeups ? "event channel"
                                             : "value re-read (no notification)");
         }
      }
   } else if (result == VK_TIMEOUT) {
      for (uint32_t i = 0; i < wait_count; i++) {
         if (states[i].done)
            continue;
         mesa_logi("panvk: kbase sync wait: timeout at %" PRIu64 " after %u "
                   "slice(s), poll() woke us %u time(s)",
                   panvk_kbase_sync_value(states[i].ks), slices, poll_wakeups);
      }
   }

   STACK_ARRAY_FINISH(states);
   return result;
}

static VkResult
panvk_kbase_sync_wait_many(struct vk_device *device, uint32_t wait_count,
                           const struct vk_sync_wait *waits,
                           enum vk_sync_wait_flags wait_flags,
                           uint64_t abs_timeout_ns)
{
   if (wait_count == 0)
      return VK_SUCCESS;

   if (!(wait_flags & VK_SYNC_WAIT_ANY))
      return panvk_kbase_sync_wait_many_combined(device, wait_count, waits,
                                                 abs_timeout_ns);

   /* VK_SYNC_WAIT_ANY is not used by the submit path and is not part of this
    * fix; keep the previous per-object fallback for it.
    */
   for (uint32_t i = 0; i < wait_count; i++) {
      VkResult result =
         panvk_kbase_sync_wait(device, waits[i].sync, waits[i].wait_value,
                               wait_flags, abs_timeout_ns);
      if (result != VK_SUCCESS) {
         if (result == VK_TIMEOUT && wait_count > 1)
            continue;
         return result;
      }
      return VK_SUCCESS;
   }

   return VK_TIMEOUT;
}

static VkResult
panvk_kbase_sync_move(struct vk_device *device, struct vk_sync *dst,
                      struct vk_sync *src)
{
   struct panvk_kbase_sync *d = container_of(dst, struct panvk_kbase_sync, base);
   struct panvk_kbase_sync *s = container_of(src, struct panvk_kbase_sync, base);

   panvk_priv_mem_write(d->mem, 0, struct panvk_kbase_sync_obj, obj) {
      obj->seqno = panvk_kbase_sync_value(s);
   }

   panvk_priv_mem_write(s->mem, 0, struct panvk_kbase_sync_obj, obj) {
      obj->seqno = 0;
   }

   return VK_SUCCESS;
}

static VkResult
panvk_kbase_sync_import_opaque_fd(UNUSED struct vk_device *device,
                                  UNUSED struct vk_sync *sync, UNUSED int fd)
{
   /* There is no fd that carries a kbase sync object: the kbase KMD has no
    * sync_file and no drm syncobj.  WSI needs this (design §4) and it stays
    * unimplemented until there is a carrier.
    */
   mesa_loge("panvk: kbase vk_sync cannot be imported from an fd");
   return VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
}

static VkResult
panvk_kbase_sync_export_opaque_fd(UNUSED struct vk_device *device,
                                  UNUSED struct vk_sync *sync, UNUSED int *fd)
{
   mesa_loge("panvk: kbase vk_sync cannot be exported to an fd");
   return VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
}

static VkResult
panvk_kbase_sync_import_sync_file(UNUSED struct vk_device *device,
                                  UNUSED struct vk_sync *sync,
                                  UNUSED int sync_file)
{
   mesa_loge("panvk: kbase vk_sync cannot be imported from a sync_file");
   return VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
}

static VkResult
panvk_kbase_sync_export_sync_file(UNUSED struct vk_device *device,
                                  UNUSED struct vk_sync *sync,
                                  UNUSED int *sync_file)
{
   mesa_loge("panvk: kbase vk_sync cannot be exported as a sync_file");
   return VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
}

/* W102 arm T: the address the CQS wait must watch, for the caller that wants to
 * register the wait before the KICK (SAME_VA: host address == device address).
 */
uint64_t
panvk_kbase_sync_dev_addr(struct vk_sync *sync)
{
   struct panvk_kbase_sync *ks =
      container_of(sync, struct panvk_kbase_sync, base);

   return ks->external_host ? (uint64_t)(uintptr_t)ks->external_host
                            : panvk_priv_mem_dev_addr(ks->mem);
}

/* ---------------------------------------------------------------------------
 * W153: kbase_cpu_sync -- a sync whose completion is a set of per-subqueue
 * seqnos that the GPU will write, waited for on the CPU when the application
 * asks.  Adapted from funnymdzz/mesa's kbase backend (Mesa licensed,
 * W144-wait-compare/b-funnymdzz/panvk_physical_device.c), trimmed to this
 * tree's shapes.
 * ------------------------------------------------------------------------- */
bool
panvk_kbase_deferred_sync(void)
{
   /* PANVK_KBASE_DEFERRED_SYNC is deleted; the decoupled, non-blocking
    * submit/sync path is the only behaviour.
    *
    * W153-W176 made it the default after the correctness gate went green:
    * - vk_sync_init timeline plumbing fixed (W154),
    * - the fence-semantics defect closed (W176: a binary sync's RESET state is
    * "unsignalled", not an error; see kbase_cpu_sync_wait_one),
    * - the headless screenshot readback moved inside the frame
    * (PPSSPP W176: 61/61 screenshot passes, 0 fault/hang, judge same=61
    * diff=0, sync30 mismatch 0, vkmark >= W160).
    */
   return true;
}

enum kbase_cpu_sync_state {
   KBASE_CPU_SYNC_RESET,
   KBASE_CPU_SYNC_PENDING,
   KBASE_CPU_SYNC_WAITING,
   KBASE_CPU_SYNC_SIGNALED,
   KBASE_CPU_SYNC_FAILED,
};

struct kbase_cpu_sync {
   struct vk_sync sync;

   /* W165: link in the live-sync list used to fail every waiter on a fatal. */
   struct list_head w165_link;
   mtx_t mutex;
   cnd_t cond;
   enum kbase_cpu_sync_state state;
   VkResult result;
   void *pending_data;
   panvk_kbase_sync_wait_func pending_wait;
   /* per-arch export of the pending (cell, target) pairs (see
    * panvk_kbase_export_func). NULL means "no export available" -- the release
    * fast path then falls back to the CPU wait. */
   panvk_kbase_export_func pending_export;
   uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT];

};

/* (p) step 2a: one reporting point for every DEVICE_LOST path.
 *
 * B.178: the real-device loss at ~68 s left no driver-side message at all, so
 * at least one path returns DEVICE_LOST silently. vk_queue_set_lost() and
 * vk_device_set_lost() only *record* the reason; a loss that is never followed
 * by (a) another submit on the same queue or (b) a fault decode prints nothing.
 * Every lost-marking site therefore calls this first.
 *
 * Error paths only (a loss happens at most a handful of times per process), so
 * the hot path is untouched; the cap keeps a pathological run readable.
 */
static uint64_t g_lost_log_count;

/* The external files directory of the process that loaded us: the diagnostic
 * build is shipped into whichever Eden variant a round uses, so argv[0] from
 * /proc/self/cmdline names the running package.  Fall back to the base package
 * when it is not a package name (the container's own probes). */
static void
m403_external_files_dir(char *out, size_t out_sz)
{
   char cmdline[256] = "";
   FILE *cf = fopen("/proc/self/cmdline", "rb");

   if (cf) {
      size_t n = fread(cmdline, 1, sizeof(cmdline) - 1, cf);

      fclose(cf);
      cmdline[n] = 0;
   }

   if (cmdline[0] && strchr(cmdline, '.') && !strchr(cmdline, ':') &&
       !strchr(cmdline, '/'))
      snprintf(out, out_sz, "/sdcard/Android/data/%s/files", cmdline);
   else
      snprintf(out, out_sz, "/sdcard/Android/data/dev.eden.eden_emulator/files");
}

/* (p2, real-device insurance): the same line also goes to a file we can
 * read over adb. The container's logcat polling missed every MESA line of the
 * first real-device diagnostic run, and Eden rotates its own log at every
 * start, so a file in Eden's external files dir (which it may write and we may
 * read) is the only dependable channel. Override with PANVK_M403_FILE.
 * Diagnostics only, so one fopen/fclose per line is fine.
 */
void
panvk_m403_file_log(const char *fmt, ...)
{
#ifndef PANVK_KBASE_DIAG
   /* Release build: the lost logger still calls this, but nothing is written. */
   (void)fmt;
   return;
#else
   static char path[400];
   va_list ap;
   FILE *f;

   if (!path[0]) {
      char ext[400];

      /* PANVK_M403_FILE is deleted; the DIAG build's file channel writes
       * to the running Eden's files directory (the only one readable from the
       * device shell), so the package comes from this process's argv[0]. */
      m403_external_files_dir(ext, sizeof(ext));
      snprintf(path, sizeof(path), "%s/m403-diag.log", ext);
   }
   f = fopen(path, "a");
   if (!f)
      return;
   va_start(ap, fmt);
   vfprintf(f, fmt, ap);
   va_end(ap);
   fputc('\n', f);
   fclose(f);
#endif
}

/* (p2b): proof of load. Eden silently falls back to the system driver
 * when the custom library cannot be opened, and everything downstream then looks
 * like "the game just crashed". This constructor fires the instant the.so is
 * dlopen()ed, so one line in logcat (and in the file) answers "was our driver
 * even loaded?" without waiting for a device to appear. */
#ifdef PANVK_KBASE_DIAG
__attribute__((constructor)) static void
panvk_m403_load_notice(void)
{
   const char *build = "diag2b (constructor)";
   mesa_loge("DIAG: libvulkan_panfrost.so loaded: %s pid=%ld", build,
             (long)getpid());
   panvk_m403_file_log("DIAG: libvulkan_panfrost.so loaded: %s pid=%ld",
                       build, (long)getpid());
}
#endif

#define M403_LOST_LOGE(...)                                                    \
   do {                                                                       \
      mesa_loge(__VA_ARGS__);                                                 \
      panvk_m403_file_log(__VA_ARGS__);                                       \
   } while (0)

void
panvk_kbase_lost_log(struct vk_device *vk_dev, const char *file, int line,
                     VkResult result, const char *fmt, ...)
{
   if (g_lost_log_count >= 64)
      return;
   g_lost_log_count++;

   const char *base = file ? strrchr(file, '/') : NULL;
   base = base ? base + 1 : (file ? file : "?");

   char msg[512];
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(msg, sizeof(msg), fmt, ap);
   va_end(ap);

   M403_LOST_LOGE("LOST: %s [%s:%d] result=%d tid=%ld", msg, base, line,
             (int)result, (long)syscall(SYS_gettid));

   if (vk_dev == NULL || vk_dev->physical == NULL) {
      M403_LOST_LOGE("LOST FAULT: no device handle at this site");
      return;
   }

   struct panvk_physical_device *pdev =
      to_panvk_physical_device(vk_dev->physical);

   if (pan_kmod_kbase_csf_fault_seen(pdev->kmod.dev)) {
      uint32_t type = 0, qidx = 0, status = 0;
      uint64_t sideband = 0;
      const uint64_t t_fault = pan_kmod_kbase_csf_fault_time(pdev->kmod.dev);
      const uint64_t now = os_time_get_nano();
      pan_kmod_kbase_csf_fault_info(pdev->kmod.dev, &type, &qidx, &status,
                                    &sideband);
      M403_LOST_LOGE("LOST FAULT: decoded type=%u csi=%u status=0x%08x "
                "sideband=0x%016" PRIx64 " %" PRIu64 " us ago",
                type, qidx, status, sideband,
                t_fault ? (now - t_fault) / 1000 : 0);
   } else {
      M403_LOST_LOGE("LOST FAULT: none decoded (fault_seen=0)");
   }

   M403_LOST_LOGE("LOST DEVICE: lost=%d, %u lost-report(s) so far",
             (int)vk_device_is_lost(vk_dev), (unsigned)g_lost_log_count);
}

/* W165: the CSF fault recorded by the backend (a decoded group error) must end
 * every wait, not just the one that happened to be looking.  Called from every
 * wait loop iteration; returns true when the queue/device is gone.
 *
 * The first caller reports the fault and fails every live kbase_cpu_sync
 * (state FAILED + result = VK_ERROR_DEVICE_LOST + broadcast), so waiters on
 * other threads unblock as well.
 */
static void panvk_kbase_fail_all_syncs(VkResult result);

bool
panvk_kbase_propagate_fault(struct vk_device *device, const char *where)
{
   struct panvk_physical_device *pdev =
      to_panvk_physical_device(device->physical);

   if (!pan_kmod_kbase_csf_fault_seen(pdev->kmod.dev))
      return false;

   static uint64_t reported;
   /* (p): report the *call site* of every propagation, not just the
    * first one -- the first site is not necessarily where the loss surfaces.
    * panvk_kbase_lost_log() has its own per-process cap. */
   panvk_kbase_lost_log(device, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                        "CSF fault propagated (%s)", where);

   if (!reported) {
      reported = 1;
      /* Fail every live sync first: waiters on other threads must unblock. */
      panvk_kbase_fail_all_syncs(VK_ERROR_DEVICE_LOST);

      uint32_t type = 0, qidx = 0, status = 0;
      uint64_t sideband = 0;
      const uint64_t t_fault = pan_kmod_kbase_csf_fault_time(pdev->kmod.dev);
      const uint64_t now = os_time_get_nano();

      pan_kmod_kbase_csf_fault_info(pdev->kmod.dev, &type, &qidx, &status,
                                    &sideband);
      mesa_loge("W165 FAULT PROPAGATED: %s -> VK_ERROR_DEVICE_LOST %" PRIu64
                " us after the fault was decoded (type=%u csi=%u status=0x%08x"
                " sideband=0x%016" PRIx64 ", tid=%ld)",
                where, (now - t_fault) / 1000, type, qidx, status, sideband,
                (long)syscall(SYS_gettid));
   }
   return true;
}

/* W165: every live kbase_cpu_sync, so a decoded fatal can fail all of them.
 * Registered at init, unregistered at finish; the lock is only ever taken from
 * a context that holds no sync lock. */
static struct {
   bool inited;
   mtx_t lock;
   struct list_head syncs;
   unsigned count;
} g_sync_reg;

#ifdef PANVK_KBASE_DIAG
/* (p) step 2b: the resource logger (kbase_kmod.c) needs the number of
 * live kbase_cpu_sync objects. Diagnostic builds only. */
unsigned
panvk_kbase_diag_sync_count(void)
{
   return __atomic_load_n(&g_sync_reg.count, __ATOMIC_RELAXED);
}

/* diagnostics, all non-per-arch on purpose (a panvk_vX_* file is compiled
 * once per arch and linked together, so a plain global there collides). */
static unsigned g_m408_pushset_live;
static const char *(*g_m408_queue_printer)(void);

unsigned
panvk_kbase_diag_pushset_count(void)
{
   return __atomic_load_n(&g_m408_pushset_live, __ATOMIC_RELAXED);
}

void
panvk_kbase_diag_pushset_add(int delta)
{
   if (delta > 0)
      __atomic_add_fetch(&g_m408_pushset_live, (unsigned)delta, __ATOMIC_RELAXED);
   else
      __atomic_sub_fetch(&g_m408_pushset_live, (unsigned)-delta, __ATOMIC_RELAXED);
}

/* how often cmd_get_push_desc_set() had to abandon the pool list and
 * allocate a fresh push set. Non-zero means push sets are NOT being recycled,
 * which is a behaviour change (range bug did exactly that on bionic). */
static unsigned g_m408_pushset_steal;

unsigned
panvk_kbase_diag_pushset_steal_count(void)
{
   return __atomic_load_n(&g_m408_pushset_steal, __ATOMIC_RELAXED);
}

void
panvk_kbase_diag_pushset_steal_inc(void)
{
   __atomic_add_fetch(&g_m408_pushset_steal, 1, __ATOMIC_RELAXED);
}

/* the largest push descriptor layout, in *hardware* slots, that this
 * process has pushed, and how many push descriptor layouts were created whose
 * hardware slot count exceeds the old fixed capacity (MAX_PUSH_DESCS = 32).
 * Non-zero push_overflow_layouts is the direct proof that the process reached
 * the storage-overflow path. */
static unsigned g_m409_pushset_max_slots;
static unsigned g_m409_push_overflow_layouts;

unsigned
panvk_kbase_diag_pushset_max_slots(void)
{
   return __atomic_load_n(&g_m409_pushset_max_slots, __ATOMIC_RELAXED);
}

void
panvk_kbase_diag_pushset_note_slots(unsigned slots)
{
   unsigned cur = __atomic_load_n(&g_m409_pushset_max_slots, __ATOMIC_RELAXED);

   while (slots > cur &&
          !__atomic_compare_exchange_n(&g_m409_pushset_max_slots, &cur, slots,
                                       false, __ATOMIC_RELAXED,
                                       __ATOMIC_RELAXED))
      ;
}

/* TLS attribution. Every TLS BO is sized
 * next_pow2(ALIGN(tls.size,16)) * max_tls_instance_per_core * core_id_range, so
 * the two numbers worth reporting are the largest single BO and the largest
 * per-thread spill that produced it. */
static unsigned g_m410_tls_bo_max;
static unsigned g_m410_tls_per_thread_max;

unsigned
panvk_kbase_diag_tls_bo_max(void)
{
   return __atomic_load_n(&g_m410_tls_bo_max, __ATOMIC_RELAXED);
}

unsigned
panvk_kbase_diag_tls_per_thread(void)
{
   return __atomic_load_n(&g_m410_tls_per_thread_max, __ATOMIC_RELAXED);
}

void
panvk_kbase_diag_tls_note(unsigned bo_size, unsigned per_thread)
{
   unsigned cur;

   cur = __atomic_load_n(&g_m410_tls_bo_max, __ATOMIC_RELAXED);
   while (bo_size > cur &&
          !__atomic_compare_exchange_n(&g_m410_tls_bo_max, &cur, bo_size, false,
                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      ;
   cur = __atomic_load_n(&g_m410_tls_per_thread_max, __ATOMIC_RELAXED);
   while (per_thread > cur &&
          !__atomic_compare_exchange_n(&g_m410_tls_per_thread_max, &cur,
                                       per_thread, false, __ATOMIC_RELAXED,
                                       __ATOMIC_RELAXED))
      ;
}

unsigned
panvk_kbase_diag_push_overflow_layouts(void)
{
   return __atomic_load_n(&g_m409_push_overflow_layouts, __ATOMIC_RELAXED);
}

void
panvk_kbase_diag_push_overflow_layout_inc(void)
{
   __atomic_add_fetch(&g_m409_push_overflow_layouts, 1, __ATOMIC_RELAXED);
}

void
panvk_kbase_diag_set_queue_printer(const char *(*fn)(void))
{
   g_m408_queue_printer = fn;
}


#ifdef PANVK_KBASE_DIAG
/* ======================================================================
 * step 3 (FPS triage): per-second submit-side rates and a GPU busy
 * ratio built from the wrapper's own GPU timestamps.
 *
 * The wrapper writes five SYSTEM_TIMESTAMPs (tw0 entry, tw1 prologue
 * flush, ta CALL returned, tb drain done, tc completion written). We only
 * need the first and the last: a wrapper occupies the GPU from tw0 to tc.
 * Merging those intervals into their UNION over the tick gives the time the
 * GPU was actually executing wrappers -- the same first-to-last span would
 * instead include the queueing gaps between them, which is exactly the
 * mistake the task calls out.
 *
 * The timestamps are emitted unconditionally in DIAG builds (the device run
 * cannot set PANVK_KBASE_TIMING through Eden), which costs ~10 CS
 * instructions per wrapper.
 * ====================================================================== */
/* Resolution of the busy-union measurement, in milliseconds.  An exact merge
 * of every wrapper's [tw0,tc] interval needs one entry per *disjoint* window
 * and this workload produces thousands per tick (the union is a comb of ~0.1 ms
 * busy runs), so the union is measured on a 1 ms grid instead: a bitmap of
 * M411_BITMAP_MS bits anchored at the tick's first interval.  The error per
 * busy run is < 1 ms, which is irrelevant for "CPU bound or GPU bound". */
#define M411_BITMAP_MS 8192

/* images released through the Android WSI (panvk_QueueSignalRelease
 * ImageANDROID), counted whether or not the timeline window is open. */
static uint64_t g_m423b_present;

void
panvk_kbase_diag_present_inc(void)
{
   __atomic_add_fetch(&g_m423b_present, 1, __ATOMIC_RELAXED);
}

static pthread_mutex_t g_m411_lock = PTHREAD_MUTEX_INITIALIZER;
static uint8_t g_m411_bm[M411_BITMAP_MS / 8];
static bool g_m411_bm_set;
static uint64_t g_m411_bm_anchor_ns;
static uint64_t g_m411_bm_marks, g_m411_bm_out;
static uint64_t g_m411_wrappers, g_m411_flush2;
static uint64_t g_m411_slot_waits, g_m411_slot_ns;
static uint64_t g_m411_last_ns, g_m411_last_submits, g_m411_last_wrappers;
static uint64_t g_m411_last_present;
static uint64_t g_m411_last_flush2, g_m411_last_slot_waits, g_m411_last_slot_ns;

bool
panvk_kbase_diag_busy_on(void)
{
   return true;
}

void
panvk_kbase_diag_busy_add(uint64_t t0, uint64_t t1)
{
   if (t1 <= t0)
      return;

   pthread_mutex_lock(&g_m411_lock);

   if (!g_m411_bm_set) {
      g_m411_bm_anchor_ns = t0;
      g_m411_bm_set = true;
   }

   const uint64_t off_ms = (t0 - g_m411_bm_anchor_ns) / 1000000ull;
   const uint64_t end_ms = (t1 - g_m411_bm_anchor_ns) / 1000000ull;

   for (uint64_t ms = off_ms; ms <= end_ms && ms < M411_BITMAP_MS; ms++) {
      const unsigned byte = (unsigned)(ms >> 3);
      const uint8_t bit = (uint8_t)(1u << (ms & 7));

      if (!(g_m411_bm[byte] & bit)) {
         g_m411_bm[byte] |= bit;
         g_m411_bm_marks++;
      }
   }
   if (end_ms >= M411_BITMAP_MS)
      g_m411_bm_out++;

   pthread_mutex_unlock(&g_m411_lock);
}

void
panvk_kbase_diag_wrapper_add(void)
{
   pthread_mutex_lock(&g_m411_lock);
   g_m411_wrappers++;
   pthread_mutex_unlock(&g_m411_lock);
}

void
panvk_kbase_diag_flush2_add(void)
{
   pthread_mutex_lock(&g_m411_lock);
   g_m411_flush2++;
   pthread_mutex_unlock(&g_m411_lock);
}

void
panvk_kbase_diag_slot_wait_add(uint64_t waits, uint64_t ns)
{
   pthread_mutex_lock(&g_m411_lock);
   g_m411_slot_waits += waits;
   g_m411_slot_ns += ns;
   pthread_mutex_unlock(&g_m411_lock);
}




void
panvk_kbase_diag_rates_line(char *buf, size_t len, uint64_t submits_now)
{
   const uint64_t now = os_time_get_nano();
   double win_s;

   pthread_mutex_lock(&g_m411_lock);
   win_s = g_m411_last_ns ? (double)(now - g_m411_last_ns) / 1e9 : 0.0;

   const uint64_t d_submits = submits_now - g_m411_last_submits;
   const uint64_t d_wrappers = g_m411_wrappers - g_m411_last_wrappers;
   const uint64_t d_flush2 = g_m411_flush2 - g_m411_last_flush2;
   const uint64_t d_slot_n = g_m411_slot_waits - g_m411_last_slot_waits;
   const uint64_t d_slot_ns = g_m411_slot_ns - g_m411_last_slot_ns;
   const uint64_t present_now = __atomic_load_n(&g_m423b_present, __ATOMIC_RELAXED);
   const uint64_t d_present = present_now - g_m411_last_present;

   g_m411_last_present = present_now;
   g_m411_last_ns = now;
   g_m411_last_submits = submits_now;
   g_m411_last_wrappers = g_m411_wrappers;
   g_m411_last_flush2 = g_m411_flush2;
   g_m411_last_slot_waits = g_m411_slot_waits;
   g_m411_last_slot_ns = g_m411_slot_ns;
   pthread_mutex_unlock(&g_m411_lock);

   /* The counters are process-global but the 5 s thread prints once per kmod
    * device, so the second device sees a window of a few milliseconds and would
    * report absurd rates (saw gpu_busy=267855%). A window shorter than a
    * second is therefore "not a tick": report it and leave the accumulators
    * alone so the real tick still sees everything. */
   if (win_s < 1.0) {
      snprintf(buf, len, "skipped (window %.0f ms < 1 s)", win_s * 1000.0);
      pthread_mutex_lock(&g_m411_lock);
      g_m411_last_submits = submits_now;
      pthread_mutex_unlock(&g_m411_lock);
      return;
   }

   const double win_ms = win_s * 1000.0;

   /* `gpu_busy` comes from the per-wrapper tracker -- the union of
    * every tracked wrapper's [tw0, tc] in this tick, plus how many wrappers the
    * tick had and how many of them had timestamps. The old number was built
    * from the sampled reads and was therefore a lower bound (B.261/B.418). */
   char busy[220];

   panvk_m421_track_line(busy, sizeof(busy), win_ms);

   snprintf(buf, len,
            "win_ms=%.0f submits=%.1f/s wrappers=%.1f/s flush2=%.1f/s "
            "slot_wait=%.2fms/s slot_n=%" PRIu64 " present=%.1f/s %s "
            "other_dev_iv=%" PRIu64,
            win_ms, (double)d_submits / win_s, (double)d_wrappers / win_s,
            (double)d_flush2 / win_s, (double)d_slot_ns / 1e6 / win_s,
            d_slot_n, (double)d_present / win_s, busy, M412_OTHER_IV());
}
#endif /* PANVK_KBASE_DIAG */

const char *
panvk_kbase_diag_queues_line(void)
{
   return g_m408_queue_printer ? g_m408_queue_printer() : "live=0";
}

/* Validate a push-set list -- the pool head and every node -- before it is
 * walked or spliced.  The real-device tombstone died in list_del() on a push set
 * whose `prev` was garbage, so anything touching these lists checks first and
 * reports instead of writing through the bad pointer. */
/* Range window for a plausible host pointer. The first build used
 * 0x100000..0x8000000000 -- i.e. the CONTAINER's ~39-bit ceiling -- and on the
 * real device that flags every honest bionic pointer: Android's allocator hands
 * out tagged addresses around 0xb4007... (3.2e15), so `next == prev == head`
 * (a perfectly empty list) was reported as HEAD-CORRUPT 800+ times in the first
 * minute. Use the real 64-bit user ceiling (2^48) instead, and above all let
 * the report say WHICH sub-check failed, so a range false positive can never
 * again masquerade as corruption.
 *
 * The link-consistency test (node->next->prev == node) is the one that actually
 * catches a bad `prev`, which is what the real-device tombstone died on; the
 * range test is only a cheap pre-filter for the dereference.
 */
#define M408_PTR_LO ((uintptr_t)0x1000)
#define M408_PTR_HI ((uintptr_t)1 << 48)
/* Android/arm64 bionic hands out TOP-BYTE-TAGGED pointers (0xb4000076b5b805e0),
 * which are numerically far above 2^48 -- the second time this bit us (
 * used 0x8000000000, first used 2^48; both flagged every honest pointer).
 * Strip the tag byte before the range test. */
#define M408_UNTAG(p) ((uintptr_t)(p) & (uintptr_t)0x00FFFFFFFFFFFFFFull)
#define M408_PTR_OK(p)                                                         \
   (M408_UNTAG(p) >= M408_PTR_LO && M408_UNTAG(p) < M408_PTR_HI &&             \
    ((uintptr_t)(p) & 7) == 0)
#define M408_PUSHSET_REPORT_MAX 32

void
panvk_kbase_diag_check_pushset_list(const struct list_head *head,
                                    const char *where)
{
   static unsigned reports;

   if (!head)
      return;

   const uintptr_t hn = (uintptr_t)head->next;
   const uintptr_t hp = (uintptr_t)head->prev;
   const bool range_ok = M408_PTR_OK(hn) && M408_PTR_OK(hp);
   const bool head_self =
      range_ok && head->next->prev == head && head->prev->next == head;

   if (!range_ok || !head_self) {
      if (__atomic_add_fetch(&reports, 1, __ATOMIC_RELAXED) <=
          M408_PUSHSET_REPORT_MAX)
         M403_DIAG_LOGE("PUSHSET HEAD-CORRUPT at %s head=%p next=%p "
                        "prev=%p range_ok=%d head_self=%d",
                        where, (const void *)head, (const void *)hn,
                        (const void *)hp, (int)range_ok, (int)head_self);
      return;
   }

   unsigned n = 0;
   for (const struct list_head *it = head->next; it != head && n < 4096;
        it = it->next, n++) {
      const uintptr_t cur = (uintptr_t)it;
      const uintptr_t nx = (uintptr_t)it->next;
      const uintptr_t pv = (uintptr_t)it->prev;
      const bool ok = M408_PTR_OK(cur) && M408_PTR_OK(nx) && M408_PTR_OK(pv) &&
                      it->next->prev == it && it->prev->next == it;

      if (!ok) {
         if (__atomic_add_fetch(&reports, 1, __ATOMIC_RELAXED) <=
             M408_PUSHSET_REPORT_MAX)
            M403_DIAG_LOGE("PUSHSET NODE-CORRUPT at %s node#%u node=%p "
                           "next=%p prev=%p range_ok=%d next_prev_ok=%d "
                           "prev_next_ok=%d",
                           where, n, (const void *)it, (const void *)nx,
                           (const void *)pv,
                           (int)(M408_PTR_OK(cur) && M408_PTR_OK(nx) &&
                                 M408_PTR_OK(pv)),
                           (int)(M408_PTR_OK(nx) && it->next->prev == it),
                           (int)(M408_PTR_OK(pv) && it->prev->next == it));
         return;
      }
   }
}
#endif

static void
w165_sync_register(struct kbase_cpu_sync *ks)
{
   if (!g_sync_reg.inited) {
      if (mtx_init(&g_sync_reg.lock, mtx_plain) != thrd_success)
         return;
      list_inithead(&g_sync_reg.syncs);
      g_sync_reg.inited = true;
   }
   mtx_lock(&g_sync_reg.lock);
   list_addtail(&ks->w165_link, &g_sync_reg.syncs);
   g_sync_reg.count++;
   mtx_unlock(&g_sync_reg.lock);
}

static void
w165_sync_unregister(struct kbase_cpu_sync *ks)
{
   if (!g_sync_reg.inited)
      return;
   mtx_lock(&g_sync_reg.lock);
   list_del(&ks->w165_link);
   if (g_sync_reg.count)
      g_sync_reg.count--;
   mtx_unlock(&g_sync_reg.lock);
}

static void
panvk_kbase_fail_all_syncs(VkResult result)
{
   if (!g_sync_reg.inited)
      return;
   mtx_lock(&g_sync_reg.lock);
   list_for_each_entry(struct kbase_cpu_sync, ks, &g_sync_reg.syncs, w165_link) {
      mtx_lock(&ks->mutex);
      if (ks->state == KBASE_CPU_SYNC_PENDING ||
          ks->state == KBASE_CPU_SYNC_WAITING) {
         ks->state = KBASE_CPU_SYNC_FAILED;
         ks->result = result;
      }
      cnd_broadcast(&ks->cond);
      mtx_unlock(&ks->mutex);
   }
   mtx_unlock(&g_sync_reg.lock);
}

static VkResult
kbase_cpu_sync_init(struct vk_device *device, struct vk_sync *sync,
                    uint64_t initial_value)
{
   struct kbase_cpu_sync *ks = container_of(sync, struct kbase_cpu_sync, sync);

   if (mtx_init(&ks->mutex, mtx_plain) != thrd_success)
      return vk_errorf(device, VK_ERROR_UNKNOWN, "mtx_init failed");
   if (cnd_init(&ks->cond) != thrd_success) {
      mtx_destroy(&ks->mutex);
      return vk_errorf(device, VK_ERROR_UNKNOWN, "cnd_init failed");
   }
   ks->state = initial_value ? KBASE_CPU_SYNC_SIGNALED : KBASE_CPU_SYNC_RESET;
   ks->result = VK_SUCCESS;
   ks->pending_data = NULL;
   ks->pending_wait = NULL;
   ks->pending_export = NULL;
   memset(ks->targets, 0, sizeof(ks->targets));
   w165_sync_register(ks);
   return VK_SUCCESS;
}

static void
kbase_cpu_sync_finish(UNUSED struct vk_device *device, struct vk_sync *sync)
{
   struct kbase_cpu_sync *ks = container_of(sync, struct kbase_cpu_sync, sync);

   w165_sync_unregister(ks);
   cnd_destroy(&ks->cond);
   mtx_destroy(&ks->mutex);
}

static VkResult
kbase_cpu_sync_signal(UNUSED struct vk_device *device, struct vk_sync *sync,
                      UNUSED uint64_t value)
{
   struct kbase_cpu_sync *ks = container_of(sync, struct kbase_cpu_sync, sync);

   mtx_lock(&ks->mutex);
   ks->state = KBASE_CPU_SYNC_SIGNALED;
   ks->result = VK_SUCCESS;
   ks->pending_data = NULL;
   ks->pending_wait = NULL;
   ks->pending_export = NULL;
   cnd_broadcast(&ks->cond);
   mtx_unlock(&ks->mutex);
   return VK_SUCCESS;
}

static VkResult
kbase_cpu_sync_reset(UNUSED struct vk_device *device, struct vk_sync *sync)
{
   struct kbase_cpu_sync *ks = container_of(sync, struct kbase_cpu_sync, sync);

   mtx_lock(&ks->mutex);
   assert(ks->state != KBASE_CPU_SYNC_WAITING);
   ks->state = KBASE_CPU_SYNC_RESET;
   ks->result = VK_SUCCESS;
   ks->pending_data = NULL;
   ks->pending_wait = NULL;
   ks->pending_export = NULL;
   memset(ks->targets, 0, sizeof(ks->targets));
   mtx_unlock(&ks->mutex);
   return VK_SUCCESS;
}

static VkResult
kbase_cpu_sync_get_value(struct vk_device *device, struct vk_sync *sync,
                         uint64_t *value)
{
   struct kbase_cpu_sync *ks = container_of(sync, struct kbase_cpu_sync, sync);
   VkResult result;

   mtx_lock(&ks->mutex);
   *value = (ks->state == KBASE_CPU_SYNC_SIGNALED ||
             ks->state == KBASE_CPU_SYNC_RESET) ? 0 : 1;
   result = ks->result;
   mtx_unlock(&ks->mutex);
   return result;
}

VkResult
kbase_cpu_sync_wait_many(struct vk_device *device, uint32_t wait_count,
                         const struct vk_sync_wait *waits,
                         enum vk_sync_wait_flags wait_flags,
                         uint64_t abs_timeout_ns);

void
panvk_kbase_sync_set_pending(
   struct vk_sync *sync, void *data, panvk_kbase_sync_wait_func wait,
   panvk_kbase_export_func export_fn,
   const uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT])
{
   struct kbase_cpu_sync *ks = container_of(sync, struct kbase_cpu_sync, sync);

   assert(sync->type->wait_many == kbase_cpu_sync_wait_many);
   mtx_lock(&ks->mutex);
   /* Binary payloads follow DRM-syncobj semantics: a new signal replaces
    * whatever the sync holds, so re-arming a SIGNALED sync is legal.  Only an
    * in-progress wait on the old payload would be a bug.
    */
   assert(ks->state != KBASE_CPU_SYNC_WAITING);
   ks->pending_data = data;
   ks->pending_wait = wait;
   ks->pending_export = export_fn;
   memcpy(ks->targets, targets, sizeof(ks->targets));
   ks->result = VK_SUCCESS;
   ks->state = KBASE_CPU_SYNC_PENDING;
   cnd_broadcast(&ks->cond);
   mtx_unlock(&ks->mutex);
}

/* the Android release fast path's read-only look at a wait semaphore's
 * sync. Takes ks->mutex for the snapshot, never waits, never changes state.
 * Returns OTHER for anything the fast path must not touch (a foreign sync type,
 * or RESET/WAITING/FAILED -- a failed sync must be reported by the CPU wait).
 */
enum panvk_kbase_sync_class
panvk_kbase_sync_peek(struct vk_sync *sync, void **data,
                      panvk_kbase_export_func *export_fn,
                      uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT])
{
   if (sync == NULL || sync->type->wait_many != kbase_cpu_sync_wait_many)
      return PANVK_KBASE_SYNC_OTHER;

   struct kbase_cpu_sync *ks = container_of(sync, struct kbase_cpu_sync, sync);
   enum panvk_kbase_sync_class cls = PANVK_KBASE_SYNC_OTHER;

   mtx_lock(&ks->mutex);
   if (ks->state == KBASE_CPU_SYNC_SIGNALED) {
      cls = PANVK_KBASE_SYNC_SIGNALED;
   } else if (ks->state == KBASE_CPU_SYNC_PENDING &&
              ks->result == VK_SUCCESS && ks->pending_export != NULL) {
      cls = PANVK_KBASE_SYNC_PENDING;
      if (data != NULL)
         *data = ks->pending_data;
      if (export_fn != NULL)
         *export_fn = ks->pending_export;
      if (targets != NULL)
         memcpy(targets, ks->targets, sizeof(ks->targets));
   }
   mtx_unlock(&ks->mutex);

   return cls;
}

static VkResult
kbase_cpu_sync_wait_one(struct vk_device *device, struct kbase_cpu_sync *ks,
                        enum vk_sync_wait_flags wait_flags,
                        uint64_t abs_timeout_ns)
{
   struct timespec abs_timeout_ts;

   timespec_from_nsec(&abs_timeout_ts, abs_timeout_ns);
   /* W165: a decoded CSF fatal ends this wait; checked here (no sync lock
    * held, so failing every other sync cannot deadlock against ourselves). */
   if (panvk_kbase_propagate_fault(device, "cpu sync entry")) {
      panvk_kbase_lost_log(device, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                           "fault propagation: cpu sync entry");
      return VK_ERROR_DEVICE_LOST;
   }

   mtx_lock(&ks->mutex);
   while (true) {
      switch (ks->state) {
      case KBASE_CPU_SYNC_SIGNALED:
         mtx_unlock(&ks->mutex);
         return VK_SUCCESS;
      case KBASE_CPU_SYNC_FAILED: {
         VkResult result = ks->result;
         mtx_unlock(&ks->mutex);
         return result;
      }
      case KBASE_CPU_SYNC_PENDING: {
         if (wait_flags & VK_SYNC_WAIT_PENDING) {
            mtx_unlock(&ks->mutex);
            return VK_SUCCESS;
         }
         void *data = ks->pending_data;
         panvk_kbase_sync_wait_func wait = ks->pending_wait;
         uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT];

         memcpy(targets, ks->targets, sizeof(targets));
         ks->state = KBASE_CPU_SYNC_WAITING;
         mtx_unlock(&ks->mutex);

         /* W165: check again with no lock held (this is the path a screenshot
          * pass hangs in), then run the payload wait. */
         if (panvk_kbase_propagate_fault(device, "cpu sync pending")) {
            panvk_kbase_lost_log(device, __FILE__, __LINE__,
                                 VK_ERROR_DEVICE_LOST,
                                 "fault propagation: cpu sync pending");
            mtx_lock(&ks->mutex);
            ks->state = KBASE_CPU_SYNC_FAILED;
            ks->result = VK_ERROR_DEVICE_LOST;
            cnd_broadcast(&ks->cond);
            mtx_unlock(&ks->mutex);
            return VK_ERROR_DEVICE_LOST;
         }

         VkResult result = wait ? wait(data, targets, abs_timeout_ns) : VK_SUCCESS;

         mtx_lock(&ks->mutex);
         if (panvk_kbase_propagate_fault(device,
                                         "cpu sync payload returned")) {
            panvk_kbase_lost_log(device, __FILE__, __LINE__,
                                 VK_ERROR_DEVICE_LOST,
                                 "fault propagation: cpu sync payload returned");
            ks->state = KBASE_CPU_SYNC_FAILED;
            ks->result = VK_ERROR_DEVICE_LOST;
            cnd_broadcast(&ks->cond);
            mtx_unlock(&ks->mutex);
            return VK_ERROR_DEVICE_LOST;
         }
         if (result == VK_SUCCESS) {
            ks->state = KBASE_CPU_SYNC_SIGNALED;
            ks->result = VK_SUCCESS;
         } else {
            /* The wait may have failed only for this caller (e.g. timeout);
             * keep the payload so a later wait can retry. */
            ks->state = KBASE_CPU_SYNC_PENDING;
            ks->result = result;
         }
         cnd_broadcast(&ks->cond);
         mtx_unlock(&ks->mutex);
         return result;
      }
      case KBASE_CPU_SYNC_WAITING: {
         int ret = cnd_timedwait(&ks->cond, &ks->mutex, &abs_timeout_ts);

         if (ret == thrd_timedout) {
            mtx_unlock(&ks->mutex);
            return VK_TIMEOUT;
         }
         break;
      }
      case KBASE_CPU_SYNC_RESET:
      default:
         /* W176: RESET is the *unsignalled* state of a binary sync -- a fence
          * that has just been created unsignalled, or one that vkResetFences()
          * put back to unsignalled -- not an error.
          *
          * - A "has a kernel submission been armed?" probe
          * (VK_SYNC_WAIT_PENDING, used by the threaded-submit bookkeeping)
          * must answer "nothing pending" with VK_TIMEOUT, like every other
          * binary sync type (see vk_sync.h and vk_drm_syncobj.c).
          * - A normal wait parks until a submission arms this sync (or
          * something signals it).  abs_timeout_ns == 0 is the non-blocking
          * query vkGetFenceStatus() issues, which must report "not ready".
          *
          * The old DEFERRED=0 sync type maps a binary wait to internal value 1
          * for exactly this reason (W96).  Returning VK_ERROR_UNKNOWN here made
          * vkGetFenceStatus report a created fence as signalled (dEQP
          * VUID/expectation failure) and pushed the submit path into its
          * "which object is behind?" error path, which then asserted in
          * vk_sync_get_value() because a binary sync has no timeline value. */
         if (wait_flags & VK_SYNC_WAIT_PENDING) {
            mtx_unlock(&ks->mutex);
            return VK_TIMEOUT;
         }
         if (abs_timeout_ns == 0 || os_time_get_nano() >= abs_timeout_ns) {
            mtx_unlock(&ks->mutex);
            return VK_TIMEOUT;
         }
         if (cnd_timedwait(&ks->cond, &ks->mutex, &abs_timeout_ts) ==
             thrd_timedout) {
            mtx_unlock(&ks->mutex);
            return VK_TIMEOUT;
         }
         /* state changed: re-check it (SIGNALED -> success, PENDING -> run the
          * payload wait, FAILED -> report the error). */
         break;
      }
   }
}

static VkResult
kbase_cpu_sync_wait(struct vk_device *device, struct vk_sync *sync,
                    uint64_t wait_value, enum vk_sync_wait_flags wait_flags,
                    uint64_t abs_timeout_ns)
{
   struct kbase_cpu_sync *ks = container_of(sync, struct kbase_cpu_sync, sync);

   return kbase_cpu_sync_wait_one(device, ks, wait_flags, abs_timeout_ns);
}

VkResult
kbase_cpu_sync_wait_many(struct vk_device *device, uint32_t wait_count,
                         const struct vk_sync_wait *waits,
                         enum vk_sync_wait_flags wait_flags,
                         uint64_t abs_timeout_ns)
{
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < wait_count; i++) {
      struct kbase_cpu_sync *ks =
         container_of(waits[i].sync, struct kbase_cpu_sync, sync);

      result = kbase_cpu_sync_wait_one(device, ks, wait_flags, abs_timeout_ns);
      if (result != VK_SUCCESS)
         return result;
   }
   return result;
}

static const struct vk_sync_type kbase_cpu_sync_type = {
   .size = sizeof(struct kbase_cpu_sync),
   /* No TIMELINE: the runtime emulates timeline semaphores on top of this
    * binary type (vk_sync_timeline).  WAIT_PENDING is what lets the submit
    * path park the target without waiting.
    */
   .features = VK_SYNC_FEATURE_BINARY |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .init = kbase_cpu_sync_init,
   .finish = kbase_cpu_sync_finish,
   .signal = kbase_cpu_sync_signal,
   .get_value = kbase_cpu_sync_get_value,
   .reset = kbase_cpu_sync_reset,
   .wait = kbase_cpu_sync_wait,
   .wait_many = kbase_cpu_sync_wait_many,
};

/* ---------------------------------------------------------------------------
 * kbase_timeline_cell -- a *native* timeline semaphore.
 *
 * The runtime emulates timeline semaphores today: it wraps kbase_cpu_sync in a
 * vk_sync_timeline and hands every signal one binary "point", so the GPU never
 * sees a timeline at all -- signal and wait both go through the CPU. With
 * PANVK_KBASE_NATIVE_TIMELINE=1 the timeline is carried by a single CSF_EVENT
 * cell instead:
 *
 * GPU signal SYNC_SET64(system) [cell], value (emitted by the submit path
 * after the submission's
 * completion markers)
 * GPU wait SYNC_WAIT64(>=) [cell], value (emitted before the CALL)
 * CPU signal write cell, MSYNC, KBASE_IOCTL_CS_EVENT_SIGNAL
 * CPU wait poll the cell (CSYNC + the shared slice-poll loop)
 * export kbase_kmod_export_sync_file(dev, cell_va, armed_value) -- the
 * value is the one the last submitted signal will write
 *
 * The GPU-side primitives were measured in (B.128-B.131): P1 (CPU write +
 * CS_EVENT_SIGNAL releases a GPU SYNC_WAIT64, p50 480 us; without the signal the
 * GPU still continues after ~5.8 ms), P2 (GPU-to-GPU across subqueues, p50
 * 567 us) and P3 (GPU SYNC_SET64 wakes a KCPU-exported sync_file on the same
 * cell, fd never before the cell).
 *
 * FEATURES. VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL makes vk_device.c pick
 * TIMELINE_MODE_NATIVE and therefore VK_QUEUE_SUBMIT_MODE_IMMEDIATE; this type
 * genuinely carries the wait on the GPU (the cell exists from semaphore
 * creation), which is what that bit claims. The boundary is documented in the
 * report: a signal that would come from a later submission *on the same
 * VkQueue* cannot unblock a wait that is already in that queue's ring -- but the
 * emulated path does not support that either (vk_queue_flush() only probes the
 * head submit, so the later signaler is never submitted).
 *
 * NOT advertising WAIT_PENDING is deliberate and is what keeps the binary path
 * untouched: ASSISTED timeline mode (the alternative) needs WAIT_PENDING, and it
 * would turn submit into THREADED_ON_DEMAND, where the runtime calls
 * vk_sync_move() on binary semaphores -- and kbase_cpu_sync has no ->move
 * (see the note above kbase_cpu_sync_type), i.e. a NULL call, plus it would move
 * the release fast path's permanent payload away.
 * ------------------------------------------------------------------------- */
struct kbase_timeline_cell {
   struct vk_sync sync;

   /* The cell itself: 8 bytes in the per-device CSF_EVENT pool.  kbase is
    * SAME_VA, so `cell` doubles as the GPU address (cell_va). */
   const volatile uint64_t *cell;
   uint64_t cell_va;
   unsigned slot;

   /* The value the most recently submitted (or host-signalled) signal will
    * write.  Only export_sync_file() needs it: the runtime's export_sync_file
    * hook has no wait_value parameter, and for a timeline the fd must become
    * readable when the *submitted* signal lands.  0 = nothing submitted yet. */
   uint64_t armed_value;
};

bool
panvk_kbase_native_timeline(const struct panvk_physical_device *pdev)
{
   return pdev != NULL && pdev->native_timeline;
}

/* read the switch from the environment. getenv(), NOT os_get_option():
 * mesa's debug option lookup memoizes every name in a process-wide hash table,
 * so os_get_option() would freeze the first cell's value for the whole process
 * (which is what the pre- `static int on` did as well). The answer is
 * stored in the physical device by panvk_physical_device_init(). Default OFF:
 * the native timeline needs the decoupled submit's per-subqueue completion
 * markers (queue->progress[]) to order its GPU signal after the submission, and
 * those only exist when the kbase deferred sync path is active;
 * PANVK_KBASE_DEFERRED_SYNC=0 registers the old blocking type instead and has
 * neither cells nor markers. */
static bool
panvk_kbase_native_timeline_from_env(void)
{
   const char *v = getenv("PANVK_KBASE_NATIVE_TIMELINE");

   if (v == NULL || v[0] == '\0')
      return false;

   return strtoul(v, NULL, 0) != 0;
}

/* diagnostic: the live native timeline cells, so a failure dump can show
 * what every semaphore's cell holds at the moment the driver gives up. Only
 * touched when the switch is on (the only way a cell exists). */
static uint64_t m336_last_op_ns;

static struct {
   mtx_t lock;
   bool inited;
   unsigned n;
   struct {
      uint64_t va;
      const volatile uint64_t *cell;
      uint64_t last_wait;
      uint64_t last_signal;
      /* backward sampler: the highest value this cell has ever been seen
       * to hold. */
      uint64_t high_water;
   } e[64];
} g_m336_cells;

/* how often the sampler saw a cell go backwards, and how many samples it
 * took. Printed at exit and in the failure dump. */
static uint64_t g_m337_backward, g_m337_backward_events, g_m337_samples;
/* the sampler thread must not outlive the cell pool (kmod munmaps it in
 * dev_destroy), so it gets a stop flag and the device teardown waits for it. */
static volatile int g_m337_sampler_stop, g_m337_sampler_stopped, g_m337_sampler_on;

static void
m336_cell_register(const struct panvk_physical_device *pdev, uint64_t va,
                   const volatile uint64_t *cell)
{
   if (!panvk_kbase_native_timeline(pdev))
      return;

   if (!g_m336_cells.inited) {
      if (mtx_init(&g_m336_cells.lock, mtx_plain) != thrd_success)
         return;
      g_m336_cells.inited = true;
   }

   mtx_lock(&g_m336_cells.lock);
   if (g_m336_cells.n < ARRAY_SIZE(g_m336_cells.e)) {
      g_m336_cells.e[g_m336_cells.n].va = va;
      g_m336_cells.e[g_m336_cells.n].cell = cell;
      g_m336_cells.n++;
   }
   mtx_unlock(&g_m336_cells.lock);
}

static void
m336_cell_unregister(uint64_t va)
{
   if (!g_m336_cells.inited)
      return;

   mtx_lock(&g_m336_cells.lock);
   for (unsigned i = 0; i < g_m336_cells.n; i++) {
      if (g_m336_cells.e[i].va == va) {
         g_m336_cells.e[i] = g_m336_cells.e[g_m336_cells.n - 1];
         g_m336_cells.n--;
         break;
      }
   }
   mtx_unlock(&g_m336_cells.lock);
}

/* (2d): a hang leaves no error path to log from, so a one-shot watchdog
 * thread dumps the live cells (and the queue markers) 12 s after the first
 * native timeline semaphore appears. Diagnostic only, only while the switch is
 * on; the process is normally gone long before that.
 */
/* the "backward sampler". A timeline cell must never decrease; the
 * emulated path guarantees it by construction (the CPU writes the final value
 * once), and the native path only does if every writer is ordered. This samples
 * every live cell and records every decrease, which is what caught the 
 * multi-writer regression. Diagnostic, only exists while the switch is on.
 */
static void *
m337_backward_sampler(void *arg)
{
   (void)arg;

   while (!g_m337_sampler_stop) {
      struct timespec ts = { .tv_sec = 0, .tv_nsec = 500000 }; /* 500 us */

      nanosleep(&ts, NULL);

      if (!g_m336_cells.inited)
         continue;

      mtx_lock(&g_m336_cells.lock);
      for (unsigned i = 0; i < g_m336_cells.n; i++) {
         const uint64_t v = (uint64_t)*g_m336_cells.e[i].cell;

         g_m337_samples++;
         if (v < g_m336_cells.e[i].high_water) {
            g_m337_backward++;
            if (g_m337_backward_events++ < 20)
               mesa_loge("BACKWARD cell=0x%" PRIx64 " prev=%" PRIu64
                         " now=%" PRIu64, g_m336_cells.e[i].va,
                         g_m336_cells.e[i].high_water, v);
         }
         if (v > g_m336_cells.e[i].high_water)
            g_m336_cells.e[i].high_water = v;
      }
      mtx_unlock(&g_m336_cells.lock);
   }

   g_m337_sampler_stopped = 1;
   return NULL;
}

/* Called from panvk_physical_device_finish() before the kmod device (and with it
 * the cell pool mapping) goes away. */
void
panvk_kbase_timeline_sampler_stop(void)
{
   g_m337_sampler_stop = 1;

   for (unsigned i = 0; i < 200 && g_m337_sampler_on && !g_m337_sampler_stopped; i++) {
      struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000 }; /* 1 ms */

      nanosleep(&ts, NULL);
   }
}

static void
m337_sampler_start(void)
{
   pthread_t th;

   if (pthread_create(&th, NULL, m337_backward_sampler, NULL) == 0) {
      pthread_detach(th);
      g_m337_sampler_on = 1;
   }
}

static void
m337_print_backward_summary(void)
{
   mesa_logi("SAMPLER SUMMARY: samples=%" PRIu64 " backward=%" PRIu64
             " events=%" PRIu64, g_m337_samples, g_m337_backward,
             g_m337_backward_events);
}

static void *
m336_hang_watchdog(void *arg)
{
   (void)arg;

   for (unsigned i = 0; i < 30; i++) {
      struct timespec ts = { .tv_sec = 2, .tv_nsec = 0 };

      nanosleep(&ts, NULL);

      /* Only when the timeline has been quiet for 8 s: a running submission
       * stream keeps refreshing the stamp, so an ordinary long run stays
       * silent. */
      if (m336_last_op_ns && os_time_get_nano() - m336_last_op_ns > 8000000000ull) {
         mesa_loge("FAIL-CLASS HANG-WATCHDOG: no timeline activity for "
                   "%" PRIu64 " ms; dumping state",
                   (os_time_get_nano() - m336_last_op_ns) / 1000000);
         panvk_kbase_timeline_cell_dump();
         return NULL;
      }
   }

   return NULL;
}

static void
m336_watchdog_start(void)
{
   pthread_t th;

   if (pthread_create(&th, NULL, m336_hang_watchdog, NULL) == 0)
      pthread_detach(th);
}

/* Called from the wrapper emitter for every generated SYNC_WAIT64/SYNC_SET64,
 * so the dump can say whether the parked wait's value is already in the cell
 * (a lost wakeup) or still in the future (an upstream dependency). */
void
panvk_kbase_timeline_note_op(uint64_t va, bool is_wait, uint64_t value)
{
   m336_last_op_ns = os_time_get_nano();

   if (!g_m336_cells.inited)
      return;

   mtx_lock(&g_m336_cells.lock);
   for (unsigned i = 0; i < g_m336_cells.n; i++) {
      if (g_m336_cells.e[i].va != va)
         continue;
      if (is_wait)
         g_m336_cells.e[i].last_wait = value;
      else
         g_m336_cells.e[i].last_signal = value;
      break;
   }
   mtx_unlock(&g_m336_cells.lock);
}

void
panvk_kbase_timeline_cell_dump(void)
{
   if (!g_m336_cells.inited)
      return;

   mtx_lock(&g_m336_cells.lock);
   for (unsigned i = 0; i < g_m336_cells.n; i++) {
      const uint64_t v = (uint64_t)*g_m336_cells.e[i].cell;

      mesa_loge("FAIL-CLASS TLCELL: cell=0x%" PRIx64 " value=%" PRIu64
                " last_gen_wait=%" PRIu64 "%s last_gen_signal=%" PRIu64,
                g_m336_cells.e[i].va, v, g_m336_cells.e[i].last_wait,
                v >= g_m336_cells.e[i].last_wait ? " (SATISFIED)" : " (future)",
                g_m336_cells.e[i].last_signal);
   }
   mesa_loge("FAIL-CLASS TLCELL: %u live timeline cell(s)",
             g_m336_cells.n);
   mtx_unlock(&g_m336_cells.lock);
}

static VkResult
kbase_timeline_cell_init(struct vk_device *device, struct vk_sync *sync,
                         uint64_t initial_value)
{
   struct panvk_physical_device *pdev =
      to_panvk_physical_device(device->physical);
   struct kbase_timeline_cell *tc =
      container_of(sync, struct kbase_timeline_cell, sync);
   const volatile uint64_t *host = NULL;
   uint64_t va = 0;
   unsigned slot = 0;

   if (kbase_kmod_cell_alloc(pdev->kmod.dev, &va, &host, &slot)) {
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "kbase: could not allocate a CSF_EVENT cell for a "
                       "native timeline semaphore");
   }

   tc->cell = host;
   tc->cell_va = va;
   tc->slot = slot;
   tc->armed_value = initial_value;

   m336_cell_register(pdev, va, host);

   static bool watchdog_started;
   if (!watchdog_started && panvk_kbase_native_timeline(pdev)) {
      watchdog_started = true;
      m336_watchdog_start();
      m337_sampler_start();
      atexit(m337_print_backward_summary);
   }

   *(volatile uint64_t *)host = initial_value;

   return VK_SUCCESS;
}

static void
kbase_timeline_cell_finish(struct vk_device *device, struct vk_sync *sync)
{
   struct panvk_physical_device *pdev =
      to_panvk_physical_device(device->physical);
   struct kbase_timeline_cell *tc =
      container_of(sync, struct kbase_timeline_cell, sync);

   if (tc->cell != NULL) {
      m336_cell_unregister(tc->cell_va);
      kbase_kmod_cell_free(pdev->kmod.dev, tc->slot);
   }

   tc->cell = NULL;
   tc->cell_va = 0;
}

static VkResult
kbase_timeline_cell_signal(struct vk_device *device, struct vk_sync *sync,
                           uint64_t value)
{
   struct panvk_physical_device *pdev =
      to_panvk_physical_device(device->physical);
   struct kbase_timeline_cell *tc =
      container_of(sync, struct kbase_timeline_cell, sync);

   /* B.114(a)/B.114(b): the export path shares the device's ordered KCPU queue,
    * so a lost device must not put more work behind a wait that can never
    * complete.  The CPU signal is a pure memory write, but reporting the loss
    * here is what makes callers stop. */
   if (vk_device_is_lost(device) ||
       panvk_kbase_propagate_fault(device, "native timeline cpu signal")) {
      panvk_kbase_lost_log(device, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                           "fault propagation: native timeline cpu signal");
      return VK_ERROR_DEVICE_LOST;
   }

   /* The value is written verbatim: it is a timeline and the runtime only ever
    * signals an increasing value (vkSignalSemaphore rejects 0 and the API
    * guarantees monotonicity).  `armed_value` is NOT used here -- it records the
    * value a *submitted* GPU signal will write, which is normally larger, and
    * clamping the host's signal up to it would both over-signal and make a
    * host wait on an earlier value return before its work is done. */
   /* No cache maintenance: the mapping is not CPU-cached (kbases's
    * kbase_mem_flags() leaves CACHED_CPU clear), so the store is visible to the
    * GPU and to the CSF scheduler's mapping. KBASE_IOCTL_MEM_SYNC answered
    * EINVAL for this BO, which mis-read as a coherence problem -- see the
    * report for the disassembly evidence. */
   *(volatile uint64_t *)tc->cell = value;
   tc->armed_value = value;

   m336_last_op_ns = os_time_get_nano();

   if (pan_kmod_trace())
      mesa_logi("HOST SIGNAL cell=0x%" PRIx64 " value=%" PRIu64,
                tc->cell_va, value);

   /* P1/B.128/B.129: a GPU SYNC_WAIT64 re-evaluates this cell on its own, but
    * with a ~5.8 ms period; asking the firmware to look again turns a CPU signal
    * into a ~0.5 ms wakeup.  Same ioctl the KCPU CQS path needs (B.110). */
   if (pan_kmod_dev_cs_event_signal(pdev->kmod.dev))
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "kbase: CS_EVENT_SIGNAL failed: %m");

   return VK_SUCCESS;
}

static VkResult
kbase_timeline_cell_get_value(UNUSED struct vk_device *device,
                              struct vk_sync *sync, uint64_t *value)
{
   struct kbase_timeline_cell *tc =
      container_of(sync, struct kbase_timeline_cell, sync);

   if (tc->cell == NULL) {
      *value = 0;
      return VK_SUCCESS;
   }

   /* The kernel clears UNCACHED_GPU once CSF_EVENT is set, so the GPU's
    * SYNC_SET64 is only guaranteed visible to the CPU after a CSYNC. */
   *value = *tc->cell;
   return VK_SUCCESS;
}

static VkResult
kbase_timeline_cell_wait(struct vk_device *device, struct vk_sync *sync,
                         uint64_t wait_value, enum vk_sync_wait_flags wait_flags,
                         uint64_t abs_timeout_ns)
{
   struct kbase_timeline_cell *tc =
      container_of(sync, struct kbase_timeline_cell, sync);

   /* WAIT_PENDING is not advertised (see the feature note above): the runtime
    * only asks for it on the deferred/threaded submit paths, which NATIVE mode
    * turns off. */
   assert(!(wait_flags & VK_SYNC_WAIT_PENDING));

   if (wait_value == 0)
      return VK_SUCCESS;

   if (vk_device_is_lost(device) ||
       panvk_kbase_propagate_fault(device, "native timeline cpu wait")) {
      panvk_kbase_lost_log(device, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                           "fault propagation: native timeline cpu wait");
      return VK_ERROR_DEVICE_LOST;
   }

   /* First observation with an explicit CSYNC, so an already-signalled value is
    * seen before the poll loop registers anything with the kernel.  The rest of
    * the loop is the shared kbase completion-cell poll (slice + poll(kbase fd))
    * with the device-lost check inside panvk_kbase_wait_target().  This stage
    * deliberately does not go through the KCPU fd (the task's "先不走 KCPU fd"). */
   VkResult m336_res =
      panvk_kbase_wait_cell(device, tc->cell, wait_value, abs_timeout_ns,
                            "native timeline");

   if (pan_kmod_trace())
      mesa_logi("HOST WAIT cell=0x%" PRIx64 " target=%" PRIu64
                " observed=%" PRIu64 " result=%d", tc->cell_va, wait_value,
                (uint64_t)*tc->cell, (int)m336_res);

   return m336_res;
}

static VkResult
kbase_timeline_cell_export_sync_file(struct vk_device *device,
                                     struct vk_sync *sync, int *sync_file)
{
   struct panvk_physical_device *pdev =
      to_panvk_physical_device(device->physical);
   struct kbase_timeline_cell *tc =
      container_of(sync, struct kbase_timeline_cell, sync);
   int fd = -1;
   int ret;

   /* B.114(a): once the CSF has faulted the shared KCPU queue can never drain,
    * so stop exporting. */
   if (vk_device_is_lost(device) ||
       panvk_kbase_propagate_fault(device, "native timeline export")) {
      panvk_kbase_lost_log(device, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                           "fault propagation: native timeline export");
      return VK_ERROR_DEVICE_LOST;
   }

   if (tc->cell == NULL)
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "kbase: export on an uninitialised timeline cell");

   /* the cell is CSF_EVENT memory again, so the KCPU CQS wait can reach
    * it through the permanent kernel mapping, and the fd becomes
    * readable when the value the last submitted signal will write lands. */
   ret = kbase_kmod_export_sync_file(pdev->kmod.dev, tc->cell_va,
                                     tc->armed_value, &fd);
   if (ret || fd < 0)
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "kbase: KCPU sync_file export failed (%d)", ret);

   *sync_file = fd;
   return VK_SUCCESS;
}

static const struct vk_sync_type kbase_timeline_cell_type = {
   .size = sizeof(struct kbase_timeline_cell),
   .features = VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL,
   .init = kbase_timeline_cell_init,
   .finish = kbase_timeline_cell_finish,
   .signal = kbase_timeline_cell_signal,
   .get_value = kbase_timeline_cell_get_value,
   .wait = kbase_timeline_cell_wait,
   .export_sync_file = kbase_timeline_cell_export_sync_file,
};

bool
panvk_kbase_is_timeline_cell(const struct vk_sync *sync)
{
   return sync != NULL && sync->type == &kbase_timeline_cell_type;
}

uint64_t
panvk_kbase_timeline_cell_va(const struct vk_sync *sync)
{
   const struct kbase_timeline_cell *tc =
      container_of(sync, const struct kbase_timeline_cell, sync);

   return tc->cell_va;
}

/* Called by the submit path when it emits the GPU SYNC_SET64 for this sync, so
 * a later export_sync_file() knows which value to wait for. */
void
panvk_kbase_timeline_cell_arm(struct vk_sync *sync, uint64_t value)
{
   struct kbase_timeline_cell *tc =
      container_of(sync, struct kbase_timeline_cell, sync);

   tc->armed_value = value;
}

static const struct vk_sync_type panvk_kbase_sync_type = {
   .size = sizeof(struct panvk_kbase_sync),
   /* W75: this type carries the wait on the CPU (see
    * panvk_queue_submit_kbase_wait()), so it cannot park a wait on a point that
    * has not been submitted yet.  VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL is
    * therefore not advertised: with it, vk_device picks the NATIVE timeline mode
    * and VK_QUEUE_SUBMIT_MODE_IMMEDIATE, the wait would run on the application
    * thread, and a legal wait-before-signal submit would deadlock.  Without it
    * the device uses ASSISTED timeline mode / THREADED_ON_DEMAND submit and the
    * vk_queue submit thread performs the wait.
    */
   .features = VK_SYNC_FEATURE_BINARY |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .init = panvk_kbase_sync_init,
   .finish = panvk_kbase_sync_finish,
   .signal = panvk_kbase_sync_signal,
   .signal_many = panvk_kbase_sync_signal_many,
   .get_value = panvk_kbase_sync_get_value,
   .reset = panvk_kbase_sync_reset,
   .move = panvk_kbase_sync_move,
   .wait = panvk_kbase_sync_wait,
   .wait_many = panvk_kbase_sync_wait_many,
   .import_opaque_fd = panvk_kbase_sync_import_opaque_fd,
   .export_opaque_fd = panvk_kbase_sync_export_opaque_fd,
   .import_sync_file = panvk_kbase_sync_import_sync_file,
   .export_sync_file = panvk_kbase_sync_export_sync_file,
};

static VkResult
get_device_sync_types(struct panvk_physical_device *device,
                      const struct panvk_instance *instance)
{
   const unsigned arch = pan_arch(device->kmod.dev->props.gpu_id);
   uint32_t sync_type_count = 0;

   if (device->is_kbase) {
      /* No DRM syncobj on this backend (/dev/mali0 is not a DRM device), so
       * sync is carried by CSF 64-bit objects instead.
       */
      if (panvk_kbase_deferred_sync()) {
         mesa_logi("panvk: kbase device, using the deferred (kbase_cpu_sync) type");
         /* Order matters: the binary type stays FIRST, so every binary
          * semaphore and every fence keeps being created on kbase_cpu_sync
          * (vk_semaphore.c:109-118 and vk_fence.c:84-95 take the first type
          * whose features satisfy the request).  Whatever the timeline type
          * below declares cannot change that.
          */
         device->sync_types[sync_type_count++] = &kbase_cpu_sync_type;
         if (device->native_timeline) {
            /* native timeline. The GPU waits on and signals the
             * semaphore's own CSF_EVENT cell; binary semaphores and fences
             * still go through kbase_cpu_sync, and no emulated timeline type is
             * registered (get_timeline_mode() asserts there is exactly one
             * TIMELINE type). */
            mesa_logi("panvk: kbase device, native timeline cells "
                      "(PANVK_KBASE_NATIVE_TIMELINE=1)");
            device->sync_types[sync_type_count++] = &kbase_timeline_cell_type;
         } else {
            /* The cpu type has no native TIMELINE: timeline semaphores are
             * emulated by the runtime on top of it (W153 step 1e). */
            device->sync_timeline_type = vk_sync_timeline_get_type(&kbase_cpu_sync_type);
            device->sync_types[sync_type_count++] = &device->sync_timeline_type.sync;
         }
      } else {
         mesa_logi("panvk: kbase device, using the CSF 64-bit sync type");
         device->sync_types[sync_type_count++] = &panvk_kbase_sync_type;
      }
      device->sync_types[sync_type_count] = NULL;
      return VK_SUCCESS;
   }

   device->drm_syncobj_type = vk_drm_syncobj_get_type(device->kmod.dev->fd);
   if (!device->drm_syncobj_type.features) {
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                       "failed to query syncobj features");
   }

   device->sync_types[sync_type_count++] = &device->drm_syncobj_type;

   if (arch >= 10) {
      assert(device->drm_syncobj_type.features & VK_SYNC_FEATURE_TIMELINE);
   } else {
      /* We don't support timelines in the uAPI yet and we don't want it getting
       * suddenly turned on by vk_drm_syncobj_get_type() without us adding panvk
       * code for it first.
       */
      device->drm_syncobj_type.features &= ~VK_SYNC_FEATURE_TIMELINE;

      device->sync_timeline_type =
         vk_sync_timeline_get_type(&device->drm_syncobj_type);
      device->sync_types[sync_type_count++] = &device->sync_timeline_type.sync;
   }

   assert(sync_type_count < ARRAY_SIZE(device->sync_types));
   device->sync_types[sync_type_count] = NULL;

   return VK_SUCCESS;
}

float
panvk_get_gpu_system_timestamp_period(const struct panvk_physical_device *device)
{
   if (!device->kmod.dev->props.gpu_can_query_timestamp ||
       !device->kmod.dev->props.timestamp_frequency)
      return 0;

   return device->kmod.dev->props.timestamp_cycles_to_ns_factor;
}

void
panvk_physical_device_finish(struct panvk_physical_device *device)
{
   /* stop the backward sampler before the cell pool is unmapped. */
   panvk_kbase_timeline_sampler_stop();

   panvk_wsi_finish(device);

   free_disk_cache(device);

   pan_kmod_dev_destroy(device->kmod.dev);

   vk_physical_device_finish(&device->vk);
}

VkResult
panvk_physical_device_init(struct panvk_physical_device *device,
                           struct panvk_instance *instance,
                           drmDevicePtr drm_device)
{
   VkResult result;

   M403_DIAG_LOGE("DIAG pdev_init ENTER: %s",
                  drm_device->nodes[DRM_NODE_RENDER]);

   result = create_kmod_dev(device, instance, drm_device);
   if (result != VK_SUCCESS)
      return result;

   device->model = pan_get_model(device->kmod.dev->props.gpu_id,
                                 device->kmod.dev->props.gpu_variant);

   unsigned arch = pan_arch(device->kmod.dev->props.gpu_id);

   M403_DIAG_LOGE("DIAG pdev_init: gpu_id=%#" PRIx64 " variant=%#x "
                  "model=%s arch=%u kbase=%d",
                  device->kmod.dev->props.gpu_id,
                  device->kmod.dev->props.gpu_variant,
                  device->model ? device->model->name : "(unknown)", arch,
                  (int)device->is_kbase);

   if (!device->model) {
      result = panvk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER,
                            "Unknown gpu_id (%#" PRIx64 ") or variant (%#x)",
                            device->kmod.dev->props.gpu_id,
                            device->kmod.dev->props.gpu_variant);
      goto fail;
   }

   switch (arch) {
   case 6:
   case 7:
   case 11:
   case 14:
   case 15:
      /* this is the shipped behaviour -- the arch gate is open, the
       * driver needs no environment variable on the device (facts B.89). The
       * option that used to select it (panvk-broken-driver-default) is gone. */
      break;

   case 10:
   case 12:
   case 13:
      break;

   default:
      result = panvk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER,
                            "%s not supported", device->model->name);
      goto fail;
   }

   result = get_drm_device_ids(device, instance, drm_device);
   if (result != VK_SUCCESS)
      goto fail;

   device->formats.all = pan_format_table(arch);
   device->formats.blendable = pan_blendable_format_table(arch);

   unsigned core_count =
      pan_query_core_count(&device->kmod.dev->props);

   memset(device->name, 0, sizeof(device->name));
   sprintf(device->name, "%s MC%u", device->model->name, core_count);

   result = get_core_masks(device, instance);
   if (result != VK_SUCCESS)
      goto fail;

   result = get_device_heaps(device, instance);
   if (result != VK_SUCCESS)
      goto fail;

   /* PANVK_KBASE_NATIVE_TIMELINE is read here -- once per physical
    * device, from getenv() -- and kept in the physical device, so
    * get_device_sync_types() just below and every later call site agree. The
    * runner makes a fresh instance per cell, so this is what makes the switch
    * per-cell (the old process-wide cache froze it at the first cell). */
   device->native_timeline = device->is_kbase &&
                             panvk_kbase_native_timeline_from_env() &&
                             panvk_kbase_deferred_sync();

   result = get_device_sync_types(device, instance);
   if (result != VK_SUCCESS)
      goto fail;

   if (arch >= 10) {
      /* XXX: Make dri options for thoses */
      device->csf.tiler.chunk_size = 2 * 1024 * 1024;
      device->csf.tiler.initial_chunks = 5;
      /* upstream's 64 chunks (128 MiB) is not enough for a render pass
       * with a very large triangle count. dEQP-VK.api.command_buffers.
       * record_many_draws_primary_2 is one 512x256 render pass with 262144
       * draws: with max_chunks=64 the kernel cannot grow the heap any further,
       * and the failed-growth path makes the vertex/tiler job fault
       * (CS_FATAL, exception 0xc0 TRANSLATION_FAULT_L0, at the constant
       * address 0x212200000a00) instead of spilling. Measured on the
       * container's kbase: 256 fails, 512 passes -- so the requirement is
       * between 512 MiB and 1 GiB of tiler heap for that one pass. max_chunks
       * is only a cap (the kernel allocates a chunk when the firmware asks and
       * initial_chunks is what is allocated up front, 5 x 2 MiB), so raising it
       * costs nothing until a workload really needs it.: the two counts
       * are written in here (5 and 1024); the environment overrides are gone.
       */
      device->csf.tiler.max_chunks = 1024;

      /* PANVK_KBASE_TILER_{INITIAL,MAX}_CHUNKS are deleted. The two
       * values above (initial 5, max 1024) are the measurement's outcome
       * and are now written in, not overridable. */
   }

   if (arch != 10)
      vk_warn_non_conformant_implementation("panvk");

   struct vk_device_extension_table supported_extensions;
   panvk_arch_dispatch(arch, get_physical_device_extensions, device, instance,
                       &supported_extensions);

   struct vk_features supported_features;
   panvk_arch_dispatch(arch, get_physical_device_features, instance,
                       device, &supported_features);

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &panvk_physical_device_entrypoints, true);
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_physical_device_entrypoints, false);

   result =
      vk_physical_device_init(&device->vk, &instance->vk, &supported_extensions,
                              &supported_features, NULL, &dispatch_table);

   if (result != VK_SUCCESS)
      goto fail;

   /* initialize disk cache after vk_physical_device_init */
   init_shader_caches(device, instance);

   /* pipeline binary props rely on disk cache init state */
   panvk_arch_dispatch(arch, get_physical_device_properties, instance, device,
                       &device->vk.properties);

   device->vk.supported_sync_types = device->sync_types;

   result = panvk_wsi_init(device);
   if (result != VK_SUCCESS)
      goto fail;

   M403_DIAG_LOGE("DIAG pdev_init OK: name=%s", device->name);

   return VK_SUCCESS;

fail:
   M403_DIAG_LOGE("DIAG pdev_init FAIL: result=%d (this physical device "
                  "will not be enumerated)", (int)result);
   free_disk_cache(device);

   if (device->vk.instance)
      vk_physical_device_finish(&device->vk);

   pan_kmod_dev_destroy(device->kmod.dev);

   return result;
}

static void
panvk_fill_global_priority(const struct panvk_physical_device *physical_device,
                           uint32_t family_idx,
                           VkQueueFamilyGlobalPriorityPropertiesKHR *prio)
{
   const unsigned arch = pan_arch(physical_device->kmod.dev->props.gpu_id);
   uint32_t prio_idx = 0;

   switch (family_idx) {
   case PANVK_QUEUE_FAMILY_GPU: {
      enum pan_kmod_group_allow_priority_flags prio_mask =
         physical_device->kmod.dev->props.allowed_group_priorities_mask;

      /* Non-medium priority context is not hooked-up in the JM backend, even
       * though the panfrost kmod advertize it. Manually filter non-medium
       * priority for now.
       */
      if (arch < 10)
         prio_mask &= PAN_KMOD_GROUP_ALLOW_PRIORITY_MEDIUM;

      if (prio_mask & PAN_KMOD_GROUP_ALLOW_PRIORITY_LOW)
         prio->priorities[prio_idx++] = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;
      if (prio_mask & PAN_KMOD_GROUP_ALLOW_PRIORITY_MEDIUM)
         prio->priorities[prio_idx++] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
      if (prio_mask & PAN_KMOD_GROUP_ALLOW_PRIORITY_HIGH)
         prio->priorities[prio_idx++] = VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR;
      if (prio_mask & PAN_KMOD_GROUP_ALLOW_PRIORITY_REALTIME)
         prio->priorities[prio_idx++] = VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR;
      break;
   }

   case PANVK_QUEUE_FAMILY_BIND:
      prio->priorities[prio_idx++] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
      break;

   default:
      UNREACHABLE("Unknown queue family");
   }

   prio->priorityCount = prio_idx;
}

VKAPI_ATTR void VKAPI_CALL
panvk_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(panvk_physical_device, physical_device, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out, pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);
   unsigned arch = pan_arch(physical_device->kmod.dev->props.gpu_id);

   const VkQueueFamilyProperties qfamily_props[PANVK_QUEUE_FAMILY_COUNT] = {
      [PANVK_QUEUE_FAMILY_GPU] = {
         .queueFlags =
            VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT |
            (physical_device->vk.supported_features.sparseBinding
                ? VK_QUEUE_SPARSE_BINDING_BIT
                : 0),
         /* On v10+ we can support up to 127 queues but this causes timeout on
            some CTS tests */
         .queueCount = arch >= 10 ? 2 : 1,
         .timestampValidBits =
            arch >= 10 &&
                  physical_device->kmod.dev->props.gpu_can_query_timestamp
               ? 64
               : 0,
         .minImageTransferGranularity = {1, 1, 1},
      },
      [PANVK_QUEUE_FAMILY_BIND] = {
         .queueFlags = VK_QUEUE_SPARSE_BINDING_BIT,
         .queueCount = 1,
      },
   };

   for (uint32_t family = 0; family < ARRAY_SIZE(qfamily_props); family++) {
      if (family == PANVK_QUEUE_FAMILY_BIND &&
          !physical_device->vk.supported_features.sparseBinding)
         break;

      vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p) {
         p->queueFamilyProperties = qfamily_props[family];

         VkQueueFamilyGlobalPriorityPropertiesKHR *prio =
            vk_find_struct(p->pNext, QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR);
         if (prio)
            panvk_fill_global_priority(physical_device, family, prio);
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
   VkPhysicalDevice physicalDevice, uint32_t *pPropertyCount,
   VkCooperativeMatrixPropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(panvk_physical_device, physical_device, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixPropertiesKHR, out, pProperties,
                          pPropertyCount);

   unsigned arch = pan_arch(physical_device->kmod.dev->props.gpu_id);

   if (arch < 11)
      return VK_SUCCESS;

   vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p) {
      *p = (VkCooperativeMatrixPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
         .MSize = 4,
         .NSize = 4,
         .KSize = 4,
         .AType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .BType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .CType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .ResultType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .saturatingAccumulation = false,
         .scope = VK_SCOPE_SUBGROUP_KHR,
      };
   }

   vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p) {
      *p = (VkCooperativeMatrixPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
         .MSize = 16,
         .NSize = 16,
         .KSize = 16,
         .AType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .BType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .CType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .ResultType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .saturatingAccumulation = false,
         .scope = VK_SCOPE_SUBGROUP_KHR,
      };
   }

   vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p) {
      *p = (VkCooperativeMatrixPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
         .MSize = 4,
         .NSize = 8,
         .KSize = 8,
         .AType = VK_COMPONENT_TYPE_FLOAT16_KHR,
         .BType = VK_COMPONENT_TYPE_FLOAT16_KHR,
         .CType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .ResultType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .saturatingAccumulation = false,
         .scope = VK_SCOPE_SUBGROUP_KHR,
      };
   }

   vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p) {
      *p = (VkCooperativeMatrixPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
         .MSize = 16,
         .NSize = 32,
         .KSize = 32,
         .AType = VK_COMPONENT_TYPE_FLOAT16_KHR,
         .BType = VK_COMPONENT_TYPE_FLOAT16_KHR,
         .CType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .ResultType = VK_COMPONENT_TYPE_FLOAT32_KHR,
         .saturatingAccumulation = false,
         .scope = VK_SCOPE_SUBGROUP_KHR,
      };
   }

   vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p) {
      *p = (VkCooperativeMatrixPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
         .MSize = 4,
         .NSize = 16,
         .KSize = 16,
         .AType = VK_COMPONENT_TYPE_SINT8_KHR,
         .BType = VK_COMPONENT_TYPE_SINT8_KHR,
         .CType = VK_COMPONENT_TYPE_SINT32_KHR,
         .ResultType = VK_COMPONENT_TYPE_SINT32_KHR,
         .saturatingAccumulation = false,
         .scope = VK_SCOPE_SUBGROUP_KHR,
      };
   }

   vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p) {
      *p = (VkCooperativeMatrixPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
         .MSize = 4,
         .NSize = 16,
         .KSize = 16,
         .AType = VK_COMPONENT_TYPE_UINT8_KHR,
         .BType = VK_COMPONENT_TYPE_UINT8_KHR,
         .CType = VK_COMPONENT_TYPE_UINT32_KHR,
         .ResultType = VK_COMPONENT_TYPE_UINT32_KHR,
         .saturatingAccumulation = false,
         .scope = VK_SCOPE_SUBGROUP_KHR,
      };
   }

   return vk_outarray_status(&out);
}

VKAPI_ATTR void VKAPI_CALL
panvk_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(panvk_physical_device, physical_device, physicalDevice);

   pMemoryProperties->memoryProperties.memoryHeapCount =
      physical_device->memory.heap_count;
   for (uint32_t i = 0; i < physical_device->memory.heap_count; i++) {
      pMemoryProperties->memoryProperties.memoryHeaps[i] =
          physical_device->memory.heaps[i];
   }

   pMemoryProperties->memoryProperties.memoryTypeCount =
      physical_device->memory.type_count;
   for (uint32_t i = 0; i < physical_device->memory.type_count; i++) {
      pMemoryProperties->memoryProperties.memoryTypes[i] =
          physical_device->memory.types[i];
   }

   vk_foreach_struct(sType, ext, pMemoryProperties->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: {
         VkPhysicalDeviceMemoryBudgetPropertiesEXT *p = ext;

         uint64_t used = p_atomic_read(&physical_device->memory.heap_used);
         uint64_t heap_size = physical_device->memory.heaps[0].size;

         /* From the Vulkan 1.3.278 spec:
          *
          * "heapUsage is an array of VK_MAX_MEMORY_HEAPS VkDeviceSize
          * values in which memory usages are returned, with one element
          * for each memory heap. A heap’s usage is an estimate of how
          * much memory the process is currently using in that heap."
          */
         p->heapUsage[0] = used;

         /* Set the budget at 90% of available to avoid thrashing */
         p->heapBudget[0] = vk_physical_device_heap_budget_from_system(
            &physical_device->vk, 0.9f, heap_size, used);

         /* From the Vulkan 1.3.278 spec:
          *
          * "The heapBudget and heapUsage values must be zero for array
          * elements greater than or equal to
          * VkPhysicalDeviceMemoryProperties::memoryHeapCount. The
          * heapBudget value must be non-zero for array elements less than
          * VkPhysicalDeviceMemoryProperties::memoryHeapCount."
          */
         for (unsigned i = 1; i < VK_MAX_MEMORY_HEAPS; i++) {
            p->heapBudget[i] = 0;
            p->heapUsage[i] = 0;
         }
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_CreateDevice(VkPhysicalDevice physicalDevice,
                   const VkDeviceCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   VK_FROM_HANDLE(panvk_physical_device, physical_device, physicalDevice);
   unsigned arch = pan_arch(physical_device->kmod.dev->props.gpu_id);
   VkResult result = VK_ERROR_INITIALIZATION_FAILED;

   panvk_arch_dispatch_ret(arch, create_device, result, physical_device,
                           pCreateInfo, pAllocator, pDevice);

   /* read PANVK_ANDROID_RELEASE_MODE now and keep it in the device (a
    * process-wide cache would freeze it for every later device in the same
    * process; the runner deliberately switches mode per cell). */
   if (result == VK_SUCCESS) {
      VK_FROM_HANDLE(panvk_device, device, *pDevice);

      panvk_android_release_init(device);
   }

   return result;
}

VKAPI_ATTR void VKAPI_CALL
panvk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(panvk_device, device, _device);
   struct panvk_physical_device *physical_device =
      to_panvk_physical_device(device->vk.physical);
   unsigned arch = pan_arch(physical_device->kmod.dev->props.gpu_id);

   /* stop the export-check thread and report its counters before the
    * device (and the queue cells its items point at) go away. */
   panvk_android_release_finish(device);

   panvk_arch_dispatch(arch, destroy_device, device, pAllocator);
}

static bool
unsupported_yuv_format(enum pipe_format pfmt)
{
   switch (pfmt) {
   /* 3-plane YUV 444 and 16-bit 3-plane YUV are not supported natively by
    * the HW.
    */
   case PIPE_FORMAT_Y8_U8_V8_444_UNORM:
   case PIPE_FORMAT_Y16_U16_V16_420_UNORM:
   case PIPE_FORMAT_Y16_U16_V16_422_UNORM:
   case PIPE_FORMAT_Y16_U16_V16_444_UNORM:
      return true;
   default:
      return false;
   }
}

static bool
format_is_supported(struct panvk_physical_device *physical_device,
                    const struct pan_format fmt, enum pipe_format pfmt)
{
   if (pfmt == PIPE_FORMAT_NONE)
      return false;

   if (unsupported_yuv_format(pfmt))
      return false;

   /* If the format ID is zero, it's not supported. */
   if (!fmt.hw)
      return false;

   /* Compressed formats (ID < 32) are optional. We need to check against
    * the supported formats reported by the GPU. */
   if (util_format_is_compressed(pfmt)) {
      uint32_t supported_compr_fmts =
         pan_query_compressed_formats(&physical_device->kmod.dev->props);

      if (!(BITFIELD_BIT(fmt.texfeat_bit) & supported_compr_fmts))
         return false;
   }

   return true;
}

static VkFormatFeatureFlags2
get_image_plane_format_features(struct panvk_physical_device *physical_device,
                                VkFormat format)
{
   VkFormatFeatureFlags2 features = 0;
   enum pipe_format pfmt = vk_format_to_pipe_format(format);
   const struct pan_format fmt = physical_device->formats.all[pfmt];
   unsigned arch = pan_arch(physical_device->kmod.dev->props.gpu_id);

   if (!format_is_supported(physical_device, fmt, pfmt))
      return 0;

   if (fmt.bind & PAN_BIND_SAMPLER_VIEW) {
      features |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                  VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
                  VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;

      if (arch >= 10)
         features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT;

      /* Integer formats only support nearest filtering */
      if (!util_format_is_scaled(pfmt) && !util_format_is_pure_integer(pfmt))
         features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;

      features |= VK_FORMAT_FEATURE_2_BLIT_SRC_BIT;

      if (vk_format_has_depth(format))
         features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
   }

   if (fmt.bind & PAN_BIND_RENDER_TARGET) {
      features |= VK_FORMAT_FEATURE_2_BLIT_DST_BIT;
      features |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
      features |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT;
   }

   const bool is_r64 = util_format_is_int64(util_format_description(pfmt));

   if (fmt.bind & PAN_BIND_STORAGE_IMAGE) {
      features |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;

      /* R64 does not support formatless access. */
      if (!is_r64)
         features |= VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                     VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;

      if (pfmt == PIPE_FORMAT_R32_UINT || pfmt == PIPE_FORMAT_R32_SINT ||
          pfmt == PIPE_FORMAT_R32_FLOAT || is_r64)
         features |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT;
   }

   /* R64 lacks SAMPLER_VIEW - grant transfer bits for host-visible readback. */
   if (is_r64 && (fmt.bind & PAN_BIND_STORAGE_IMAGE))
      features |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                  VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;

   if (fmt.bind & PAN_BIND_DEPTH_STENCIL)
      features |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;

   if (features != 0)
      features |= VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT;

   return features;
}

static VkFormatFeatureFlags2
get_image_format_features(struct panvk_physical_device *physical_device,
                          VkFormat format)
{
   const struct vk_format_ycbcr_info *ycbcr_info =
         vk_format_get_ycbcr_info(format);

   if (ycbcr_info == NULL)
      return get_image_plane_format_features(physical_device, format);

   if (unsupported_yuv_format(vk_format_to_pipe_format(format)))
      return 0;

   /* For multi-plane, we get the feature flags of each plane separately,
    * then take their intersection as the overall format feature flags
    */
   VkFormatFeatureFlags2 features = ~0ull;
   bool cosited_chroma = false;
   for (uint8_t plane = 0; plane < ycbcr_info->n_planes; plane++) {
      const struct vk_format_ycbcr_plane *plane_info =
         &ycbcr_info->planes[plane];
      features &=
         get_image_plane_format_features(physical_device, plane_info->format);
      if (plane_info->denominator_scales[0] > 1 ||
          plane_info->denominator_scales[1] > 1)
         cosited_chroma = true;
   }
   if (features == 0)
      return 0;

   /* Uh... We really should be able to sample from YCbCr */
   assert(features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT);
   assert(features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT);

   /* Siting is handled in the YCbCr lowering pass. */
   features |= VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT;
   if (cosited_chroma)
      features |= VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT;

   /* These aren't allowed for YCbCr formats */
   features &= ~(VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
                 VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
                 VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                 VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |
                 VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                 VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                 VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT);

   /* This is supported on all YCbCr formats */
   features |=
      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT;

   if (ycbcr_info->n_planes > 1) {
      /* DISJOINT_BIT implies that each plane has its own separate binding,
       * while SEPARATE_RECONSTRUCTION_FILTER_BIT implies that luma and chroma
       * each have their own, separate filters, so these two bits make sense
       * for multi-planar formats only.
       */
      features |= VK_FORMAT_FEATURE_2_DISJOINT_BIT;

      /* YUV texturing only support unified filtering across planes. */
      unsigned arch = pan_arch(physical_device->kmod.dev->props.gpu_id);
      if (!panvk_image_use_yuv_tex(arch, format)) {
         features |=
            VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT;
      }
   }

   return features;
}

/* Note: update nir_shader_compiler_options.max_samples when changing this. */
VkSampleCountFlags
panvk_get_sample_counts(unsigned arch, unsigned max_tib_size,
                        unsigned max_cbuf_atts, unsigned format_size)
{
   VkSampleCountFlags sample_counts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;

   unsigned max_msaa =
      pan_get_max_msaa(arch, max_tib_size, max_cbuf_atts, format_size);

   assert(max_msaa >= 4);

   if (arch >= 12)
      sample_counts |= VK_SAMPLE_COUNT_2_BIT;

   if (max_msaa >= 8)
      sample_counts |= VK_SAMPLE_COUNT_8_BIT;

   if (max_msaa >= 16)
      sample_counts |= VK_SAMPLE_COUNT_16_BIT;

   return sample_counts;
}

/* Plane descriptors have limits to how large resources they can encode, both
 * for the buffer size and for the slice-strides.
 *
 * The only mandates we have from the Vulkan spec to limit resource sizes,
 * is to use the maxImageDimension* limits, or through maxResourceSize.
 * Limiting using maxImageDimension* has application compatibility problems,
 * so let's use maxResourceSize.
 *
 * Unfortunately, this means we have to limit the *entire* resource to the
 * limit, rather than just a single image plane.
 */

VkDeviceSize
panvk_get_max_resource_size(const struct panvk_physical_device *device)
{
   const unsigned arch = pan_arch(device->kmod.dev->props.gpu_id);
   unsigned max_desc_size = u_uintN_max(arch < 11 ? 32 : 48);
   return MIN2(max_desc_size, device->memory.max_supported_va);
}

VkDeviceSize
panvk_get_max_buffer_size(const struct panvk_physical_device *device)
{
   const unsigned arch = pan_arch(device->kmod.dev->props.gpu_id);
   unsigned max_desc_size = u_uintN_max(arch < 11 ? 32 : 48);
   return MIN2(max_desc_size, device->memory.max_supported_va);
}

static VkFormatFeatureFlags2
get_image_format_sample_counts(struct panvk_physical_device *physical_device,
                               VkFormat format)
{
   unsigned arch = pan_arch(physical_device->kmod.dev->props.gpu_id);
   unsigned max_tib_size = pan_query_tib_size(physical_device->model);
   unsigned max_cbuf_atts = pan_get_max_cbufs(arch, max_tib_size);

   assert(!vk_format_is_compressed(format));

   enum pipe_format pfmt = vk_format_to_pipe_format(format);
   unsigned format_size =
      pan_format_tib_size(pfmt, physical_device->formats.blendable[pfmt].internal);

   return panvk_get_sample_counts(arch, max_tib_size, max_cbuf_atts,
                                  format_size);
}

static VkFormatFeatureFlags2
get_buffer_format_features(struct panvk_physical_device *physical_device,
                           VkFormat format)
{
   VkFormatFeatureFlags2 features = 0;
   enum pipe_format pfmt = vk_format_to_pipe_format(format);
   const struct pan_format fmt = physical_device->formats.all[pfmt];

   if (!format_is_supported(physical_device, fmt, pfmt))
      return 0;

   /* Reject sRGB formats (see
    * https://github.com/KhronosGroup/Vulkan-Docs/issues/2214).
    */
   if ((fmt.bind & PAN_BIND_VERTEX_BUFFER) && !util_format_is_srgb(pfmt))
      features |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;

   if (fmt.bind & PAN_BIND_TEXEL_BUFFER)
      features |= VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT |
                  VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
                  VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                  VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;

   if (pfmt == PIPE_FORMAT_R32_UINT || pfmt == PIPE_FORMAT_R32_SINT)
      features |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;

   return features;
}

VKAPI_ATTR void VKAPI_CALL
panvk_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice physicalDevice,
                                         VkFormat format,
                                         VkFormatProperties2 *pFormatProperties)
{
   VK_FROM_HANDLE(panvk_physical_device, physical_device, physicalDevice);
   const unsigned arch = pan_arch(physical_device->kmod.dev->props.gpu_id);

   VkFormatFeatureFlags2 tex =
      get_image_format_features(physical_device, format);
   VkFormatFeatureFlags2 buffer =
      get_buffer_format_features(physical_device, format);

   VkFormatFeatureFlags tex_legacy = vk_format_features2_to_features(tex);
   VkFormatFeatureFlags buffer_legacy =
      vk_format_features2_to_features(buffer);

   pFormatProperties->formatProperties = (VkFormatProperties){
      .linearTilingFeatures = tex_legacy,
      .optimalTilingFeatures = tex_legacy,
      .bufferFeatures = buffer_legacy,
   };

   VkFormatProperties3 *formatProperties3 =
      vk_find_struct(pFormatProperties->pNext, FORMAT_PROPERTIES_3);
   if (formatProperties3) {
      formatProperties3->linearTilingFeatures = tex;
      formatProperties3->optimalTilingFeatures = tex;
      formatProperties3->bufferFeatures = buffer;
   }

   const uint32_t plane_count = vk_format_get_plane_count(format);

   PAN_SUPPORTED_MODIFIERS(supported);
   uint64_t afbc_modifiers[ARRAY_SIZE(supported)];
   uint32_t afbc_modifier_count = 0;
   if (PANVK_DEBUG(WSI_AFBC) &&
         pan_afbc_supports_format(arch, vk_format_to_pipe_format(format))) {
      for (uint32_t mi = 0; mi < ARRAY_SIZE(supported); mi++) {
         if (drm_is_afbc(supported[mi]))
            afbc_modifiers[afbc_modifier_count++] = supported[mi];
      }
   }
   VkDrmFormatModifierPropertiesListEXT *list = vk_find_struct(
      pFormatProperties->pNext, DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT);
   if (list) {
      VkFormatFeatureFlags optimal_features =
         pFormatProperties->formatProperties.optimalTilingFeatures;
      VkFormatFeatureFlags linear_features =
         pFormatProperties->formatProperties.linearTilingFeatures;

      VK_OUTARRAY_MAKE_TYPED(VkDrmFormatModifierPropertiesEXT, out,
                              list->pDrmFormatModifierProperties,
                              &list->drmFormatModifierCount);

      if (optimal_features) {
         /* Multi-planar AFBC is not supported. */
         assert(!afbc_modifier_count || plane_count == 1);

         for (uint32_t i = 0; i < afbc_modifier_count; i++) {
            vk_outarray_append_typed(VkDrmFormatModifierPropertiesEXT, &out,
                                       mod_props)
            {
               mod_props->drmFormatModifier = afbc_modifiers[i];
               mod_props->drmFormatModifierPlaneCount = plane_count;
               mod_props->drmFormatModifierTilingFeatures = optimal_features;
            }
         }
      }

      if (linear_features) {
         vk_outarray_append_typed(VkDrmFormatModifierPropertiesEXT, &out,
                                    mod_props)
         {
            mod_props->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
            mod_props->drmFormatModifierPlaneCount = plane_count;
            mod_props->drmFormatModifierTilingFeatures = linear_features;
         }
      }
   }
   VkDrmFormatModifierPropertiesList2EXT *list2 = vk_find_struct(
      pFormatProperties->pNext, DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT);
   if (list2) {
      VkFormatFeatureFlags2 optimal_features2 = tex;
      VkFormatFeatureFlags2 linear_features2 = tex;

      VK_OUTARRAY_MAKE_TYPED(VkDrmFormatModifierProperties2EXT, out,
                              list2->pDrmFormatModifierProperties,
                              &list2->drmFormatModifierCount);

      if (optimal_features2) {
         /* Multi-planar AFBC is not supported. */
         assert(!afbc_modifier_count || plane_count == 1);

         for (uint32_t i = 0; i < afbc_modifier_count; i++) {
            vk_outarray_append_typed(VkDrmFormatModifierProperties2EXT, &out,
                                       mod_props)
            {
               mod_props->drmFormatModifier = afbc_modifiers[i];
               mod_props->drmFormatModifierPlaneCount = plane_count;
               mod_props->drmFormatModifierTilingFeatures =
                  optimal_features2;
            }
         }
      }

      if (linear_features2) {
         vk_outarray_append_typed(VkDrmFormatModifierProperties2EXT, &out,
                                    mod_props)
         {
            mod_props->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
            mod_props->drmFormatModifierPlaneCount = plane_count;
            mod_props->drmFormatModifierTilingFeatures = linear_features2;
         }
      }
   }

   VkSubpassResolvePerformanceQueryEXT *subpass_resolve_perf = vk_find_struct(
      pFormatProperties->pNext, SUBPASS_RESOLVE_PERFORMANCE_QUERY_EXT);
   if (subpass_resolve_perf) {
      /* We always resolve in a separate command instead of in HW atm. */
      subpass_resolve_perf->optimal = VK_FALSE;
   }
}

static VkResult
get_image_format_properties(struct panvk_physical_device *physical_device,
                            const VkPhysicalDeviceImageFormatInfo2 *info,
                            VkImageFormatProperties *pImageFormatProperties,
                            VkFormatFeatureFlags2 *p_feature_flags)
{
   VkFormatFeatureFlags2 format_feature_flags;
   VkExtent3D maxExtent;
   uint32_t maxMipLevels;
   uint32_t maxArraySize;
   VkSampleCountFlags sampleCounts = VK_SAMPLE_COUNT_1_BIT;
   enum pipe_format format = vk_format_to_pipe_format(info->format);

   const VkImageStencilUsageCreateInfo *stencil_usage_info =
      vk_find_struct_const(info->pNext, IMAGE_STENCIL_USAGE_CREATE_INFO);
   VkImageUsageFlags stencil_usage =
      stencil_usage_info ? stencil_usage_info->stencilUsage : info->usage;
   VkImageUsageFlags all_usage = info->usage | stencil_usage;
   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(info->format);

   if (info->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) {
      if (!physical_device->vk.supported_features.sparseBinding)
         goto unsupported;

      /*
       * Sparse only manipulates device mappings and we implement host copies on
       * host. Purely hypotetically, we could implement host copies for sparse
       * images in one of, but not limited to, the following ways:
       *
       * * submitting a device copy and immediately waiting on it
       *
       * * mirror sparse binds' modifications to device mappings on host
       *
       * * share a single address space and thus mappings between host and device
       *
       * but realistically speaking, the set of people, apps and tests in the
       * CTS that expect a driver to implement host copies on sparse images is
       * exactly empty, so let's just not bother.
       */
      if (info->usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT)
         goto unsupported;
   }

   if (info->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) {
      if (!((info->type == VK_IMAGE_TYPE_2D &&
             physical_device->vk.supported_features.sparseResidencyImage2D) ||
            (info->type == VK_IMAGE_TYPE_3D &&
             physical_device->vk.supported_features.sparseResidencyImage3D)))
         goto unsupported;

      /* Only single aspect (thus single plane) stuff is supported for now */
      if (util_bitcount(vk_format_aspects(info->format)) != 1)
         goto unsupported;

      if (info->tiling != VK_IMAGE_TILING_OPTIMAL)
         goto unsupported;

      struct panvk_sparse_block_desc sblock_desc = panvk_get_sparse_block_desc(info->type, info->format);
      if (!panvk_sparse_block_is_valid(sblock_desc))
         goto unsupported;

      VkImageUsageFlags allowed_usages =
         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
         VK_IMAGE_USAGE_SAMPLED_BIT |
         VK_IMAGE_USAGE_STORAGE_BIT |
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
         VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
      if (all_usage & ~allowed_usages)
         goto unsupported;
   }

   switch (info->tiling) {
   case VK_IMAGE_TILING_LINEAR:
   case VK_IMAGE_TILING_OPTIMAL:
      break;
   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT: {
      const VkPhysicalDeviceImageDrmFormatModifierInfoEXT *mod_info =
         vk_find_struct_const(
            info->pNext, PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT);

      /* TODO: switch to using a more generic function for checking mod support here
       * when adding new modifiers, so that this case doesn't become too big. */
      const bool can_use_afbc = 
         PANVK_DEBUG(WSI_AFBC) &&
         panvk_image_can_use_afbc(physical_device, info->format, info->usage,
                                  info->type, info->tiling, 0);
      const bool supported = (drm_is_afbc(mod_info->drmFormatModifier) && can_use_afbc) ||
         mod_info->drmFormatModifier == DRM_FORMAT_MOD_LINEAR;
      if (!supported)
         goto unsupported;

      /* The only difference between optimal and linear is currently whether
       * depth/stencil attachments are allowed on depth/stencil formats.
       * There's no reason to allow importing depth/stencil textures, so just
       * disallow it and then this annoying edge case goes away.
       */
      if (util_format_is_depth_or_stencil(format))
         goto unsupported;
      break;
   }
   default:
      /* VK_KHR_maintenance5: Physical-device-level functions can now be called
       * with any value in the valid range for a type beyond the defined
       * enumerants [...] */
      goto unsupported;
   }

   /* For the purposes of these checks, we don't care about all the extra
    * YCbCr features and we just want the intersection of features available
    * to all planes of the given format.
    */
   if (ycbcr_info == NULL) {
      format_feature_flags =
         get_image_format_features(physical_device, info->format);
   } else {
      format_feature_flags = ~0u;
      assert(ycbcr_info->n_planes > 0);
      for (uint8_t plane = 0; plane < ycbcr_info->n_planes; plane++) {
         const VkFormat plane_format = ycbcr_info->planes[plane].format;
         format_feature_flags &=
            get_image_format_features(physical_device, plane_format);
      }
   }

   if (format_feature_flags == 0)
      goto unsupported;

   if (ycbcr_info && info->type != VK_IMAGE_TYPE_2D)
      goto unsupported;

   switch (info->type) {
   case VK_IMAGE_TYPE_1D:
      maxExtent.width = 1 << 16;
      maxExtent.height = 1;
      maxExtent.depth = 1;
      maxMipLevels = 17; /* log2(maxWidth) + 1 */
      maxArraySize = 1 << 16;
      break;
   case VK_IMAGE_TYPE_2D:
      maxExtent.width = 1 << 16;
      maxExtent.height = 1 << 16;
      maxExtent.depth = 1;
      maxMipLevels = 17; /* log2(maxWidth) + 1 */
      maxArraySize = 1 << 16;
      break;
   case VK_IMAGE_TYPE_3D:
      maxExtent.width = 1 << 16;
      maxExtent.height = 1 << 16;
      maxExtent.depth = 1 << 16;
      maxMipLevels = 17; /* log2(maxWidth) + 1 */
      maxArraySize = 1;
      break;
   default:
      /* VK_KHR_maintenance5: Physical-device-level functions can now be called
       * with any value in the valid range for a type beyond the defined
       * enumerants [...] */
      goto unsupported;
   }

   if (ycbcr_info)
      maxMipLevels = 1;

   if (info->tiling == VK_IMAGE_TILING_OPTIMAL &&
       info->type == VK_IMAGE_TYPE_2D && ycbcr_info == NULL &&
       (format_feature_flags &
        (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
         VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
       !(info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
       !(all_usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
      sampleCounts |=
         get_image_format_sample_counts(physical_device, info->format);
   }

   /* From the Vulkan 1.2.199 spec:
   *
   * "VK_IMAGE_CREATE_EXTENDED_USAGE_BIT specifies that the image can be
   * created with usage flags that are not supported for the format the
   * image is created with but are supported for at least one format a
   * VkImageView created from the image can have."
   *
   * If VK_IMAGE_CREATE_EXTENDED_USAGE_BIT is set, views can be created with
   * different usage than the image so we can't always filter on usage.
   * There is one exception to this below for storage.
   */
   if (!(info->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)) {
      if (all_usage & VK_IMAGE_USAGE_SAMPLED_BIT) {
         if (!(format_feature_flags & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT)) {
            goto unsupported;
         }
      }

      if (all_usage & VK_IMAGE_USAGE_STORAGE_BIT) {
         if (!(format_feature_flags & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT)) {
            goto unsupported;
         }
      }

      if (all_usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT ||
          ((all_usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) &&
           !vk_format_is_depth_or_stencil(info->format))) {
         if (!(format_feature_flags & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT)) {
            goto unsupported;
         }
      }

      if ((all_usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
          ((all_usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) &&
           vk_format_is_depth_or_stencil(info->format))) {
         if (!(format_feature_flags &
               VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            goto unsupported;
         }
      }
   }

   *pImageFormatProperties = (VkImageFormatProperties){
      .maxExtent = maxExtent,
      .maxMipLevels = maxMipLevels,
      .maxArrayLayers = maxArraySize,
      .sampleCounts = sampleCounts,
      .maxResourceSize = panvk_get_max_resource_size(physical_device),
   };

   if (p_feature_flags)
      *p_feature_flags = format_feature_flags;

   return VK_SUCCESS;
unsupported:
   *pImageFormatProperties = (VkImageFormatProperties){
      .maxExtent = {0, 0, 0},
      .maxMipLevels = 0,
      .maxArrayLayers = 0,
      .sampleCounts = 0,
      .maxResourceSize = 0,
   };

   return VK_ERROR_FORMAT_NOT_SUPPORTED;
}

static VkResult
panvk_get_external_image_format_properties(
   const struct panvk_physical_device *physical_device,
   const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
   VkExternalMemoryHandleTypeFlagBits handleType,
   VkExternalMemoryProperties *external_properties)
{
   const VkExternalMemoryHandleTypeFlags supported_handle_types =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

   if (!(handleType & supported_handle_types)) {
      return panvk_errorf(physical_device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                          "VkExternalMemoryTypeFlagBits(0x%x) unsupported",
                          handleType);
   }

   /* pan_image_layout_init requires 2D for explicit layout */
   if (pImageFormatInfo->type != VK_IMAGE_TYPE_2D) {
      return panvk_errorf(
         physical_device, VK_ERROR_FORMAT_NOT_SUPPORTED,
         "VkExternalMemoryTypeFlagBits(0x%x) unsupported for VkImageType(%d)",
         handleType, pImageFormatInfo->type);
   }

   /* There is no restriction on opaque fds.  But for dma-bufs, we want to
    * make sure vkGetImageSubresourceLayout can be used to query the image
    * layout of an exported dma-buf.  We also want to make sure
    * VkImageDrmFormatModifierExplicitCreateInfoEXT can be used to specify the
    * image layout of an imported dma-buf.  These add restrictions on the
    * image tilings.
    */
   VkExternalMemoryFeatureFlags features = 0;
   if (handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
       pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      features |= VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                  VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
   } else if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR) {
      features |= VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
   }

   if (!features) {
      return panvk_errorf(
         physical_device, VK_ERROR_FORMAT_NOT_SUPPORTED,
         "VkExternalMemoryTypeFlagBits(0x%x) unsupported for VkImageTiling(%d)",
         handleType, pImageFormatInfo->tiling);
   }

   *external_properties = (VkExternalMemoryProperties){
      .externalMemoryFeatures = features,
      .exportFromImportedHandleTypes = supported_handle_types,
      .compatibleHandleTypes = supported_handle_types,
   };

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *base_info,
   VkImageFormatProperties2 *base_props)
{
   VK_FROM_HANDLE(panvk_physical_device, physical_device, physicalDevice);
   const VkImageStencilUsageCreateInfo *stencil_usage_info = NULL;
   const VkPhysicalDeviceExternalImageFormatInfo *external_info = NULL;
   const VkPhysicalDeviceImageViewImageFormatInfoEXT *image_view_info = NULL;
   VkExternalImageFormatProperties *external_props = NULL;
   VkFilterCubicImageViewImageFormatPropertiesEXT *cubic_props = NULL;
   VkFormatFeatureFlags2 format_feature_flags;
   VkHostImageCopyDevicePerformanceQuery *hic_props = NULL;
   VkSamplerYcbcrConversionImageFormatProperties *ycbcr_props = NULL;
   VkResult result;

   result = get_image_format_properties(physical_device, base_info,
                                        &base_props->imageFormatProperties,
                                        &format_feature_flags);
   if (result != VK_SUCCESS)
      return result;

   /* Extract input structs */
   vk_foreach_struct_const(sType, s, base_info->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO:
         stencil_usage_info = s;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO:
         external_info = s;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_IMAGE_FORMAT_INFO_EXT:
         image_view_info = s;
         break;
      default:
         break;
      }
   }

   /* Extract output structs */
   vk_foreach_struct(sType, s, base_props->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES:
         external_props = s;
         break;
      case VK_STRUCTURE_TYPE_FILTER_CUBIC_IMAGE_VIEW_IMAGE_FORMAT_PROPERTIES_EXT:
         cubic_props = s;
         break;
      case VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY:
         hic_props = s;
         break;
      case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES:
         ycbcr_props = s;
         break;
      default:
         break;
      }
   }

   /* From the Vulkan 1.0.42 spec:
    *
    * If handleType is 0, vkGetPhysicalDeviceImageFormatProperties2 will
    * behave as if VkPhysicalDeviceExternalImageFormatInfo was not
    * present and VkExternalImageFormatProperties will be ignored.
    */
   if (external_info && external_info->handleType != 0) {
      VkExternalImageFormatProperties fallback_external_props;

      if (!external_props) {
         memset(&fallback_external_props, 0, sizeof(fallback_external_props));
         external_props = &fallback_external_props;
      }

      if (external_info->handleType ==
          VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) {
         result = vk_android_get_ahb_image_properties(physicalDevice, base_info,
                                                      base_props);
      } else {
         result = panvk_get_external_image_format_properties(
            physical_device, base_info, external_info->handleType,
            &external_props->externalMemoryProperties);
      }
      if (result != VK_SUCCESS)
         goto fail;

      /* pan_image_layout_init requirements for explicit layout */
      base_props->imageFormatProperties.maxMipLevels = 1;
      base_props->imageFormatProperties.maxArrayLayers = 1;
      base_props->imageFormatProperties.sampleCounts = 1;
   }

   if (cubic_props) {
      /* note: blob only allows cubic filtering for 2D and 2D array views
       * its likely we can enable it for 1D and CUBE, needs testing however
       */
      if ((image_view_info->imageViewType == VK_IMAGE_VIEW_TYPE_2D ||
           image_view_info->imageViewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY) &&
          (format_feature_flags &
           VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT)) {
         cubic_props->filterCubic = true;
         cubic_props->filterCubicMinmax = true;
      } else {
         cubic_props->filterCubic = false;
         cubic_props->filterCubicMinmax = false;
      }
   }

   if (hic_props) {
      VkImageUsageFlags stencil_usage = stencil_usage_info ?
         stencil_usage_info->stencilUsage : base_info->usage;

      /* We don't support AFBC for images used for host transfer. So, if an
       * image could have been tiled as AFBC if it weren't for host transfer,
       * report suboptimal access. */
      VkImageUsageFlags usage = base_info->usage | stencil_usage;
      usage &= ~VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
      bool can_use_afbc = panvk_image_can_use_afbc(
         physical_device, base_info->format, usage, base_info->type,
         base_info->tiling, base_info->flags);
      hic_props->optimalDeviceAccess = !can_use_afbc;

      /* FIXME: we only support host transfer with certain modifiers and for now
       * there's no easy way to know whether the presence of HOST_TRANSFER will
       * be the thing that causes the modifier to be filtered out, and thus
       * causing a difference in memory layout.
       *
       * See https://gitlab.freedesktop.org/panfrost/mesa/-/issues/281 for
       * details.
       */
      hic_props->identicalMemoryLayout = false;
   }

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(base_info->format);
   const unsigned plane_count =
      vk_format_get_plane_count(base_info->format);

   /* From the Vulkan 1.3.259 spec, VkImageCreateInfo:
    *
    * VUID-VkImageCreateInfo-imageCreateFormatFeatures-02260
    *
    * "If format is a multi-planar format, and if imageCreateFormatFeatures
    * (as defined in Image Creation Limits) does not contain
    * VK_FORMAT_FEATURE_2_DISJOINT_BIT, then flags must not contain
    * VK_IMAGE_CREATE_DISJOINT_BIT"
    *
    * This is satisfied trivially because we support DISJOINT on all
    * multi-plane formats.  Also,
    *
    * VUID-VkImageCreateInfo-format-01577
    *
    * "If format is not a multi-planar format, and flags does not include
    * VK_IMAGE_CREATE_ALIAS_BIT, flags must not contain
    * VK_IMAGE_CREATE_DISJOINT_BIT"
    */
   if (plane_count == 1 &&
       !(base_info->flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
       (base_info->flags & VK_IMAGE_CREATE_DISJOINT_BIT))
      goto fail;

   if (ycbcr_info &&
       ((base_info->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (base_info->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)))
      goto fail;

   if ((base_info->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
       (base_info->usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT))
      goto fail;

   if (ycbcr_props)
      ycbcr_props->combinedImageSamplerDescriptorCount = 1;

   return VK_SUCCESS;

fail:
   if (result == VK_ERROR_FORMAT_NOT_SUPPORTED) {
      /* From the Vulkan 1.0.42 spec:
       *
       * If the combination of parameters to
       * vkGetPhysicalDeviceImageFormatProperties2 is not supported by
       * the implementation for use in vkCreateImage, then all members of
       * imageFormatProperties will be filled with zero.
       */
      base_props->imageFormatProperties = (VkImageFormatProperties){};
   }

   return result;
}

VKAPI_ATTR void VKAPI_CALL
panvk_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount, VkSparseImageFormatProperties2 *pProperties)
{
   VK_OUTARRAY_MAKE_TYPED(VkSparseImageFormatProperties2, out, pProperties, pPropertyCount);

   VkPhysicalDeviceImageFormatInfo2 img_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .format = pFormatInfo->format,
      .type = pFormatInfo->type,
      .tiling = pFormatInfo->tiling,
      .usage = pFormatInfo->usage,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
               VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
   };
   VkImageFormatProperties2 img_props = {};
   if (panvk_GetPhysicalDeviceImageFormatProperties2(physicalDevice, &img_info, &img_props) != VK_SUCCESS)
      return;

   if (!(img_props.imageFormatProperties.sampleCounts & pFormatInfo->samples))
      return;

   /*
    * We don't support multisampled sparse partially-resident images for now.
    * Weirdly enough, banning it the obvious way by making
    * get_image_format_properties report sampleCounts of 1 when flags includes
    * SPARSE_RESIDENCY causes "required sample counts not supported" CTS fails,
    * so we ban them here.
    */
   if (pFormatInfo->samples != 1)
      return;

   vk_outarray_append_typed(VkSparseImageFormatProperties2, &out, prop) {
      prop->properties = panvk_get_sparse_image_fmt_props(pFormatInfo->type, pFormatInfo->format);
   }
}

VKAPI_ATTR void VKAPI_CALL
panvk_GetPhysicalDeviceExternalBufferProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalBufferInfo *pExternalBufferInfo,
   VkExternalBufferProperties *pExternalBufferProperties)
{
   if (pExternalBufferInfo->handleType ==
       VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) {
      vk_android_get_ahb_buffer_properties(physicalDevice, pExternalBufferInfo,
                                           pExternalBufferProperties);
      return;
   }

   const VkExternalMemoryHandleTypeFlags supported_handle_types =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

   /* From the Vulkan 1.3.298 spec:
    *
    * compatibleHandleTypes must include at least handleType.
    */
   VkExternalMemoryHandleTypeFlags handle_types =
      pExternalBufferInfo->handleType;
   VkExternalMemoryFeatureFlags features = 0;
   if (pExternalBufferInfo->handleType & supported_handle_types) {
      handle_types |= supported_handle_types;
      features |= VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                  VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
   }

   pExternalBufferProperties->externalMemoryProperties =
      (VkExternalMemoryProperties){
         .externalMemoryFeatures = features,
         .exportFromImportedHandleTypes = handle_types,
         .compatibleHandleTypes = handle_types,
      };
}


#ifdef PANVK_KBASE_DIAG
/* ==========================================================================
 * step 1d (CPU account). Appended at the end of this file on purpose:
 * see the note in panvk_physical_device.h -- with the switch off not one line
 * moves and not one byte of the compiled object changes.
 * ========================================================================== */
#include "vk_common_entrypoints.h"
#include "vk_semaphore.h"
/* wsi_QueuePresentKHR()/wsi_AcquireNextImageKHR() have no hand-written
 * declaration anywhere; the generated wsi entrypoint header is where their
 * exact prototypes live. */
#include "wsi_common_entrypoints.h"

/* ----------------------------------------------------------- A: API entries
 * panvk leaves these entrypoints to the runtime: vkQueueSubmit/WaitForFences/
 * WaitSemaphores/GetFenceStatus resolve to vk_common_* (the dispatch table is
 * built by vk_device_dispatch_table_from_entrypoints() and the weak panvk_*
 * slots are NULL), and present/acquire resolve to the WSI table.  A strong
 * definition here is picked up by exactly that machinery -- which is why the
 * instrumentation needs no edit in the shared runtime.  GetQueryPoolResults and
 * Begin/EndCommandBuffer are implemented per arch and are instrumented at their
 * own definitions instead (csf/panvk_vX_cmd_buffer.c, panvk_vX_query_pool.c).
 * ------------------------------------------------------------------------- */
static uint64_t g_m412_ev_n[PANVK_M412_EV_COUNT];
static uint64_t g_m412_ev_ns[PANVK_M412_EV_COUNT];
static uint64_t g_m412_ev_last_n[PANVK_M412_EV_COUNT];
static uint64_t g_m412_ev_last_ns[PANVK_M412_EV_COUNT];

static const char *const g_m412_ev_name[PANVK_M412_EV_COUNT] = {
   "submit",  "sub2", "wfen", "wsem", "gfen",
   "gqry", "pres", "acq",  "begin",   "end",
};

/* the submit-path account. Declared here because panvk_m412_api_enter()
 * below starts a call's account; the implementation is appended at the end of
 * the file with the other line printers. */
static uint64_t g_m419_seg_ns[PANVK_M419_SEG_COUNT];
static uint64_t g_m419_calls, g_m419_total_ns, g_m419_submits;
static uint64_t g_m419_last_tick_ns;
static uint64_t g_m419_clock_ns = 25;   /* calibrated cost of one clock read */
/* Instrumentation overhead: every measured segment pays for one extra
 * os_time_get_nano() at its end, while the whole call pays for one.  In a proot
 * container that call is a ptrace-trapped syscall (~2 us), so a 5-segment
 * submit accumulates ~4 x (segments - calls) x cost of phantom time on top of
 * its real duration.  The cost is calibrated in-process at every tick and
 * subtracted, and both the raw and the corrected residue are printed, so the
 * number can never silently depend on how expensive the clock is. */
static uint64_t g_m419_overhead_units;
/* The per-tick snapshot must be consistent: the pieces and the total are
 * updated from the submit path while the 5 s thread reads them, and exchanging
 * seven counters plus the total one by one leaves a window in which a submit
 * lands between two reads and the sum no longer matches the total.  The lock is
 * only taken in this diagnostic build. */
static pthread_mutex_t g_m419_lock = PTHREAD_MUTEX_INITIALIZER;

static _Thread_local uint64_t g_m419_t0;        /* outermost API entry */
static _Thread_local uint64_t g_m419_parts;     /* segments booked since then */
static _Thread_local uint64_t g_m419_wait_ns;   /* wait segment of this call */
static _Thread_local uint64_t g_m419_slot_ns;   /* slot segment of this call */
/* Only an API call that really reached our driver_submit is accounted, so
 * vkWaitSemaphores/vkAcquireNextImage etc. do not dilute the per-call numbers. */
static _Thread_local bool g_m419_had_submit;
static _Thread_local uint64_t g_m419_marks;     /* measured segments, this call */

#define M419_MAX_THREADS 8

static struct {
   unsigned long tid;
   char name[24];
   uint64_t n;
} g_m419_threads[M419_MAX_THREADS];
static unsigned g_m419_threads_n;
static pthread_mutex_t g_m419_threads_lock = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local int g_m419_tslot = -1;

/* the wait segment split by sync-object kind (see the block in
 * panvk_physical_device.h). `ns` is added for a homogeneous wait set only;
 * `objs` counts every wait object of every submit. */
static uint64_t g_m419_wait_kind_ns[PANVK_M419_WAIT_BUCKETS];
static uint64_t g_m419_wait_kind_calls[PANVK_M419_WAIT_BUCKETS];
static uint64_t g_m419_wait_kind_objs[PANVK_M419_WAIT_KIND_COUNT];

/* Per-thread stack of entry instants.  A nested instrumented entry (present ->
 * QueueSubmit2 through the dispatch table) is deliberately not recorded on its
 * own: the outer item then contains it, so the sum over the ten items stays a
 * bound on the wall clock instead of double-counting. */
#define M412_MAX_DEPTH 8
static _Thread_local uint64_t g_m412_ev_t0[M412_MAX_DEPTH];
static _Thread_local int g_m412_ev_depth;

void
panvk_m412_api_enter(void)
{
   if (g_m412_ev_depth < M412_MAX_DEPTH)
      g_m412_ev_t0[g_m412_ev_depth] = os_time_get_nano();
   if (g_m412_ev_depth == 0) {
      /* a new outermost API call -- start its submit account here, so
       * the "runtime" piece has a start stamp to subtract. */
      g_m419_t0 = g_m412_ev_t0[0];
      g_m419_parts = 0;
      g_m419_wait_ns = 0;
      g_m419_slot_ns = 0;
      g_m419_had_submit = false;
      g_m419_marks = 0;
   }
   g_m412_ev_depth++;
}

void
panvk_m412_api_leave(unsigned ev)
{
   if (g_m412_ev_depth <= 0) {
      /* Unbalanced (an entry that returned without its epilogue): never let the
       * depth go negative, that would silently disable the whole account. */
      g_m412_ev_depth = 0;
      return;
   }
   g_m412_ev_depth--;
   if (g_m412_ev_depth != 0 || g_m412_ev_t0[0] == 0)
      return;
   const uint64_t now = os_time_get_nano();

   __atomic_add_fetch(&g_m412_ev_ns[ev], now - g_m412_ev_t0[0],
                      __ATOMIC_RELAXED);
   __atomic_add_fetch(&g_m412_ev_n[ev], 1, __ATOMIC_RELAXED);
   g_m412_ev_t0[0] = 0;
   panvk_m419_submit_api_account(now);
}

/* The seven entries panvk does not define (signatures are the ones in the
 * generated panvk_entrypoints.h, where they are weak: here they are strong, so
 * the arch-independent panvk_device_entrypoints table picks them instead of
 * leaving the slot NULL for the common fallback). */
VKAPI_ATTR VkResult VKAPI_CALL
panvk_QueueSubmit(VkQueue queue, uint32_t submitCount,
                  const VkSubmitInfo *pSubmits, VkFence fence)
{
   M412_EV_PROLOGUE(PANVK_M412_EV_QUEUE_SUBMIT);
   VkResult result = vk_common_QueueSubmit(queue, submitCount, pSubmits, fence);
   return M412_EV_RET(PANVK_M412_EV_QUEUE_SUBMIT, result);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_QueueSubmit2(VkQueue queue, uint32_t submitCount,
                   const VkSubmitInfo2 *pSubmits, VkFence fence)
{
   M412_EV_PROLOGUE(PANVK_M412_EV_QUEUE_SUBMIT2);
   VkResult result = vk_common_QueueSubmit2(queue, submitCount, pSubmits, fence);
   return M412_EV_RET(PANVK_M412_EV_QUEUE_SUBMIT2, result);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_WaitForFences(VkDevice device, uint32_t fenceCount,
                    const VkFence *pFences, VkBool32 waitAll, uint64_t timeout)
{
   M412_EV_PROLOGUE(PANVK_M412_EV_WAIT_FENCES);
   M421_TL_APPWAIT_ENTER(PANVK_M421_APPWAIT_FENCES,
                         fenceCount ? (uint64_t)(uintptr_t)pFences[0] : 0, 0);
   VkResult result =
      vk_common_WaitForFences(device, fenceCount, pFences, waitAll, timeout);
   M421_TL_APPWAIT_EXIT(PANVK_M421_APPWAIT_FENCES, (uint64_t)result);
   return M412_EV_RET(PANVK_M412_EV_WAIT_FENCES, result);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_WaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo *pWaitInfo,
                     uint64_t timeout)
{
   M412_EV_PROLOGUE(PANVK_M412_EV_WAIT_SEMAPHORES);
   /* The timeline records the sync object, not the handle, so a wait can be
    * joined with the submit that publishes the same object. */
   const uint64_t obj = pWaitInfo->semaphoreCount
                           ? (uint64_t)(uintptr_t)vk_semaphore_get_active_sync(
                                vk_semaphore_from_handle(pWaitInfo->pSemaphores[0]))
                           : 0;
   const uint64_t val = pWaitInfo->semaphoreCount ? pWaitInfo->pValues[0] : 0;

   M421_TL_APPWAIT_ENTER(PANVK_M421_APPWAIT_SEMAPHORES, obj, val);
   VkResult result = vk_common_WaitSemaphores(device, pWaitInfo, timeout);
   M421_TL_APPWAIT_EXIT(PANVK_M421_APPWAIT_SEMAPHORES, (uint64_t)result);
   return M412_EV_RET(PANVK_M412_EV_WAIT_SEMAPHORES, result);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_GetSemaphoreCounterValue(VkDevice device, VkSemaphore semaphore,
                               uint64_t *pValue)
{
   const uint64_t obj =
      (uint64_t)(uintptr_t)vk_semaphore_get_active_sync(
         vk_semaphore_from_handle(semaphore));

   M421_TL_APPWAIT_ENTER(PANVK_M421_APPWAIT_COUNTER, obj, pValue ? *pValue : 0);
   VkResult result =
      vk_common_GetSemaphoreCounterValue(device, semaphore, pValue);
   M421_TL_APPWAIT_EXIT(PANVK_M421_APPWAIT_COUNTER, (uint64_t)result);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_GetFenceStatus(VkDevice device, VkFence fence)
{
   M412_EV_PROLOGUE(PANVK_M412_EV_GET_FENCE_STATUS);
   VkResult result = vk_common_GetFenceStatus(device, fence);
   return M412_EV_RET(PANVK_M412_EV_GET_FENCE_STATUS, result);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *pPresentInfo)
{
   M412_EV_PROLOGUE(PANVK_M412_EV_QUEUE_PRESENT);
#ifdef PANVK_KBASE_DIAG
   panvk_kbase_diag_present_inc();
#endif
   M421_TL(PANVK_M421_TL_PRESENT, 0, 0, 0);
   VkResult result = wsi_QueuePresentKHR(queue, pPresentInfo);
   return M412_EV_RET(PANVK_M412_EV_QUEUE_PRESENT, result);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_AcquireNextImageKHR(VkDevice device, VkSwapchainKHR swapchain,
                          uint64_t timeout, VkSemaphore semaphore,
                          VkFence fence, uint32_t *pImageIndex)
{
   M412_EV_PROLOGUE(PANVK_M412_EV_ACQUIRE_NEXT_IMAGE);
   VkResult result = wsi_AcquireNextImageKHR(device, swapchain, timeout,
                                             semaphore, fence, pImageIndex);
   return M412_EV_RET(PANVK_M412_EV_ACQUIRE_NEXT_IMAGE, result);
}

/* --------------------------------------------------------- B: progress waits */
static uint64_t g_m412_pw_fast, g_m412_pw_slow;   /* panvk_kbase_wait_target */
static uint64_t g_m412_pwq_fast, g_m412_pwq_slow; /* kbase_progress_wait */
static uint64_t g_m412_hist[5];   /* <50us, <200us, <1ms, <5ms, >=5ms */ static uint64_t g_m412_pw_event, g_m412_pw_timeout;
static uint64_t g_m412_hist_miss; /* slow, but no CPU<->GPU offset yet */
static uint64_t g_m412_hist_nosq; /* slow, but not this thread's progress wait */
/* Last-value snapshots: every number on the line is a per-window delta. */
static uint64_t g_m412_pwlast[4], g_m412_histlast[9]; /* 0..4 hist, 5 miss, 6 nosq, 7 pw_event, 8 pw_timeout */
static _Thread_local bool g_m412_wt_slow;
static _Thread_local bool g_m412_pw_fresh;
static _Thread_local bool g_m412_wt_fresh_pw;

void
panvk_m412_wt_prologue(const void *ks, const volatile uint64_t *cell,
                       uint64_t target)
{
   const bool fast =
      target == 0 ||
      panvk_kbase_wait_read((const struct panvk_kbase_sync *)ks, cell) >= target;

   g_m412_wt_slow = !fast;
   /* Consume "this wait is kbase_progress_wait()'s own wait": only then is the
    * per-subqueue timestamp block the block of THIS wait. */
   g_m412_wt_fresh_pw = g_m412_pw_fresh;
   g_m412_pw_fresh = false;
   if (fast)
      __atomic_add_fetch(&g_m412_pw_fast, 1, __ATOMIC_RELAXED);
   else
      __atomic_add_fetch(&g_m412_pw_slow, 1, __ATOMIC_RELAXED);
}

bool
panvk_m412_wait_was_slow(void)
{
   return g_m412_wt_slow;
}

void
panvk_m412_pw_prologue(struct vk_device *device, const void *sync,
                       const volatile uint64_t *cell, uint64_t target)
{
   bool fast = target == 0;

   if (!fast) {
      if (sync != NULL) {
         uint64_t v = 0;

         fast = vk_sync_get_value(device, (struct vk_sync *)sync, &v) ==
                   VK_SUCCESS &&
                v >= target;
      } else {
         fast = *cell >= target;
      }
   }
   if (fast)
      __atomic_add_fetch(&g_m412_pwq_fast, 1, __ATOMIC_RELAXED);
   else
      __atomic_add_fetch(&g_m412_pwq_slow, 1, __ATOMIC_RELAXED);
   g_m412_pw_fresh = true;
}

/* The latency the task asks for: from the instant the GPU wrote the completion
 * cell (`tc`, the last of the five timestamps the wrapper stores into the group
 * sync object) to the instant this thread noticed.  `tc` is a GPU timestamp, so
 * it is translated with the KBASE_IOCTL_GET_CPU_GPU_TIMEINFO offset sampled by
 * the 5 s thread.  A negative latency (clock noise) lands in bucket 0. */
void
panvk_m412_hist_sample(uint64_t t_cpu, uint64_t tc_gpu)
{
   int64_t off = 0;
   unsigned b;

   /* The per-subqueue timestamp block is THIS wait's block only when the wait
    * came from kbase_progress_wait(), which sets the subqueue right before
    * entering.  vkWaitForFences reaches the same function without a fresh
    * subqueue, so reading that block would attribute the fence to whichever
    * subqueue the last progress wait touched: count those separately instead of
    * feeding a possibly mis-attributed sample into the histogram. */
   if (!g_m412_wt_fresh_pw) {
      __atomic_add_fetch(&g_m412_hist_nosq, 1, __ATOMIC_RELAXED);
      return;
   }
   if (tc_gpu == 0 || !pan_kmod_kbase_diag_cg_offset(&off)) {
      __atomic_add_fetch(&g_m412_hist_miss, 1, __ATOMIC_RELAXED);
      return;
   }

   const int64_t lat = (int64_t)t_cpu - (int64_t)tc_gpu - off;

   if (lat < 50000)
      b = 0;
   else if (lat < 200000)
      b = 1;
   else if (lat < 1000000)
      b = 2;
   else if (lat < 5000000)
      b = 3;
   else
      b = 4;
   __atomic_add_fetch(&g_m412_hist[b], 1, __ATOMIC_RELAXED);
}

/* -------------------------------------------------------------- C: gpu_busy */
/* step C: the union bitmap lives in ONE GPU timestamp domain. A
 * process has two live kmod devices (the enumeration probe and the real one),
 * and merging both domains into one bitmap anchored on whichever interval
 * arrived first put the other device's intervals at a bogus offset:
 * busy_ms=8192 over_span=2514 -> 163.9%. Task C allows either
 * "per device" or "main device only"; this is "main device only", because the
 * append-only rule above forbids rewriting the existing bitmap (that would move
 * lines) and because the probe device never reaches the submit path. If that
 * ever stops being true, `other_dev_iv` goes non-zero in the line and the
 * choice is falsified on the spot. The device chosen is the first one that
 * reports a wrapper interval. */
static const void *g_m412_main_dev;
static uint64_t g_m412_other_iv;

bool
panvk_m412_busy_on(void)
{
   return true;
}

void
panvk_m412_busy_add(const void *dev, uint64_t t0, uint64_t t1)
{
   const void *main_dev = __atomic_load_n(&g_m412_main_dev, __ATOMIC_RELAXED);

   if (main_dev == NULL) {
      __atomic_compare_exchange_n(&g_m412_main_dev, &main_dev, dev, false,
                                  __ATOMIC_RELAXED, __ATOMIC_RELAXED);
      main_dev = __atomic_load_n(&g_m412_main_dev, __ATOMIC_RELAXED);
   }
   if (main_dev != dev) {
      __atomic_add_fetch(&g_m412_other_iv, 1, __ATOMIC_RELAXED);
      return;
   }
   panvk_kbase_diag_busy_add(t0, t1);
}

uint64_t
panvk_m412_other_iv(void)
{
   return __atomic_load_n(&g_m412_other_iv, __ATOMIC_RELAXED);
}

/* over_span>0 means intervals fell off the 1 ms grid, so this window's union is
 * not a measurement: say SAT instead of a number that reads like data. */
const char *
panvk_m412_busy_str(double pct, uint64_t dropped)
{
   static char buf[32];

   if (dropped > 0)
      snprintf(buf, sizeof(buf), "SAT(over=%" PRIu64 ")", dropped);
   else
      snprintf(buf, sizeof(buf), "%.1f%%", pct);
   return buf;
}

/* ---------------------------------------------------------- the line */
static uint64_t g_m412_cpu_last_ns;
static bool g_m412_cpu_first = true;

/* Every counter becomes a per-window delta here; `first` only snapshots the
 * baselines (the first tick reports nothing, see below). */
static void
m412_take_deltas(uint64_t pw[4], uint64_t hist[9], bool first)
{
   const uint64_t pwc[4] = {
      __atomic_load_n(&g_m412_pw_fast, __ATOMIC_RELAXED),
      __atomic_load_n(&g_m412_pw_slow, __ATOMIC_RELAXED),
      __atomic_load_n(&g_m412_pwq_fast, __ATOMIC_RELAXED),
      __atomic_load_n(&g_m412_pwq_slow, __ATOMIC_RELAXED),
   };
   const uint64_t hc[9] = {
      __atomic_load_n(&g_m412_hist[0], __ATOMIC_RELAXED),
      __atomic_load_n(&g_m412_hist[1], __ATOMIC_RELAXED),
      __atomic_load_n(&g_m412_hist[2], __ATOMIC_RELAXED),
      __atomic_load_n(&g_m412_hist[3], __ATOMIC_RELAXED),
      __atomic_load_n(&g_m412_hist[4], __ATOMIC_RELAXED),
      __atomic_load_n(&g_m412_hist_miss, __ATOMIC_RELAXED),
      __atomic_load_n(&g_m412_hist_nosq, __ATOMIC_RELAXED), __atomic_load_n(&g_m412_pw_event, __ATOMIC_RELAXED), __atomic_load_n(&g_m412_pw_timeout, __ATOMIC_RELAXED),
   };

   for (unsigned i = 0; i < 4; i++) {
      pw[i] = first ? 0 : pwc[i] - g_m412_pwlast[i];
      g_m412_pwlast[i] = pwc[i];
   }
   for (unsigned i = 0; i < 9; i++) {
      hist[i] = first ? 0 : hc[i] - g_m412_histlast[i];
      g_m412_histlast[i] = hc[i];
   }
}

void
panvk_kbase_diag_cpu_line(char *buf, size_t len)
{
   const uint64_t now = os_time_get_nano();
   int64_t cg_off = 0;
   const bool cg_ok = pan_kmod_kbase_diag_cg_offset(&cg_off);
   uint64_t pw[4], hist[9], hsum = 0, torn;
   double ms_sum = 0.0;
   double win_s;
   size_t off;

   /* First call: anchor the window and snapshot every counter.  os_time_get_nano()
    * is absolute CLOCK_MONOTONIC, so it must not be used as the window length
    * (PITFALLS 103) -- and the anchor has to be stored here, because a
    * "last == 0 -> skipped" rule would skip every later tick as well. */
   if (g_m412_cpu_first) {
      g_m412_cpu_first = false;
      g_m412_cpu_last_ns = now;
      for (unsigned i = 0; i < PANVK_M412_EV_COUNT; i++) {
         g_m412_ev_last_n[i] = __atomic_load_n(&g_m412_ev_n[i], __ATOMIC_RELAXED);
         g_m412_ev_last_ns[i] = __atomic_load_n(&g_m412_ev_ns[i], __ATOMIC_RELAXED);
      }
      m412_take_deltas(pw, hist, true);
      snprintf(buf, len, "first tick: window anchored, counters snapshotted");
      return;
   }

   win_s = (double)(now - g_m412_cpu_last_ns) / 1e9;
   /* Same rule as the line: shorter than a second is not a tick, and the
    * window must not be consumed or the real tick loses it. */
   if (win_s < 1.0) {
      snprintf(buf, len, "skipped (window %.0f ms < 1 s)", win_s * 1000.0);
      return;
   }
   g_m412_cpu_last_ns = now;
   m412_take_deltas(pw, hist, false);

   off = (size_t)snprintf(buf, len, "win_ms=%.0f ", win_s * 1000.0);
   for (unsigned i = 0; i < PANVK_M412_EV_COUNT && off + 64 < len; i++) {
      const uint64_t n = __atomic_load_n(&g_m412_ev_n[i], __ATOMIC_RELAXED);
      const uint64_t ns = __atomic_load_n(&g_m412_ev_ns[i], __ATOMIC_RELAXED);
      const uint64_t dn = n - g_m412_ev_last_n[i];
      const uint64_t dns = ns - g_m412_ev_last_ns[i];

      g_m412_ev_last_n[i] = n;
      g_m412_ev_last_ns[i] = ns;
      ms_sum += (double)dns / 1e6;
      off += (size_t)snprintf(buf + off, len - off, "%s=%" PRIu64
                              "(%.1f/s %.0fms) ",
                              g_m412_ev_name[i], dn, (double)dn / win_s,
                              (double)dns / 1e6);
   }

   /* The ten items are *outermost* wall times summed over every thread, so the
    * task's bound is win_ms * (number of API threads).  sum_ms is exact; the
    * per-item ms above are rounded to 1 ms to keep this line under 420 chars. */
   for (unsigned i = 0; i < 5; i++)
      hsum += hist[i];
   /* Whatever is left of this window's slow progress waits produced no usable
    * histogram sample (the m309 record was torn or the subqueue unknown):
    * derived by subtraction, so the histogram's coverage is checkable from this
    * one line (pw_slow ~= hist_sum + hm + hn + ht). */
   torn = pw[1] > hsum + hist[5] + hist[6]
             ? pw[1] - (hsum + hist[5] + hist[6])
             : 0;

   snprintf(buf + off, len > off ? len - off : 0,
            "sum=%.1f pw_fast=%" PRIu64 " pw_slow=%" PRIu64
            " pw_event=%" PRIu64 " pw_timeout=%" PRIu64 " pw_rest=%" PRIu64 " pwqf=%" PRIu64 " pwqs=%" PRIu64
            " hist=[%" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
            "] hm=%" PRIu64 " ht=%" PRIu64 " hn=%" PRIu64
            " cg_us=%" PRId64 "%s sp=%" PRIu64,
            ms_sum, pw[0], pw[1], hist[7], hist[8],
            (pw[1] > hist[7] + hist[8]) ? pw[1] - hist[7] - hist[8] : 0, pw[2], pw[3], hist[0], hist[1], hist[2], hist[3], hist[4],
            hist[5], torn, hist[6], cg_off, cg_ok ? "" : "(none)",
            pan_kmod_kbase_diag_cg_spread_us());
}
#endif /* PANVK_KBASE_DIAG */

/* ==========================================================================
 * step 2-cap: process-wide VkImage histogram, the descriptor-set ->
 * VkImageView shadow map and the NIR discard census.
 *
 * Appended at the end of the file for the reason spelled out in
 * panvk_physical_device.h: appending keeps every existing line number, so a
 * build without -DPANVK_KBASE_DIAG is byte-identical.
 *
 * Everything here is called from the driver's own threads:
 * panvk_m412_cap_note_image() <- panvk_image_init() (any thread)
 * panvk_m412_cap_note_iview() <- descriptor writes (any thread)
 * panvk_m412_cap_note_nir() <- panvk_compile_nir() (any thread)
 * panvk_m412_cap_lookup_iview()<- the capture draw hook (recording thread)
 * so the tables are guarded by one mutex. The lock order against the capture
 * hook is always g_dcap.lock -> g_m412cap_lock, never the other way round.
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG
#include <pthread.h>
#include <stdio.h>
#include <string.h>

#include "nir.h"

#include "panvk_image.h"
#include "vk_format.h"

/* -------------------------------------------------------------- VkImage --- */
#define M412CAP_HIST_SLOTS 512

struct m412cap_hist_entry {
   VkFormat format;
   uint32_t tiling;
   uint64_t usage;
   uint64_t create_flags;
   uint64_t count;
};

static struct m412cap_hist_entry g_m412cap_hist[M412CAP_HIST_SLOTS];
static unsigned g_m412cap_hist_n;
static uint64_t g_m412cap_hist_overflow;
static uint64_t g_m412cap_hist_total;
static pthread_mutex_t g_m412cap_lock = PTHREAD_MUTEX_INITIALIZER;

void
panvk_m412_cap_note_image(const void *image)
{
   const struct panvk_image *img = image;
   const VkFormat format = img->vk.format;
   const uint32_t tiling = (uint32_t)img->vk.tiling;
   const uint64_t usage = (uint64_t)img->vk.usage;
   const uint64_t create_flags = (uint64_t)img->vk.create_flags;

   pthread_mutex_lock(&g_m412cap_lock);
   g_m412cap_hist_total++;
   for (unsigned i = 0; i < g_m412cap_hist_n; i++) {
      struct m412cap_hist_entry *e = &g_m412cap_hist[i];

      if (e->format == format && e->tiling == tiling && e->usage == usage &&
          e->create_flags == create_flags) {
         e->count++;
         pthread_mutex_unlock(&g_m412cap_lock);
         return;
      }
   }
   if (g_m412cap_hist_n < M412CAP_HIST_SLOTS) {
      struct m412cap_hist_entry *e = &g_m412cap_hist[g_m412cap_hist_n++];

      e->format = format;
      e->tiling = tiling;
      e->usage = usage;
      e->create_flags = create_flags;
      e->count = 1;
   } else {
      g_m412cap_hist_overflow++;
   }
   pthread_mutex_unlock(&g_m412cap_lock);
}

static const char *
m412cap_tiling_name(uint32_t tiling)
{
   switch ((VkImageTiling)tiling) {
   case VK_IMAGE_TILING_OPTIMAL:
      return "OPTIMAL";
   case VK_IMAGE_TILING_LINEAR:
      return "LINEAR";
   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
      return "DRM_FORMAT_MODIFIER";
   default:
      return "?";
   }
}

/* Human-readable usage bits; the raw mask is printed next to it so a viewer can
 * never be misled by a name this table does not know. */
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
      {VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR,
       "FRAGMENT_SHADING_RATE_ATTACHMENT"},
      {VK_IMAGE_USAGE_FRAGMENT_DENSITY_MAP_BIT_EXT, "FRAGMENT_DENSITY_MAP"},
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

void
panvk_m412_cap_hist_dump(void *file)
{
   FILE *f = file;
   char usage[192];

   pthread_mutex_lock(&g_m412cap_lock);
   fprintf(f, "# ---  2-cap: process VkImage histogram "
              "(format x tiling x usage) ---\n");
   fprintf(f, "# created_images=%" PRIu64 " distinct=%u overflow_combos=%" PRIu64
              "\n",
           g_m412cap_hist_total, g_m412cap_hist_n, g_m412cap_hist_overflow);
   for (unsigned i = 0; i < g_m412cap_hist_n; i++) {
      const struct m412cap_hist_entry *e = &g_m412cap_hist[i];

      m412cap_usage_str(e->usage, usage, sizeof(usage));
      fprintf(f, "img_hist vk_format=%d fmt=%s tiling=%s usage=0x%" PRIx64
                 "(%s) create_flags=0x%" PRIx64 " count=%" PRIu64 "\n",
              (int)e->format,
              util_format_name(vk_format_to_pipe_format(e->format)),
              m412cap_tiling_name(e->tiling), e->usage, usage, e->create_flags,
              e->count);
   }
   pthread_mutex_unlock(&g_m412cap_lock);
}

/* ------------------------------------------- descriptor -> VkImageView map -- */
/* Open-addressed with a fixed probe budget and eviction, so a pathological app
 * (a set with thousands of array elements, thousands of sets) can never make
 * this grow without bound or allocate on the hot path.  A miss is harmless:
 * the capture then simply reports fewer textures for that draw. */
#define M412CAP_IVIEW_SLOTS 8192
#define M412CAP_IVIEW_PROBE 8
#define M412CAP_IVIEW_MASK  (M412CAP_IVIEW_SLOTS - 1)

struct m412cap_iview_entry {
   const void *set;
   const void *layout;
   uint32_t binding;
   uint32_t elem;
   const void *iview;
};

static struct m412cap_iview_entry g_m412cap_iv[M412CAP_IVIEW_SLOTS];

static uint32_t
m412cap_iv_hash(const void *set, uint32_t binding, uint32_t elem)
{
   uint64_t h = (uint64_t)(uintptr_t)set;

   h ^= (uint64_t)binding * 0x9E3779B97F4A7C15ull;
   h ^= (uint64_t)elem * 0xC2B2AE3D27D4EB4Full;
   h ^= h >> 29;
   h *= 0xBF58476D1CE4E5B9ull;
   h ^= h >> 32;
   return (uint32_t)h;
}

static bool
m412cap_iv_match(const struct m412cap_iview_entry *e, const void *set,
                 const void *layout, uint32_t binding, uint32_t elem)
{
   return e->set == set && e->layout == layout && e->binding == binding &&
          e->elem == elem;
}

void
panvk_m412_cap_note_iview(const void *set, const void *layout, uint32_t binding,
                          uint32_t elem, const void *iview)
{
   const uint32_t base = m412cap_iv_hash(set, binding, elem) & M412CAP_IVIEW_MASK;

   pthread_mutex_lock(&g_m412cap_lock);
   for (unsigned i = 0; i < M412CAP_IVIEW_PROBE; i++) {
      struct m412cap_iview_entry *e = &g_m412cap_iv[(base + i) & M412CAP_IVIEW_MASK];

      if (m412cap_iv_match(e, set, layout, binding, elem)) {
         e->iview = iview;
         pthread_mutex_unlock(&g_m412cap_lock);
         return;
      }
      if (e->set == NULL) {
         e->set = set;
         e->layout = layout;
         e->binding = binding;
         e->elem = elem;
         e->iview = iview;
         pthread_mutex_unlock(&g_m412cap_lock);
         return;
      }
   }
   /* All probes taken by other keys: evict the first one. */
   {
      struct m412cap_iview_entry *e = &g_m412cap_iv[base];

      e->set = set;
      e->layout = layout;
      e->binding = binding;
      e->elem = elem;
      e->iview = iview;
   }
   pthread_mutex_unlock(&g_m412cap_lock);
}

void
panvk_m412_cap_clear_iview(const void *set, const void *layout, uint32_t binding,
                           uint32_t elem)
{
   const uint32_t base = m412cap_iv_hash(set, binding, elem) & M412CAP_IVIEW_MASK;

   pthread_mutex_lock(&g_m412cap_lock);
   for (unsigned i = 0; i < M412CAP_IVIEW_PROBE; i++) {
      struct m412cap_iview_entry *e = &g_m412cap_iv[(base + i) & M412CAP_IVIEW_MASK];

      if (e->set == NULL)
         break;
      if (m412cap_iv_match(e, set, layout, binding, elem)) {
         e->iview = NULL;
         break;
      }
   }
   pthread_mutex_unlock(&g_m412cap_lock);
}

const void *
panvk_m412_cap_lookup_iview(const void *set, const void *layout, uint32_t binding,
                            uint32_t elem)
{
   const uint32_t base = m412cap_iv_hash(set, binding, elem) & M412CAP_IVIEW_MASK;
   const void *iview = NULL;

   pthread_mutex_lock(&g_m412cap_lock);
   for (unsigned i = 0; i < M412CAP_IVIEW_PROBE; i++) {
      const struct m412cap_iview_entry *e =
         &g_m412cap_iv[(base + i) & M412CAP_IVIEW_MASK];

      if (e->set == NULL)
         break;
      if (m412cap_iv_match(e, set, layout, binding, elem)) {
         iview = e->iview;
         break;
      }
   }
   pthread_mutex_unlock(&g_m412cap_lock);
   return iview;
}

/* ----------------------------------------------------- NIR discard census -- */
#define M412CAP_NIR_SLOTS 256

struct m412cap_nir_entry {
   const void *variant;
   unsigned stage;
   bool valid;
   bool discard;
   bool terminate;
   bool demote;
   bool info_uses_discard;
   /* the gl_frag_result locations the shader actually writes. */
   uint64_t outputs_written;
};

static struct m412cap_nir_entry g_m412cap_nir[M412CAP_NIR_SLOTS];
static unsigned g_m412cap_nir_n;

void
panvk_m412_cap_note_nir(const void *nir_ptr, const void *variant,
                        unsigned stage)
{
   nir_shader *nir = (nir_shader *)nir_ptr;
   struct m412cap_nir_entry e = {
      .variant = variant,
      .stage = stage,
      .valid = true,
      .info_uses_discard = stage == MESA_SHADER_FRAGMENT
                              ? nir->info.fs.uses_discard
                              : false,
      .outputs_written = nir->info.outputs_written,
   };

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            /* This tree has no nir_intrinsic_discard*: nir_gather_info treats
             * demote (helper invocation) and terminate (SpvOpTerminateInvocation,
             * i.e. glsl discard lowered "for real") as the two discard forms and
             * sets shader_info.fs.uses_discard for either.  Both are counted
             * separately here so the report can tell them apart. */
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_demote_samples:
               e.demote = true;
               break;
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
               e.terminate = true;
               break;
            default:
               break;
            }
         }
      }
   }
   /* The aggregate the task asks for ("does the FS contain discard/terminate").
    * demote and terminate are the two discard forms of this tree. */
   e.discard = e.demote || e.terminate;

   pthread_mutex_lock(&g_m412cap_lock);
   for (unsigned i = 0; i < g_m412cap_nir_n; i++) {
      struct m412cap_nir_entry *s = &g_m412cap_nir[i];

      if (s->variant == variant && s->stage == stage) {
         *s = e;
         pthread_mutex_unlock(&g_m412cap_lock);
         return;
      }
   }
   if (g_m412cap_nir_n < M412CAP_NIR_SLOTS)
      g_m412cap_nir[g_m412cap_nir_n++] = e;
   pthread_mutex_unlock(&g_m412cap_lock);
}

bool
panvk_m412_cap_nir_flags(const void *variant, unsigned stage, bool *discard,
                         bool *terminate, bool *demote)
{
   bool found = false;

   pthread_mutex_lock(&g_m412cap_lock);
   for (unsigned i = 0; i < g_m412cap_nir_n; i++) {
      const struct m412cap_nir_entry *s = &g_m412cap_nir[i];

      if (s->variant != variant || s->stage != stage)
         continue;
      *discard = s->discard;
      *terminate = s->terminate;
      *demote = s->demote;
      found = true;
      break;
   }
   pthread_mutex_unlock(&g_m412cap_lock);
   return found;
}

/* the same entry's outputs_written bitmask (0 when the variant is not in
 * the census). */
uint64_t
panvk_m412_cap_nir_outputs(const void *variant, unsigned stage)
{
   uint64_t written = 0;

   pthread_mutex_lock(&g_m412cap_lock);
   for (unsigned i = 0; i < g_m412cap_nir_n; i++) {
      const struct m412cap_nir_entry *s = &g_m412cap_nir[i];

      if (s->variant != variant || s->stage != stage)
         continue;
      written = s->outputs_written;
      break;
   }
   pthread_mutex_unlock(&g_m412cap_lock);
   return written;
}
#endif /* PANVK_KBASE_DIAG */


#ifdef PANVK_KBASE_DIAG
/* ==========================================================================
 * step 1e: the two "which mechanism ended the slow path" counters.
 * Appended at the very end of this file for the reason above (no line may
 * move); the counters themselves are declared on the 1d lines.
 * ========================================================================== */
void
panvk_m412_wt_wake(unsigned slices, unsigned poll_wakeups)
{
   if (slices == 0 && poll_wakeups == 0)
      return;
   if (poll_wakeups > 0)
      __atomic_add_fetch(&g_m412_pw_event, 1, __ATOMIC_RELAXED);
   else
      __atomic_add_fetch(&g_m412_pw_timeout, 1, __ATOMIC_RELAXED);
}
#endif /* PANVK_KBASE_DIAG */



#ifdef PANVK_KBASE_DIAG
/* ==========================================================================
 * step 2: "submit -> GPU starts (tw0)" latency, split by the submit
 * path's own routing decision (doorbell only / KICK ioctl) and by whether the
 * group already held a CSG slot (CS_ACTIVE bit0) when the decision was taken.
 *
 * APPENDED AT THE END OF THIS FILE for the reason the blocks state: the
 * diagnostic arms are built with -gline-tables-only, so one inserted line above
 * moves every later source line and changes.debug_line (and the.so bytes)
 * even when no machine code changes. With the switch off this whole block is
 * not compiled and every call site is an empty macro.
 *
 * WHAT IS MEASURED, and why the granularity is "one record per queue index per
 * submission":
 * * the submit side commits a record when a queue's CS_INSERT is published;
 * `t_sub` is that instant (CLOCK_MONOTONIC, the same clock the wait side
 * uses), `target` is the completion seqno of the LAST wrapper of that
 * queue's stream (kbase_w66_decode_wrapper()'s `completion`, which the
 * wrapper's tail writes into the group sync cell);
 * * the wrapper itself writes its entry timestamp (tw0) into the free 4 KiB
 * block of the same group sync object, at
 * PANVK_KBASE_M309_TS_OFF + subqueue * PANVK_KBASE_M309_TS_STRIDE;
 * * the wait side reads that block (the busy union already does) and
 * pairs the record by (cell address, seqno): with SAME_VA the GPU address
 * and the host address are the same value on both sides, and the cell --
 * not the block -- is what the wait path holds exactly;
 * * latency = (tw0 in the CPU clock domain) - t_sub, using the
 * KBASE_IOCTL_GET_CPU_GPU_TIMEINFO offset the 5 s thread samples
 * (pan_kmod_kbase_diag_cg_offset()).
 *
 * LIMIT (hardware, not a choice): a subqueue has ONE timestamp block, so a
 * second wrapper published on the same subqueue before anybody waits overwrites
 * the first one's tw0. Only the last stream of each queue is observable; the
 * line's `rec` (submit-side records) vs `n`/`stale` (observations) makes that
 * difference visible instead of hiding it.
 * ========================================================================== */
#define M413_MAX_Q 16
#define M413_MAX_REC 32
#define M413_SLOT_NONE 0xffffffffu

struct m413_rec {
   /* This subqueue's group-sync cell -- the very address the wait path holds as
    * `host`.  Keying on it (instead of on a sync-object base plus the
    * process-global subqueue index) is what makes the pairing race-free: with
    * SAME_VA the GPU address and the host address are the same value, and no
    * other thread can change which cell this object is. */
   const void *cell;
   uint64_t target;     /* the seqno of the wrapper that wrote the block */
   uint64_t t_sub;      /* CPU ns: its CS_INSERT was published at this instant */
   uint32_t nw;         /* streams this submission published for this queue
                         * (panvk sends one per (command buffer, subqueue));
                         * nw == 1 => this wrapper had nothing of its own
                         * stream in front of it */
   uint32_t qi;         /* subqueue index; the tw0..tc block is at
                         * PANVK_KBASE_M309_TS_OFF + qi * ..._TS_STRIDE from
                         * `cell` */
   uint32_t gen;        /* bumped on every (re)write of the record */
   uint32_t cat;        /* 0 = doorbell only, 1 = KICK ioctl, 2 = neither */
   uint32_t slot;       /* CS_ACTIVE read at the decision (SLOT_NONE = not read) */
   uint32_t busy;       /* kbase_group_busy() before the publish; 2 = not called */
   uint32_t sampled;    /* `gen` already fed to the histogram (dedupe) */
};

static struct m413_rec g_m413_rec[M413_MAX_REC];
static uint32_t g_m413_gen;
static pthread_mutex_t g_m413_lock = PTHREAD_MUTEX_INITIALIZER;

/* Submit-side state of the submission the calling thread is in.  A submission
 * runs entirely on one thread (the caller of panvk's submit), so this is
 * per-thread and needs no lock. */
static _Thread_local uint64_t g_m413_t_pub[M413_MAX_Q];
static _Thread_local const void *g_m413_host[M413_MAX_Q];
static _Thread_local uint64_t g_m413_target[M413_MAX_Q];
static _Thread_local unsigned g_m413_nw[M413_MAX_Q];
static _Thread_local int g_m413_kick, g_m413_db, g_m413_busy;
static _Thread_local uint32_t g_m413_slot;

/* Process-global counters, all under g_m413_lock.  Snapshot/delta pairs so
 * every number on the line is a per-window delta; the printer clears the
 * window. */
enum {
   M413_C_SUB, M413_C_SDB, M413_C_SKICK, M413_C_SOTH,
   M413_C_REC, M413_C_SSLON, M413_C_SSLOFF, M413_C_SSLNONE,
   M413_C_SBUSY, M413_C_SIDLE,
   M413_C_N,
   M413_C_H0, M413_C_H1, M413_C_H2, M413_C_H3, M413_C_H4,
   M413_C_DBN, M413_C_DBH0, M413_C_DBH1, M413_C_DBH2, M413_C_DBH3, M413_C_DBH4,
   M413_C_KN, M413_C_KH0, M413_C_KH1, M413_C_KH2, M413_C_KH3, M413_C_KH4,
   M413_C_ON,
   M413_C_SLN, M413_C_SLH0, M413_C_SLH1, M413_C_SLH2, M413_C_SLH3, M413_C_SLH4,
   M413_C_NOSLOT, M413_C_NOREAD,
   M413_C_NSQ, M413_C_STALE, M413_C_REP, M413_C_NOMAP, M413_C_NOCG,
   M413_C_XSUB,
   M413_C_WSUM, M413_C_LSUM, M413_C_N1, M413_C_L1SUM,
   M413_C_COUNT
};
static uint64_t g_m413_cur[M413_C_COUNT], g_m413_last[M413_C_COUNT];
static bool g_m413_first = true;
static uint64_t g_m413_win_ns;

void
panvk_m413_sub_reset(void)
{
   for (unsigned i = 0; i < M413_MAX_Q; i++) {
      g_m413_t_pub[i] = 0;
      g_m413_host[i] = NULL;
      g_m413_target[i] = 0;
      g_m413_nw[i] = 0;
   }
   g_m413_kick = 0;
   g_m413_db = 0;
   g_m413_busy = 2;
   g_m413_slot = M413_SLOT_NONE;
}

void
panvk_m413_sub_busy(int group_busy)
{
   /* First read wins: the busy decision is taken once per submission, before
    * anything is published. */
   if (g_m413_busy == 2)
      g_m413_busy = group_busy ? 1 : 0;
}

void
panvk_m413_sub_pub(unsigned queue_index, const void *sync_cell,
                   uint64_t published_target)
{
   /* First publish wins: panvk sends one stream per (command buffer, subqueue)
    * and the backend publishes all of a queue's inserts with the same final
    * CS_INSERT, so the first iteration for a queue index is the instant the
    * whole queue's stream became visible to the firmware.
    *
    * `sync_cell` is this subqueue's cell inside the group sync object (the
    * group's base plus 16 bytes per queue), which is exactly what the wait
    * path sees as its `host`. */
   if (queue_index >= M413_MAX_Q)
      return;
   g_m413_nw[queue_index]++;
   if (g_m413_t_pub[queue_index] != 0)
      return;
   g_m413_t_pub[queue_index] = os_time_get_nano();
   g_m413_host[queue_index] = sync_cell;
   g_m413_target[queue_index] = published_target;
}

void
panvk_m413_sub_slot(uint32_t cs_active)
{
   /* The CS_ACTIVE read the doorbell/KICK decision was taken on; 0xffffffff
    * means "the submission never read it" (warm-up, or a path that goes
    * straight to KICK_ONE). */
   if (g_m413_slot == M413_SLOT_NONE)
      g_m413_slot = cs_active;
}

void
panvk_m413_sub_doorbell(void)
{
   g_m413_db = 1;
}

void
panvk_m413_sub_kick(void)
{
   g_m413_kick = 1;
}

void
panvk_m413_sub_commit(void)
{
   uint64_t cnt[M413_C_COUNT] = { 0 };

   pthread_mutex_lock(&g_m413_lock);

   cnt[M413_C_SUB] = 1;
   if (g_m413_kick)
      cnt[M413_C_SKICK] = 1;
   else if (g_m413_db)
      cnt[M413_C_SDB] = 1;
   else
      cnt[M413_C_SOTH] = 1;
   if (g_m413_slot == M413_SLOT_NONE)
      cnt[M413_C_SSLNONE] = 1;
   else if (g_m413_slot & 1u)
      cnt[M413_C_SSLON] = 1;
   else
      cnt[M413_C_SSLOFF] = 1;
   if (g_m413_busy == 1)
      cnt[M413_C_SBUSY] = 1;
   else if (g_m413_busy == 0)
      cnt[M413_C_SIDLE] = 1;

   const uint32_t cat = g_m413_kick ? 1u : (g_m413_db ? 0u : 2u);

   for (unsigned qi = 0; qi < M413_MAX_Q; qi++) {
      if (g_m413_t_pub[qi] == 0 || g_m413_host[qi] == NULL)
         continue;

      const void *cell = g_m413_host[qi];
      struct m413_rec *r = NULL;
      unsigned free_i = M413_MAX_REC;

      for (unsigned i = 0; i < M413_MAX_REC; i++) {
         if (g_m413_rec[i].cell == cell) {
            r = &g_m413_rec[i];
            break;
         }
         if (free_i == M413_MAX_REC && g_m413_rec[i].cell == NULL)
            free_i = i;
      }
      if (r == NULL) {
         /* No free slot: overwrite round-robin.  A lost record only costs one
          * unpaired wait (counted as `nomap`), never a wrong pairing. */
         if (free_i == M413_MAX_REC)
            free_i = (unsigned)(g_m413_gen % M413_MAX_REC);
         r = &g_m413_rec[free_i];
      }
      r->cell = cell;
      r->qi = qi;
      r->nw = g_m413_nw[qi];
      r->target = g_m413_target[qi];
      r->t_sub = g_m413_t_pub[qi];
      r->cat = cat;
      r->slot = g_m413_slot;
      r->busy = (uint32_t)g_m413_busy;
      r->sampled = 0;
      r->gen = ++g_m413_gen;
      cnt[M413_C_REC]++;
   }

   for (unsigned i = 0; i < M413_C_COUNT; i++)
      g_m413_cur[i] += cnt[i];

   pthread_mutex_unlock(&g_m413_lock);
}

void
panvk_m413_wait_sample(const void *cell, uint64_t target, uint64_t tw0,
                       unsigned nts, unsigned changed)
{
   int64_t off = 0;
   const bool cg_ok = pan_kmod_kbase_diag_cg_offset(&off);
   struct m413_rec *r = NULL;
   unsigned b;

   /* The first four arguments come from the wait path; the last three describe
    * the block THAT path happened to read and are only kept so no call site in
    * the middle of the file has to change.  This hook re-reads the block it
    * actually wants (below). */
   (void)nts;
   (void)changed;
   (void)tw0;

   pthread_mutex_lock(&g_m413_lock);

   if (cell != NULL) {
      for (unsigned i = 0; i < M413_MAX_REC; i++) {
         if (g_m413_rec[i].cell == cell) {
            r = &g_m413_rec[i];
            break;
         }
      }
   }
   if (r == NULL) {
      g_m413_cur[M413_C_NOMAP]++;
      goto out;
   }
   if (r->target != target) {
      /* A wait for an older wrapper of this subqueue (a wrapper-slot reuse
       * wait): the block now holds a newer wrapper, so the pair would be
       * wrong.  Counted, never sampled. */
      g_m413_cur[M413_C_NSQ]++;
      goto out;
   }
   if (r->sampled == r->gen) {
      g_m413_cur[M413_C_REP]++;
      goto out;
   }
   r->sampled = r->gen;

   /* Observation about the read, NOT about this sample: that read
    * derives the block from the process-global `g_m309_subqueue`, which another
    * waiting thread could overwrite between this wait's entry and its read.
    * This counts the cases where it did. It is 0 over the container run, so
    * the global index agreed with the record's subqueue every time there.
    * (What the first version of this instrument got wrong was its lookup key,
    * not this: it omitted the per-queue 16-byte cell offset, so only subqueue 0
    * could ever match -- 67% of the samples missed the table. The key is now
    * the cell address.) */
   if (g_m309_subqueue != (int)r->qi)
      g_m413_cur[M413_C_XSUB]++;

   /* Read THIS subqueue's block. `target == r->target` guarantees no newer
    * wrapper of this subqueue can have been published (a newer one would have
    * replaced this record at publish time, before the GPU could write its
    * tw0), so the block cannot be overwritten under this read. Two reads, and
    * only a stable, non-zero, non-decreasing record is used (rule). */
   {
      const volatile uint64_t *blk = (const volatile uint64_t *)(
         (const char *)cell + PANVK_KBASE_M309_TS_OFF +
         (uint64_t)r->qi * PANVK_KBASE_M309_TS_STRIDE);
      uint64_t a[PANVK_KBASE_M309_NTS], c[PANVK_KBASE_M309_NTS];
      unsigned k;

      for (k = 0; k < PANVK_KBASE_M309_NTS; k++)
         a[k] = blk[k];
      for (k = 0; k < PANVK_KBASE_M309_NTS; k++)
         c[k] = blk[k];
      for (k = 0; k < PANVK_KBASE_M309_NTS; k++) {
         if (a[k] != c[k] || c[k] == 0 || (k > 0 && c[k] < c[k - 1])) {
            g_m413_cur[M413_C_STALE]++;
            goto out;
         }
      }
      tw0 = c[0];
      /* The same five values also say how long this wrapper occupied the GPU
       * ([tw0,tc], the same interval the busy union uses). Its mean is
       * printed so a reader can tell how much of a latency bucket is the
       * stream's own execution (a stream carries up to four wrappers of the
       * same subqueue and only the last one's tw0 survives). */
      g_m413_cur[M413_C_WSUM] += c[4] - c[0];
   }

   if (!cg_ok) {
      g_m413_cur[M413_C_NOCG]++;
      goto out;
   }

   /* A negative latency (clock noise, or tw0 read before the offset settled)
    * lands in bucket 0, like the histogram. */
   {
      const int64_t lat = (int64_t)(tw0 + (uint64_t)off) - (int64_t)r->t_sub;

      if (lat < 100000)
         b = 0;
      else if (lat < 1000000)
         b = 1;
      else if (lat < 5000000)
         b = 2;
      else if (lat < 20000000)
         b = 3;
      else
         b = 4;
      g_m413_cur[M413_C_LSUM] += (uint64_t)lat;
      if (r->nw == 1) {
         /* The only stream of this queue in that submission: nothing of its
          * own stream sat in front of it, so this latency is the publish ->
          * GPU-start delay itself. */
         g_m413_cur[M413_C_N1]++;
         g_m413_cur[M413_C_L1SUM] += (uint64_t)lat;
      }
   }

   g_m413_cur[M413_C_N]++;
   g_m413_cur[M413_C_H0 + b]++;
   if (r->cat == 0) {
      g_m413_cur[M413_C_DBN]++;
      g_m413_cur[M413_C_DBH0 + b]++;
   } else if (r->cat == 1) {
      g_m413_cur[M413_C_KN]++;
      g_m413_cur[M413_C_KH0 + b]++;
   } else {
      g_m413_cur[M413_C_ON]++;
   }
   if (r->slot == M413_SLOT_NONE)
      g_m413_cur[M413_C_NOREAD]++;
   else if (r->slot & 1u) {
      g_m413_cur[M413_C_SLN]++;
      g_m413_cur[M413_C_SLH0 + b]++;
   } else {
      g_m413_cur[M413_C_NOSLOT]++;
   }

out:
   pthread_mutex_unlock(&g_m413_lock);
}

void
panvk_kbase_diag_submitlat_line(char *buf, size_t len)
{
   const uint64_t now = os_time_get_nano();
   int64_t cg_off = 0;
   const bool cg_ok = pan_kmod_kbase_diag_cg_offset(&cg_off);
   uint64_t d[M413_C_COUNT];
   double win_s;
   size_t off;

   if (g_m413_first) {
      g_m413_first = false;
      g_m413_win_ns = now;
      pthread_mutex_lock(&g_m413_lock);
      for (unsigned i = 0; i < M413_C_COUNT; i++)
         g_m413_last[i] = g_m413_cur[i];
      pthread_mutex_unlock(&g_m413_lock);
      snprintf(buf, len, "first tick: window anchored, counters snapshotted");
      return;
   }

   win_s = (double)(now - g_m413_win_ns) / 1e9;
   /* Same rule as the lines: shorter than a second is not a tick,
    * and the window must not be consumed (the real tick would lose it). */
   if (win_s < 1.0) {
      snprintf(buf, len, "skipped (window %.0f ms < 1 s)", win_s * 1000.0);
      return;
   }
   g_m413_win_ns = now;

   pthread_mutex_lock(&g_m413_lock);
   for (unsigned i = 0; i < M413_C_COUNT; i++) {
      d[i] = g_m413_cur[i] - g_m413_last[i];
      g_m413_last[i] = g_m413_cur[i];
   }
   pthread_mutex_unlock(&g_m413_lock);

   off = (size_t)snprintf(
      buf, len,
      "win_ms=%.0f sub=%" PRIu64 "(%.1f/s)[sdb=%" PRIu64 " skick=%" PRIu64
      " soth=%" PRIu64 "] rec=%" PRIu64
      " n=%" PRIu64 "(%.1f/s) h=[%" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
      " %" PRIu64 "]"
      " db=%" PRIu64 "(%.1f/s) dbh=[%" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
      " %" PRIu64 "]"
      " kick=%" PRIu64 "(%.1f/s) kickh=[%" PRIu64 " %" PRIu64 " %" PRIu64
      " %" PRIu64 " %" PRIu64 "]"
      " slot=%" PRIu64 "(%.1f/s) sloth=[%" PRIu64 " %" PRIu64 " %" PRIu64
      " %" PRIu64 " %" PRIu64 "]"
      " noslot=%" PRIu64 " noread=%" PRIu64
      " stale=%" PRIu64 " rep=%" PRIu64 " nsq=%" PRIu64 " nomap=%" PRIu64
      " nocg=%" PRIu64 " xsub=%" PRIu64 " wus=%" PRIu64 " lus=%" PRIu64
      " n1=%" PRIu64 " lus1=%" PRIu64
      " gb=[%" PRIu64 " %" PRIu64 "]"
      " ssl=[%" PRIu64 " %" PRIu64 " %" PRIu64 "]",
      win_s * 1000.0,
      d[M413_C_SUB], (double)d[M413_C_SUB] / win_s, d[M413_C_SDB],
      d[M413_C_SKICK], d[M413_C_SOTH], d[M413_C_REC],
      d[M413_C_N], (double)d[M413_C_N] / win_s,
      d[M413_C_H0], d[M413_C_H1], d[M413_C_H2], d[M413_C_H3], d[M413_C_H4],
      d[M413_C_DBN], (double)d[M413_C_DBN] / win_s,
      d[M413_C_DBH0], d[M413_C_DBH1], d[M413_C_DBH2], d[M413_C_DBH3],
      d[M413_C_DBH4],
      d[M413_C_KN], (double)d[M413_C_KN] / win_s,
      d[M413_C_KH0], d[M413_C_KH1], d[M413_C_KH2], d[M413_C_KH3],
      d[M413_C_KH4],
      d[M413_C_SLN], (double)d[M413_C_SLN] / win_s,
      d[M413_C_SLH0], d[M413_C_SLH1], d[M413_C_SLH2], d[M413_C_SLH3],
      d[M413_C_SLH4],
      d[M413_C_NOSLOT], d[M413_C_NOREAD],
      d[M413_C_STALE], d[M413_C_REP], d[M413_C_NSQ], d[M413_C_NOMAP],
      d[M413_C_NOCG], d[M413_C_XSUB],
      d[M413_C_N] ? d[M413_C_WSUM] / d[M413_C_N] / 1000 : 0,
      d[M413_C_N] ? d[M413_C_LSUM] / d[M413_C_N] / 1000 : 0,
      d[M413_C_N1], d[M413_C_N1] ? d[M413_C_L1SUM] / d[M413_C_N1] / 1000 : 0,
      d[M413_C_SBUSY], d[M413_C_SIDLE],
      d[M413_C_SSLON], d[M413_C_SSLOFF], d[M413_C_SSLNONE]);

   if (off < len)
      snprintf(buf + off, len - off, " cg_us=%" PRId64 "%s", cg_off,
               cg_ok ? "" : "(none)");
}
#endif /* PANVK_KBASE_DIAG */

#ifdef PANVK_KBASE_DIAG
/* ==========================================================================
 * Push descriptor sets drop their layout at the end of the push (see the
 * declaration comment in panvk_physical_device.h), so the frame capture cannot
 * recover it from the set.  Keep a small open-addressed set -> layout table,
 * written by the push path and read by the draw hook.
 * ========================================================================== */
#define M419_PUSHL_SLOTS 256
#define M419_PUSHL_PROBE 4

struct m419_pushl_entry {
   const void *set;
   const void *layout;
};

static struct m419_pushl_entry g_m419_pushl[M419_PUSHL_SLOTS];
static pthread_mutex_t g_m419_pushl_lock = PTHREAD_MUTEX_INITIALIZER;

void
panvk_m412_cap_note_push_layout(const void *set, const void *layout)
{
   if (!set)
      return;

   const uint32_t base =
      (uint32_t)(((uintptr_t)set >> 4) ^ ((uintptr_t)set >> 20)) &
      (M419_PUSHL_SLOTS - 1);

   pthread_mutex_lock(&g_m419_pushl_lock);
   for (unsigned i = 0; i < M419_PUSHL_PROBE; i++) {
      struct m419_pushl_entry *e = &g_m419_pushl[(base + i) & (M419_PUSHL_SLOTS - 1)];

      if (e->set == set || e->set == NULL) {
         e->set = set;
         e->layout = layout;
         break;
      }
   }
   pthread_mutex_unlock(&g_m419_pushl_lock);
}

const void *
panvk_m412_cap_push_layout(const void *set)
{
   const void *layout = NULL;

   if (!set)
      return NULL;

   const uint32_t base =
      (uint32_t)(((uintptr_t)set >> 4) ^ ((uintptr_t)set >> 20)) &
      (M419_PUSHL_SLOTS - 1);

   pthread_mutex_lock(&g_m419_pushl_lock);
   for (unsigned i = 0; i < M419_PUSHL_PROBE; i++) {
      const struct m419_pushl_entry *e =
         &g_m419_pushl[(base + i) & (M419_PUSHL_SLOTS - 1)];

      if (e->set == NULL)
         break;
      if (e->set == set) {
         layout = e->layout;
         break;
      }
   }
   pthread_mutex_unlock(&g_m419_pushl_lock);
   return layout;
}
#endif /* PANVK_KBASE_DIAG */

#ifdef PANVK_KBASE_DIAG
/* ==========================================================================
 * the `PANVK-DIAG SUBMIT` account (see panvk_physical_device.h).
 *
 * The counters are process-global and arch-independent: panvk_vX_gpu_queue.c is
 * compiled once per arch, so a per-arch counter would be a different counter
 * per arch. The 5 s thread is in the kmod library and calls the printer here,
 * the same direction as the lines.
 * ========================================================================== */
uint64_t
panvk_m419_now(void)
{
   return os_time_get_nano();
}

void
panvk_m419_seg_add(unsigned seg, uint64_t ns)
{
   if (seg >= PANVK_M419_SEG_COUNT)
      return;
   pthread_mutex_lock(&g_m419_lock);
   g_m419_seg_ns[seg] += ns;
   pthread_mutex_unlock(&g_m419_lock);
   g_m419_parts += ns;
   g_m419_marks++;
   if (seg == PANVK_M419_SEG_WAIT)
      g_m419_wait_ns += ns;
   else if (seg == PANVK_M419_SEG_SLOT)
      g_m419_slot_ns += ns;
}

uint64_t
panvk_m419_take_wait_ns(void)
{
   const uint64_t v = g_m419_wait_ns;

   g_m419_wait_ns = 0;
   return v;
}

uint64_t
panvk_m419_take_slot_ns(void)
{
   const uint64_t v = g_m419_slot_ns;

   g_m419_slot_ns = 0;
   return v;
}

static void
m419_note_thread(void)
{
   unsigned long tid = (unsigned long)gettid();
   int slot = g_m419_tslot;

   if (slot >= 0 && g_m419_threads[slot].tid == tid) {
      __atomic_add_fetch(&g_m419_threads[slot].n, 1, __ATOMIC_RELAXED);
      return;
   }

   pthread_mutex_lock(&g_m419_threads_lock);
   slot = -1;
   for (unsigned i = 0; i < g_m419_threads_n; i++) {
      if (g_m419_threads[i].tid == tid) {
         slot = (int)i;
         break;
      }
   }
   if (slot < 0 && g_m419_threads_n < M419_MAX_THREADS) {
      slot = (int)g_m419_threads_n++;
      g_m419_threads[slot].tid = tid;
      g_m419_threads[slot].name[0] = 0;
      g_m419_threads[slot].n = 0;
      if (pthread_getname_np(pthread_self(), g_m419_threads[slot].name,
                             sizeof(g_m419_threads[slot].name)) != 0)
         snprintf(g_m419_threads[slot].name, sizeof(g_m419_threads[slot].name),
                  "?");
   }
   if (slot >= 0) {
      __atomic_add_fetch(&g_m419_threads[slot].n, 1, __ATOMIC_RELAXED);
      g_m419_tslot = slot;
   }
   pthread_mutex_unlock(&g_m419_threads_lock);
}

void
panvk_m419_driver_enter(void)
{
   __atomic_add_fetch(&g_m419_submits, 1, __ATOMIC_RELAXED);
   g_m419_had_submit = true;
   m419_note_thread();

   /* API entry -> here.  When the driver submits without an instrumented API
    * entry above it (a nested internal submit) there is no start stamp and the
    * piece is simply not booked. */
   if (g_m419_t0)
      panvk_m419_seg_add(PANVK_M419_SEG_RUNTIME, panvk_m419_now() - g_m419_t0);
}

void
panvk_m419_submit_api_account(uint64_t now)
{
   if (!g_m419_had_submit) {
      g_m419_t0 = 0;
      g_m419_parts = 0;
      g_m419_wait_ns = 0;
      g_m419_slot_ns = 0;
      return;
   }
   g_m419_had_submit = false;

   const uint64_t total = now - g_m419_t0;
   const uint64_t parts = g_m419_parts;
   const uint64_t other = total > parts ? total - parts : 0;

   pthread_mutex_lock(&g_m419_lock);
   g_m419_total_ns += total;
   g_m419_calls++;
   g_m419_seg_ns[PANVK_M419_SEG_OTHER] += other;
   if (g_m419_marks)
      g_m419_overhead_units += g_m419_marks - 1;
   pthread_mutex_unlock(&g_m419_lock);
   g_m419_t0 = 0;
   g_m419_parts = 0;
   g_m419_wait_ns = 0;
   g_m419_slot_ns = 0;
}

/* --------------------------------------------------------------------------
 * classify one submit-wait object and book its kind. Called from
 * panvk_queue_submit_kbase_wait() (per arch) with the sync of each wait.
 * ------------------------------------------------------------------------ */
#define M419_ACQ_SLOTS 64

static struct {
   pthread_mutex_t lock;
   const void *sync[M419_ACQ_SLOTS];
   unsigned next;
} g_m419_acq = {.lock = PTHREAD_MUTEX_INITIALIZER};

/* The WSI acquire path marks the semaphore it signals: on this backend the
 * acquired sync is waited for on the CPU inside the WSI, so at the submit path
 * an acquire semaphore is an ordinary already-signalled binary sync and cannot
 * be told from a binary semaphore any other way. */
void
panvk_m419_note_acquire_sync(const void *sync)
{
   if (!sync)
      return;
   pthread_mutex_lock(&g_m419_acq.lock);
   g_m419_acq.sync[g_m419_acq.next++ & (M419_ACQ_SLOTS - 1)] = sync;
   pthread_mutex_unlock(&g_m419_acq.lock);
}

static bool
m419_is_acquire_sync(const void *sync)
{
   bool hit = false;

   pthread_mutex_lock(&g_m419_acq.lock);
   for (unsigned i = 0; i < M419_ACQ_SLOTS; i++) {
      if (g_m419_acq.sync[i] == sync) {
         hit = true;
         break;
      }
   }
   pthread_mutex_unlock(&g_m419_acq.lock);
   return hit;
}

unsigned
panvk_m419_classify_sync(const void *sync_ptr)
{
   const struct vk_sync *sync = (const struct vk_sync *)sync_ptr;

   if (!sync)
      return PANVK_M419_WAIT_OTHER;
   if (m419_is_acquire_sync(sync))
      return PANVK_M419_WAIT_ACQUIRE;
   if (sync->flags & VK_SYNC_IS_TIMELINE)
      return PANVK_M419_WAIT_TIMELINE;
   if (sync->type == &kbase_cpu_sync_type ||
       sync->type == &panvk_kbase_sync_type)
      return PANVK_M419_WAIT_BINARY;
   return PANVK_M419_WAIT_OTHER;
}

void
panvk_m419_wait_note(uint64_t ns, unsigned n_kinds, const unsigned *objs)
{
   pthread_mutex_lock(&g_m419_lock);
   for (unsigned k = 0; k < PANVK_M419_WAIT_KIND_COUNT; k++)
      g_m419_wait_kind_objs[k] += objs[k];
   if (n_kinds == 1) {
      for (unsigned k = 0; k < PANVK_M419_WAIT_KIND_COUNT; k++) {
         if (!objs[k])
            continue;
         g_m419_wait_kind_ns[k] += ns;
         g_m419_wait_kind_calls[k]++;
         break;
      }
   } else if (n_kinds > 1) {
      g_m419_wait_kind_ns[PANVK_M419_WAIT_MIXED] += ns;
      g_m419_wait_kind_calls[PANVK_M419_WAIT_MIXED]++;
   }
   pthread_mutex_unlock(&g_m419_lock);
}

void
panvk_kbase_diag_submit_line(char *buf, size_t len)
{
   static const char *const names[PANVK_M419_SEG_COUNT] = {
      "rt", "wait", "slot", "wrap", "ring", "sig", "other",
   };
   const uint64_t now = os_time_get_nano();
   uint64_t d[PANVK_M419_SEG_COUNT];
   uint64_t d_calls, d_total, d_submits, d_overhead_units;
   double win_s;
   size_t off = 0;

   win_s = g_m419_last_tick_ns ? (double)(now - g_m419_last_tick_ns) / 1e9 : 0.0;
   /* Anchor first, then decide: the very first tick has no previous anchor and
    * is reported as skipped, and the NEXT tick must still see a real 5 s
    * window instead of skipping forever. */
   g_m419_last_tick_ns = now;
   if (win_s < 1.0) {
      /* The 5 s thread prints once per live kmod device; a device that appears
       * mid-window would otherwise report a few milliseconds as a "tick" and
       * wreck every per-second number. */
      snprintf(buf, len, "skipped (window %.0f ms < 1 s)", win_s * 1000.0);
      return;
   }

   pthread_mutex_lock(&g_m419_lock);
   for (unsigned i = 0; i < PANVK_M419_SEG_COUNT; i++) {
      d[i] = g_m419_seg_ns[i];
      g_m419_seg_ns[i] = 0;
   }
   d_calls = g_m419_calls;
   g_m419_calls = 0;
   d_total = g_m419_total_ns;
   g_m419_total_ns = 0;
   pthread_mutex_unlock(&g_m419_lock);
   d_submits = __atomic_exchange_n(&g_m419_submits, 0, __ATOMIC_RELAXED);
   {
      pthread_mutex_lock(&g_m419_lock);
      d_overhead_units = g_m419_overhead_units;
      g_m419_overhead_units = 0;
      pthread_mutex_unlock(&g_m419_lock);
   }

   /* Calibrate one os_time_get_nano() in this process (vDSO on the device,
    * ptrace-trapped syscall in a proot container) and take the instrumentation
    * overhead out of the residue. */
   {
      const uint64_t c0 = os_time_get_nano();
      uint64_t sink = 0;

      for (unsigned i = 0; i < 256; i++)
         sink += os_time_get_nano();
      const uint64_t c1 = os_time_get_nano();

      (void)sink;
      g_m419_clock_ns = (c1 - c0) / 257;
   }

   /* The six named pieces are measured; `other` is the residue, so the pieces
    * tile the call.  Two numbers make the instrument honest about itself:
    * raw_err  (named - total)/total: how much the extra clock reads add on
    * top of the six pieces.  On the device os_time_get_nano() is a
    * vDSO read and this is ~0; in a proot container it is a
    * ptrace-trapped syscall (~2 us) and five segments show up as
    * several percent.
    * meas_us  the calibrated cost of one clock read, subtracted from the
    * residue so the container numbers are usable.
    */
   const uint64_t overhead_ns = d_overhead_units * g_m419_clock_ns;
   const int64_t named_raw = (int64_t)d[PANVK_M419_SEG_RUNTIME] +
                             (int64_t)d[PANVK_M419_SEG_WAIT] +
                             (int64_t)d[PANVK_M419_SEG_SLOT] +
                             (int64_t)d[PANVK_M419_SEG_WRAP] +
                             (int64_t)d[PANVK_M419_SEG_RING] +
                             (int64_t)d[PANVK_M419_SEG_SIGNAL];
   const int64_t named = named_raw - (int64_t)overhead_ns;
   const int64_t other = (int64_t)d_total - named;
   const double raw_err =
      d_total ? 100.0 * (double)(named_raw - (int64_t)d_total) / (double)d_total
              : 0.0;
   uint64_t sum = 0;

   d[PANVK_M419_SEG_OTHER] = other > 0 ? (uint64_t)other : 0;
   for (unsigned i = 0; i < PANVK_M419_SEG_COUNT; i++)
      sum += d[i];

   off += (size_t)snprintf(
      buf + off, off < len ? len - off : 0,
      "win_ms=%.0f calls=%" PRIu64 "(%.1f/s) submits=%" PRIu64 "(%.1f/s) "
      "total=%.1fms/s",
      win_s * 1000.0, d_calls, (double)d_calls / win_s, d_submits,
      (double)d_submits / win_s, (double)d_total / 1e6 / win_s);

   for (unsigned i = 0; i < PANVK_M419_SEG_COUNT; i++) {
      off += (size_t)snprintf(buf + off, off < len ? len - off : 0,
                              " %s=%.1fms/s", names[i],
                              (double)d[i] / 1e6 / win_s);
   }
   /* The pieces are snapshotted piece by piece, so a submit landing between two
    * of the reads can put the residue slightly off; that is what sum_err
    * reports.  The claim is "the pieces tile the total to within 5%". */
   const double sum_err =
      d_total ? 100.0 * (double)(sum > d_total ? sum - d_total : d_total - sum) /
                   (double)d_total
              : 0.0;

   off += (size_t)snprintf(
      buf + off, off < len ? len - off : 0,
      " sum_ok=%d sum_err=%.2f%% raw_err=%.2f%% meas_us=%.2f per_call=%.0fus",
      sum_err <= 5.0 ? 1 : 0, sum_err, raw_err, g_m419_clock_ns / 1000.0,
      d_calls ? (double)d_total / (double)d_calls / 1000.0 : 0.0);

   pthread_mutex_lock(&g_m419_threads_lock);
   for (unsigned i = 0; i < g_m419_threads_n; i++) {
      off += (size_t)snprintf(buf + off, off < len ? len - off : 0,
                              " th[%lu %s]=%" PRIu64, g_m419_threads[i].tid,
                              g_m419_threads[i].name, g_m419_threads[i].n);
   }
   pthread_mutex_unlock(&g_m419_threads_lock);

   /* the wait segment by sync-object kind. `wobj[<kind>]` counts every
    * wait object of the window; `wtime[<kind>]` is the wait time of the submits
    * whose wait set was homogeneous of that kind, and `wtime[mix]` is the rest.
    * wtime[mix] + the four kind times = the `wait` segment above. */
   {
      static const char *const wk[PANVK_M419_WAIT_KIND_COUNT] = {
         "acq", "bin", "tl", "oth",
      };
      uint64_t kns[PANVK_M419_WAIT_BUCKETS], kc[PANVK_M419_WAIT_BUCKETS];
      uint64_t kobjs[PANVK_M419_WAIT_KIND_COUNT];

      pthread_mutex_lock(&g_m419_lock);
      for (unsigned k = 0; k < PANVK_M419_WAIT_BUCKETS; k++) {
         kns[k] = g_m419_wait_kind_ns[k];
         kc[k] = g_m419_wait_kind_calls[k];
         g_m419_wait_kind_ns[k] = 0;
         g_m419_wait_kind_calls[k] = 0;
      }
      for (unsigned k = 0; k < PANVK_M419_WAIT_KIND_COUNT; k++) {
         kobjs[k] = g_m419_wait_kind_objs[k];
         g_m419_wait_kind_objs[k] = 0;
      }
      pthread_mutex_unlock(&g_m419_lock);

      off += (size_t)snprintf(buf + off, off < len ? len - off : 0, " waits:");
      for (unsigned k = 0; k < PANVK_M419_WAIT_BUCKETS; k++) {
         off += (size_t)snprintf(
            buf + off, off < len ? len - off : 0, " %s=%" PRIu64 "/%.1fms",
            k < PANVK_M419_WAIT_KIND_COUNT ? wk[k] : "mix", kc[k],
            (double)kns[k] / 1e6 / win_s);
      }
      off += (size_t)snprintf(buf + off, off < len ? len - off : 0, " wobj:");
      for (unsigned k = 0; k < PANVK_M419_WAIT_KIND_COUNT; k++) {
         off += (size_t)snprintf(buf + off, off < len ? len - off : 0,
                                 " %s=%" PRIu64, wk[k], kobjs[k]);
      }
   }
}
#endif /* PANVK_KBASE_DIAG */
