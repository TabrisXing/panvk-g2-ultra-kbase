/*
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_ANDROID_H
#define PANVK_ANDROID_H

#include <stdbool.h>

#include "util/detect_os.h"
#include "c11/threads.h"
#include "vulkan/vulkan.h"

struct panvk_device;

#ifdef VK_USE_PLATFORM_ANDROID_KHR

/* How long acquire waits for a producer sync_file before giving up (ms). */
#define PANVK_ANDROID_FENCE_TIMEOUT_MS 1000
/* how long the release path waits on the CPU for the frame whose
 * semaphores it consumes. Bounded so a stuck GPU cannot hang the app. */
#define PANVK_ANDROID_RELEASE_TIMEOUT_NS (2000ull * 1000 * 1000)

/* how panvk_QueueSignalReleaseImageANDROID decides between exporting a
 * real sync_file and waiting for the frame on the CPU.
 *
 * PANVK_ANDROID_RELEASE_MODE is read at vkCreateDevice and stored in the device
 * -- deliberately not cached process-wide, because the measurement runner
 * creates one device per cell in the same process and switches mode between
 * cells.
 */
enum panvk_android_release_mode {
   /* Export a fence whenever every wait semaphore is signed or pending (see
    * panvk_kbase_sync_peek); fall back to the CPU wait otherwise. */
   PANVK_ANDROID_RELEASE_AUTO = 0,
   /* Always the CPU wait (the pre- behaviour). */
   PANVK_ANDROID_RELEASE_CPU,
};

/* PANVK_KBASE_EXPORT_CHECK=1: poll every fd the release path exports and
 * compare the instant it becomes readable with the instant the completion cell
 * it was built from reaches its target.  "The fd was readable before the cell
 * reached the target" must never happen; if it does, the exported fence does not
 * actually cover the frame.
 */
#define PANVK_ANDROID_EXPORT_CHECK_ITEMS 4096
#define PANVK_ANDROID_EXPORT_CHECK_LAT 4096
/* PANVK_KBASE_SYNC_TARGET_COUNT (one completion cell per subqueue). */
#define PANVK_ANDROID_EXPORT_CHECK_MAX_PAIRS 3
/* After the fd has become readable, how long to keep looking for a cell that
 * has not been observed yet before calling it "not seen". */
#define PANVK_ANDROID_EXPORT_CHECK_GRACE_NS (5ull * 1000 * 1000)

struct panvk_android_export_check_item {
   int fd;                     /* our own dup() of the exported sync_file */
   uint64_t t_release;
   unsigned n_pairs;
   const volatile uint64_t *cell[PANVK_ANDROID_EXPORT_CHECK_MAX_PAIRS];
   uint64_t target[PANVK_ANDROID_EXPORT_CHECK_MAX_PAIRS];
};

struct panvk_android_release {
   enum panvk_android_release_mode mode;

   /* Release-path counters (maintained whether or not the check is on). */
   uint64_t calls, fast_calls, slow_calls, fast_fallbacks, fast_no_fence;
   uint64_t export_errors, merge_errors;

   /* PANVK_KBASE_EXPORT_CHECK=1 self-test. */
   bool check_on;
   bool thread_started;
   bool stop;
   thrd_t thread;
   mtx_t q_lock;
   cnd_t q_cond;
   struct panvk_android_export_check_item *items;
   unsigned head, tail, count;

   bool check_requested;
   uint64_t check_items, check_dropped, check_timeouts;
   uint64_t check_early;            /* items with at least one early pair */
   uint64_t check_pair_late, check_pair_early, check_pair_unseen;
   uint64_t worst_negative_ns;   /* max (cell visible - fd readable), diagnosis */
   uint64_t lat[PANVK_ANDROID_EXPORT_CHECK_LAT];
   unsigned n_lat;
};

void panvk_android_release_init(struct panvk_device *device);
void panvk_android_release_finish(struct panvk_device *device);

bool panvk_android_is_gralloc_image(const VkImageCreateInfo *pCreateInfo);

VkResult panvk_AcquireImageANDROID(VkDevice device, VkImage image,
                                   int nativeFenceFd, VkSemaphore semaphore,
                                   VkFence fence);

VkResult panvk_QueueSignalReleaseImageANDROID(VkQueue queue,
                                              uint32_t waitSemaphoreCount,
                                              const VkSemaphore *pWaitSemaphores,
                                              VkImage image,
                                              int *pNativeFenceFd);

VkResult panvk_android_create_gralloc_image(
   VkDevice device, const VkImageCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkImage *pImage);

VkResult panvk_android_get_wsi_memory(struct panvk_device *dev,
                                      const VkBindImageMemoryInfo *bind_info,
                                      VkDeviceMemory *out_mem_handle);

bool panvk_android_is_ahb_memory(const VkMemoryAllocateInfo *pAllocateInfo);

VkResult panvk_android_allocate_ahb_memory(
   VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
   const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory);

#else /* VK_USE_PLATFORM_ANDROID_KHR */

/* Non-Android builds have no Android release path; the per-device state and its
 * hooks compile away. */
static inline void
panvk_android_release_init(struct panvk_device *device)
{
}

static inline void
panvk_android_release_finish(struct panvk_device *device)
{
}

static inline bool
panvk_android_is_gralloc_image(const VkImageCreateInfo *pCreateInfo)
{
   return false;
}

static inline VkResult
panvk_android_create_gralloc_image(VkDevice device,
                                   const VkImageCreateInfo *pCreateInfo,
                                   const VkAllocationCallbacks *pAllocator,
                                   VkImage *pImage)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

static inline VkResult
panvk_android_get_wsi_memory(struct panvk_device *dev,
                             const VkBindImageMemoryInfo *bind_info,
                             VkDeviceMemory *out_mem_handle)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

static inline bool
panvk_android_is_ahb_memory(const VkMemoryAllocateInfo *pAllocateInfo)
{
   return false;
}

static inline VkResult
panvk_android_allocate_ahb_memory(VkDevice device,
                                  const VkMemoryAllocateInfo *pAllocateInfo,
                                  const VkAllocationCallbacks *pAllocator,
                                  VkDeviceMemory *pMemory)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

#endif /* VK_USE_PLATFORM_ANDROID_KHR */

#endif /* PANVK_ANDROID_H */
