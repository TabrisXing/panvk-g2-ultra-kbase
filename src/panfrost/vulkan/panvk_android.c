/*
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "panvk_android.h"

#include "panvk_device.h"
#include "panvk_image.h"

#include "drm-uapi/drm_fourcc.h"

#include "vndk/hardware_buffer.h"
#include "vulkan/vk_android_native_buffer.h"

#include "util/stack_array.h"

#include "vk_alloc.h"
#include "vk_android.h"
#include "vk_device_memory.h"
#include "vk_util.h"
#include "vk_fence.h"
#include "vk_queue.h"
#include "vk_semaphore.h"
#include "vk_sync.h"

#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <linux/sync_file.h>

#include "util/os_time.h"
#include "util/u_debug.h"

/* W140: u_gralloc's fallback backend (the one that is selected when no gralloc
 * mapper HAL is reachable -- e.g. in a plain container process, or on a device
 * whose gralloc module is not visible) reports DRM_FORMAT_MOD_INVALID to mean
 * "no modifier information available; the strides I hand back assume the
 * buffer is linear".  DRM_FORMAT_MOD_INVALID has no handler in
 * pan_image_layout_init(), which dereferences the (NULL) handler and crashes;
 * normalise it to LINEAR, which is what the fallback description promises.
 */
static void
panvk_android_normalize_modifier(VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_info)
{
   if (mod_info->drmFormatModifier == DRM_FORMAT_MOD_INVALID)
      mod_info->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
}

bool
panvk_android_is_gralloc_image(const VkImageCreateInfo *pCreateInfo)
{
   vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
      switch ((uint32_t)sType) {
      case VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID:
         return true;
      case VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR: {
         const VkImageSwapchainCreateInfoKHR *swapchain_info = ext;
         if (swapchain_info->swapchain != VK_NULL_HANDLE)
            return true;
         break;
      }
      case VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO: {
         const VkExternalMemoryImageCreateInfo *external_info = ext;
         if (external_info->handleTypes &
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

static inline uint32_t
panvk_android_get_fd_mem_type_bits(VkDevice dev_handle, int dma_buf_fd)
{
   VK_FROM_HANDLE(vk_device, dev, dev_handle);

   VkMemoryFdPropertiesKHR fd_props = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
   };
   VkResult result = dev->dispatch_table.GetMemoryFdPropertiesKHR(
      dev_handle, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dma_buf_fd,
      &fd_props);
   return result == VK_SUCCESS ? fd_props.memoryTypeBits : 0;
}

static VkResult
panvk_android_get_image_mem_reqs(VkDevice dev_handle, VkImage img_handle,
                                 int dma_buf_fd,
                                 VkMemoryRequirements *out_mem_reqs)
{
   VK_FROM_HANDLE(vk_device, dev, dev_handle);
   VkMemoryRequirements mem_reqs;

   dev->dispatch_table.GetImageMemoryRequirements(dev_handle, img_handle,
                                                  &mem_reqs);

   const uint32_t fd_mem_type_bits =
      panvk_android_get_fd_mem_type_bits(dev_handle, dma_buf_fd);

   if (!(mem_reqs.memoryTypeBits & fd_mem_type_bits)) {
      return panvk_errorf(dev_handle, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "No compatible mem type: img req (%u), fd req (%u)",
                          mem_reqs.memoryTypeBits, fd_mem_type_bits);
   }

   mem_reqs.memoryTypeBits &= fd_mem_type_bits;
   *out_mem_reqs = mem_reqs;

   return VK_SUCCESS;
}

static VkResult
panvk_android_get_buffer_mem_reqs(VkDevice dev_handle, VkBuffer buf_handle,
                                  int dma_buf_fd,
                                  VkMemoryRequirements *out_mem_reqs)
{
   VK_FROM_HANDLE(vk_device, dev, dev_handle);
   VkMemoryRequirements mem_reqs;

   dev->dispatch_table.GetBufferMemoryRequirements(dev_handle, buf_handle,
                                                   &mem_reqs);

   const uint32_t fd_mem_type_bits =
      panvk_android_get_fd_mem_type_bits(dev_handle, dma_buf_fd);

   if (!(mem_reqs.memoryTypeBits & fd_mem_type_bits)) {
      return panvk_errorf(dev_handle, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "No compatible mem type: buf req (%u), fd req (%u)",
                          mem_reqs.memoryTypeBits, fd_mem_type_bits);
   }

   mem_reqs.memoryTypeBits &= fd_mem_type_bits;
   *out_mem_reqs = mem_reqs;

   return VK_SUCCESS;
}

static VkResult
panvk_android_anb_init(struct panvk_device *dev,
                       const VkImageCreateInfo *create_info,
                       struct panvk_image *img)
{
   VkResult result;

   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
   VkSubresourceLayout layouts[PANVK_MAX_PLANES];
   assert(vk_find_struct_const(create_info->pNext, NATIVE_BUFFER_ANDROID));

   /* The app that owns the gralloc buffer knows its real DRM format modifier
    * (it can decode it from the private handle); the u_gralloc backends we can
    * reach on this device fall back to "no information" and report
    * DRM_FORMAT_MOD_INVALID, and the layout they return for a large surface is
    * not usable (W150: 2364x1477 -> vkCreateImage returned
    * VK_ERROR_INITIALIZATION_FAILED while the same buffer imports fine once the
    * app's explicit layout is used).  So an explicit modifier from the app wins;
    * u_gralloc is only the fallback for buffers the app has no information
    * about.  Device proof: probe/tools/w141-modifier-from-handle.md (bit table)
    * and the W149 device window (default path failed, explicit LINEAR passed).
    */
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *app_mod_info =
      vk_find_struct_const(create_info->pNext,
                           IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);

   if (app_mod_info != NULL &&
       app_mod_info->drmFormatModifier != DRM_FORMAT_MOD_INVALID) {
      mod_info = *app_mod_info;
      const uint32_t nplanes =
         MIN2(app_mod_info->drmFormatModifierPlaneCount, PANVK_MAX_PLANES);

      for (uint32_t i = 0; i < nplanes; i++)
         layouts[i] = app_mod_info->pPlaneLayouts[i];
      mod_info.pPlaneLayouts = layouts;
      mesa_logi("panvk: ANB using the app's explicit modifier 0x%" PRIx64
                " (%u plane(s), rowPitch %" PRIu64 ")",
                (uint64_t)mod_info.drmFormatModifier, nplanes,
                nplanes ? (uint64_t)layouts[0].rowPitch : 0);
   } else {
      result = vk_android_get_anb_layout(create_info, &mod_info, layouts,
                                         PANVK_MAX_PLANES);
      if (result != VK_SUCCESS)
         return result;

      panvk_android_normalize_modifier(&mod_info);
      /* Record (do not act on) what the fallback handed us: this is the value
       * that used to fail on large surfaces.
       */
      mesa_logw("panvk: ANB falling back to u_gralloc: modifier 0x%" PRIx64
                " (%u plane(s), rowPitch %" PRIu64 ")",
                (uint64_t)mod_info.drmFormatModifier,
                mod_info.drmFormatModifierPlaneCount,
                mod_info.drmFormatModifierPlaneCount
                   ? (uint64_t)mod_info.pPlaneLayouts[0].rowPitch
                   : 0);
   }

   mod_info.pNext = create_info->pNext;
   const VkExternalMemoryImageCreateInfo external_info = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .pNext = &mod_info,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };

   VkImageCreateInfo local_create = *create_info;
   local_create.pNext = &external_info;
   return panvk_image_init(img, &local_create);
}

VkResult
panvk_android_create_gralloc_image(VkDevice device,
                                   const VkImageCreateInfo *pCreateInfo,
                                   const VkAllocationCallbacks *pAllocator,
                                   VkImage *pImage)
{
   VK_FROM_HANDLE(panvk_device, dev, device);
   VkResult result;

   struct panvk_image *img =
      vk_image_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*img));
   if (!img)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (!vk_image_is_android_native_buffer(&img->vk)) {
      result = vk_android_init_deferred_image(&dev->vk, &img->vk, pCreateInfo,
                                              pAllocator);
      if (result != VK_SUCCESS) {
         vk_image_destroy(&dev->vk, pAllocator, &img->vk);
         return panvk_error(device, result);
      }

      *pImage = panvk_image_to_handle(img);
      return VK_SUCCESS;
   }

   VkImageCreateInfo create_info = *pCreateInfo;
   create_info.tiling = img->vk.tiling =
      VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;

   result = panvk_android_anb_init(dev, &create_info, img);
   if (result != VK_SUCCESS) {
      vk_image_destroy(&dev->vk, pAllocator, &img->vk);
      return panvk_error(device, result);
   }

   VkImage img_handle = panvk_image_to_handle(img);
   result = vk_android_import_anb(&dev->vk, &create_info, pAllocator, &img->vk);
   if (result != VK_SUCCESS) {
      dev->vk.dispatch_table.DestroyImage(device, img_handle, pAllocator);
      return panvk_error(device, result);
   }

   *pImage = img_handle;

   return VK_SUCCESS;
}

VkResult
panvk_android_get_wsi_memory(struct panvk_device *dev,
                             const VkBindImageMemoryInfo *bind_info,
                             VkDeviceMemory *out_mem_handle)
{
   VK_FROM_HANDLE(panvk_image, img, bind_info->image);
   VkImageCreateInfo *create_info = img->vk.android_deferred_create_info;
   VkResult result;

   assert(create_info);

   const VkNativeBufferANDROID *anb =
      vk_find_struct_const(bind_info->pNext, NATIVE_BUFFER_ANDROID);

   /* Inject ANB into the deferred pNext chain to leverage the existing common
    * Android helper vk_android_get_anb_layout, which could be refactored to
    * take ANB directly instead.
    */
   VkNativeBufferANDROID local_anb = *anb;
   local_anb.pNext = create_info->pNext;
   create_info->pNext = &local_anb;
   result = panvk_android_anb_init(dev, create_info, img);
   if (result != VK_SUCCESS)
      return result;

   result =
      vk_android_import_anb_memory(&dev->vk, &img->vk, anb, &dev->vk.alloc);
   if (result != VK_SUCCESS)
      return result;

   *out_mem_handle = img->vk.anb_memory;

   return VK_SUCCESS;
}

static VkResult
panvk_android_ahb_image_init(struct AHardwareBuffer *ahb,
                             struct panvk_image *img)
{
   VkResult result;

   assert(img->vk.android_deferred_create_info);

   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
   VkSubresourceLayout layouts[PANVK_MAX_PLANES];
   result =
      vk_android_get_ahb_layout(ahb, &mod_info, layouts, PANVK_MAX_PLANES);
   if (result != VK_SUCCESS)
      return result;
   panvk_android_normalize_modifier(&mod_info);
   __vk_append_struct(img->vk.android_deferred_create_info, &mod_info);

   VkExternalMemoryImageCreateInfo external_info = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   __vk_append_struct(img->vk.android_deferred_create_info, &external_info);

   result = panvk_image_init(img, img->vk.android_deferred_create_info);
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

static VkResult
panvk_android_import_ahb_memory(VkDevice device,
                                const VkMemoryAllocateInfo *pAllocateInfo,
                                struct AHardwareBuffer *ahb,
                                const VkAllocationCallbacks *pAllocator,
                                VkDeviceMemory *pMemory)
{
   VK_FROM_HANDLE(vk_device, dev, device);
   const native_handle_t *handle = AHardwareBuffer_getNativeHandle(ahb);
   assert(handle && handle->numFds > 0);
   int dma_buf_fd = handle->data[0];
   VkResult result;

   VkImage img_handle = VK_NULL_HANDLE;
   VkBuffer buf_handle = VK_NULL_HANDLE;
   VkMemoryRequirements mem_reqs;

   /* Fix allocationSize and memoryTypeIndex. */
   const VkMemoryDedicatedAllocateInfo *dedicated_info = vk_find_struct_const(
      pAllocateInfo->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
   if (dedicated_info && dedicated_info->image != VK_NULL_HANDLE) {
      img_handle = dedicated_info->image;
      VK_FROM_HANDLE(panvk_image, img, img_handle);
      result = panvk_android_ahb_image_init(ahb, img);
      if (result == VK_SUCCESS) {
         result = panvk_android_get_image_mem_reqs(device, img_handle,
                                                   dma_buf_fd, &mem_reqs);
      }
   } else if (dedicated_info && dedicated_info->buffer != VK_NULL_HANDLE) {
      buf_handle = dedicated_info->buffer;
      result = panvk_android_get_buffer_mem_reqs(device, buf_handle, dma_buf_fd,
                                                 &mem_reqs);
      if (result == VK_SUCCESS &&
          pAllocateInfo->allocationSize > mem_reqs.size) {
         /* For AHB VkBuffer import, the allocationSize comes from the raw
          * external AHB props query and it can be larger than the underlying
          * buffer memory requirement. So we must respect the allocationSize
          * for the actual mem import to support mapping the whole AHB size,
          * and the dedicated buffer info has to be stripped to obey the spec.
          */
         mem_reqs.size = pAllocateInfo->allocationSize;
         buf_handle = VK_NULL_HANDLE;
      }
   } else {
      mem_reqs.size = pAllocateInfo->allocationSize;
      mem_reqs.memoryTypeBits =
         panvk_android_get_fd_mem_type_bits(device, dma_buf_fd);
      result = mem_reqs.memoryTypeBits ? VK_SUCCESS
                                       : VK_ERROR_INVALID_EXTERNAL_HANDLE;
   }
   if (result != VK_SUCCESS)
      return result;

   /* Override to a compatible memory type if needed. */
   uint32_t mem_type_index = pAllocateInfo->memoryTypeIndex;
   if (!((1 << mem_type_index) & mem_reqs.memoryTypeBits))
      mem_type_index = ffs(mem_reqs.memoryTypeBits) - 1;

   int dup_fd = os_dupfd_cloexec(dma_buf_fd);
   if (dup_fd < 0) {
      return (errno == EMFILE) ? VK_ERROR_TOO_MANY_OBJECTS
                               : VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   /* Always chain dedicated info for simplicity, since the spec allows both
    * image and buffer to be VK_NULL_HANDLE.
    */
   const VkMemoryDedicatedAllocateInfo local_dedicated_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .image = img_handle,
      .buffer = buf_handle,
   };
   const VkImportMemoryFdInfoKHR fd_info = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .pNext = &local_dedicated_info,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      .fd = dup_fd,
   };
   const VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &fd_info,
      .allocationSize = mem_reqs.size,
      .memoryTypeIndex = mem_type_index,
   };
   result = dev->dispatch_table.AllocateMemory(device, &alloc_info, pAllocator,
                                               pMemory);
   if (result != VK_SUCCESS)
      close(dup_fd);

   return result;
}

bool
panvk_android_is_ahb_memory(const VkMemoryAllocateInfo *pAllocateInfo)
{
   vk_foreach_struct_const(sType, ext, pAllocateInfo->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID:
         return true;
      case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO:
         return ((const VkExportMemoryAllocateInfo *)ext)->handleTypes ==
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
      default:
         break;
      }
   }
   return false;
}

VkResult
panvk_android_allocate_ahb_memory(VkDevice device,
                                  const VkMemoryAllocateInfo *pAllocateInfo,
                                  const VkAllocationCallbacks *pAllocator,
                                  VkDeviceMemory *pMemory)
{
   struct AHardwareBuffer *ahb;
   VkResult result;

   const VkImportAndroidHardwareBufferInfoANDROID *ahb_info =
      vk_find_struct_const(pAllocateInfo->pNext,
                           IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID);
   if (ahb_info) {
      ahb = ahb_info->buffer;
      AHardwareBuffer_acquire(ahb);
   } else {
      ahb = vk_alloc_ahardware_buffer(pAllocateInfo);
      if (!ahb)
         return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   result = panvk_android_import_ahb_memory(device, pAllocateInfo, ahb,
                                            pAllocator, pMemory);
   if (result != VK_SUCCESS) {
      AHardwareBuffer_release(ahb);
      return panvk_error(device, result);
   }

   VK_FROM_HANDLE(vk_device_memory, mem, *pMemory);
   assert(!mem->ahardware_buffer);
   mem->ahardware_buffer = ahb;

   return VK_SUCCESS;
}

/* -------------------------------------------------------------------------
 * W139: the Android WSI entry points whose common implementation cannot work on
 * kbase, because kbase's vk_sync has no sync_file support
 * (panvk_kbase_sync_import_sync_file()/export_sync_file() are stubs).
 * ---------------------------------------------------------------------- */

/* (p) step 2c: the acquire path is per frame, so its diagnostic
 * (and the release side's) belongs behind a trace switch; defined below with
 * the release path but needed here too. */
static bool panvk_android_release_trace(void);

VKAPI_ATTR VkResult VKAPI_CALL
panvk_AcquireImageANDROID(VkDevice device_h, VkImage image, int nativeFenceFd,
                          VkSemaphore semaphore, VkFence fence)
{
   VK_FROM_HANDLE(panvk_device, device, device_h);
   M422C_TL_ACQUIRE();

   if (nativeFenceFd >= 0) {
      /* vk_common_AcquireImageANDROID imports the fence into a semaphore/fence,
       * which on kbase fails.  A sync_file fd is a one-shot fence that becomes
       * readable once it signals, so wait for the producer on the CPU instead.
       * Bounded on purpose: a fence that never signals must not hang the app
       * forever. */
      struct pollfd pfd = {.fd = nativeFenceFd, .events = POLLIN};
      int ret;

      do {
         ret = poll(&pfd, 1, PANVK_ANDROID_FENCE_TIMEOUT_MS);
      } while (ret < 0 && errno == EINTR);

      close(nativeFenceFd);
      if (panvk_android_release_trace())
         mesa_logi("panvk: W139 acquire: CPU-polled fence fd (ret=%d), closed",
                   ret);
      if (ret < 0)
         return vk_error(device, VK_ERROR_UNKNOWN);
      if (ret == 0)
         return vk_error(device, VK_TIMEOUT);
   }

   /* The producer is done (we waited for its fence fd above), so the image is
    * available.  What the caller asks us to signal describes this acquire, not
    * our own rendering, so signalling it here is correct.  (Our own submissions
    * are asynchronous -- see the release side, which waits for them.) */
   if (fence != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_fence, f, fence);
      vk_sync_signal(&device->vk, vk_fence_get_active_sync(f), 1);
   }
   if (semaphore != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_semaphore, sem, semaphore);
      if (sem->temporary == NULL) {
         /* mark this sync as the swapchain-acquire one so the submit
          * path's wait account can tell it from an ordinary binary semaphore.
          * The acquired sync_file is waited for on the CPU two blocks above, so
          * by the time a submit waits on this semaphore it is an already
          * signalled binary sync like any other. */
         struct vk_sync *acq_sync = vk_semaphore_get_active_sync(sem);

         M419_NOTE_ACQUIRE_SYNC(acq_sync);
         vk_sync_signal(&device->vk, acq_sync, 1);
      }
   }

   return VK_SUCCESS;
}
/* ---------------------------------------------------------------------------
 * the release path.
 *
 * vkQueuePresentKHR hands the frame's render-finished semaphore to
 * vkQueueSignalReleaseImageANDROID and expects a fence fd back. Until 
 * this backend could not make one, so it waited for the frame on the CPU and
 * returned -1 ("there is nothing to wait for") -- correct, but it serialises
 * the application against the GPU.
 *
 * The KCPU export primitive turns "the u64 at this address reaches this
 * value" into a real sync_file fd, and with the deferred (kbase_cpu_sync)
 * submit a semaphore signalled by a still-in-flight submission *is* such a
 * pair: panvk_kbase_sync_set_pending() records the queue and, per subqueue, the
 * completion seqno the GPU will write. Therefore:
 *
 * fast path: every wait semaphore is SIGNALED or PENDING -> export one fd per
 * pending (cell, target) pair, merge them with SYNC_IOC_MERGE and
 * hand the merged fd to the caller;
 * slow path: anything else -- a foreign sync type, RESET/WAITING/FAILED, a
 * failed export or merge, a lost device -- -> the CPU wait.
 *
 * Consuming the semaphores follows the runtime's own rule (vk_queue.c:246-296
 * with the cleanup at:204-212): a temporary import is stolen by the wait and
 * destroyed; a permanent binary payload is re-armed by the next submission's
 * set_pending() (the runtime only resets those when threaded submit is on,
 * which panvk never enables).
 * ------------------------------------------------------------------------- */

static bool
panvk_android_release_trace(void)
{
   /* PANVK_ANDROID_RELEASE_TRACE and PANVK_KBASE_TRACE are deleted;
    * the release path's per-submission logging was a measurement arm.
    */
   return false;
}

static enum panvk_android_release_mode
panvk_android_release_mode_from_env(void)
{
   /* PANVK_ANDROID_RELEASE_MODE is deleted; `auto` (the KCPU sync_file
    * export fast path) is the only behaviour. `cpu` was the A/B arm of
    * .
    */
   return PANVK_ANDROID_RELEASE_AUTO;
}

/* ---------------------------------------------------------------------------
 * PANVK_KBASE_EXPORT_CHECK=1: does the fd the fast path hands out actually
 * cover the frame?
 *
 * The background thread polls the fd it was given (always our own dup(); the
 * application owns the original) and, in the same loop iteration, the
 * completion cells that fd was built from.  Cells are sampled *before* the fd,
 * so a pair that becomes true between two iterations is recorded as "cell
 * first, then fd" instead of as a false "fd before cell".
 * ------------------------------------------------------------------------- */
static int
panvk_android_export_check_thread(void *arg)
{
   struct panvk_android_release *st = arg;

   mtx_lock(&st->q_lock);
   for (;;) {
      struct panvk_android_export_check_item it;
      bool cell_seen[PANVK_ANDROID_EXPORT_CHECK_MAX_PAIRS] = {false};
      uint64_t t_cell[PANVK_ANDROID_EXPORT_CHECK_MAX_PAIRS] = {0};
      bool fd_ready = false, all_seen = true, early = false;
      uint64_t t_fd = 0, deadline, fd_grace = 0;

      while (st->count == 0 && !st->stop)
         cnd_wait(&st->q_cond, &st->q_lock);
      if (st->count == 0) {
         if (st->stop)
            break;
         continue;
      }

      it = st->items[st->head];
      st->head = (st->head + 1) % PANVK_ANDROID_EXPORT_CHECK_ITEMS;
      st->count--;
      mtx_unlock(&st->q_lock);

      deadline = it.t_release + PANVK_ANDROID_RELEASE_TIMEOUT_NS;
      for (;;) {
         const uint64_t now = os_time_get_nano();

         all_seen = true;
         for (unsigned p = 0; p < it.n_pairs; p++) {
            if (!cell_seen[p] && *it.cell[p] >= it.target[p]) {
               cell_seen[p] = true;
               t_cell[p] = os_time_get_nano();
            }
            all_seen &= cell_seen[p];
         }

         if (!fd_ready) {
            struct pollfd pf = {.fd = it.fd, .events = POLLIN};

            if (poll(&pf, 1, 0) > 0 && (pf.revents & POLLIN)) {
               fd_ready = true;
               t_fd = os_time_get_nano();
            }
         }

         if (fd_ready && all_seen)
            break;
         if (fd_ready && fd_grace == 0)
            fd_grace = now + PANVK_ANDROID_EXPORT_CHECK_GRACE_NS;
         if (fd_grace != 0 && now > fd_grace)
            break;
         if (now > deadline)
            break;
         usleep(20);
      }

      mtx_lock(&st->q_lock);
      st->check_items++;
      if (!fd_ready) {
         st->check_timeouts++;
      } else {
         for (unsigned p = 0; p < it.n_pairs; p++) {
            if (!cell_seen[p]) {
               st->check_pair_unseen++;
            } else if (t_fd < t_cell[p]) {
               st->check_pair_early++;
               early = true;
               if (t_cell[p] - t_fd > st->worst_negative_ns)
                  st->worst_negative_ns = t_cell[p] - t_fd;
            } else {
               st->check_pair_late++;
               if (st->n_lat < PANVK_ANDROID_EXPORT_CHECK_LAT)
                  st->lat[st->n_lat++] = t_fd - t_cell[p];
            }
         }
         if (early)
            st->check_early++;
      }
      mtx_unlock(&st->q_lock);

      close(it.fd);
   }
   mtx_unlock(&st->q_lock);

   return 0;
}

static void
panvk_android_export_check_push(struct panvk_android_release *st, int fd,
                                const volatile uint64_t **cells,
                                const uint64_t *targets, unsigned n_pairs)
{
   struct panvk_android_export_check_item *it;
   const int my_fd = dup(fd);

   if (my_fd < 0)
      return;

   mtx_lock(&st->q_lock);
   if (st->count == PANVK_ANDROID_EXPORT_CHECK_ITEMS) {
      st->check_dropped++;
      mtx_unlock(&st->q_lock);
      close(my_fd);
      return;
   }

   it = &st->items[st->tail];
   memset(it, 0, sizeof(*it));
   it->fd = my_fd;
   it->t_release = os_time_get_nano();
   for (unsigned p = 0; p < n_pairs; p++) {
      if (cells[p] == NULL ||
          it->n_pairs == PANVK_ANDROID_EXPORT_CHECK_MAX_PAIRS)
         continue;
      it->cell[it->n_pairs] = cells[p];
      it->target[it->n_pairs] = targets[p];
      it->n_pairs++;
   }
   if (it->n_pairs == 0) {
      close(my_fd);
      mtx_unlock(&st->q_lock);
      return;
   }

   st->tail = (st->tail + 1) % PANVK_ANDROID_EXPORT_CHECK_ITEMS;
   st->count++;
   cnd_signal(&st->q_cond);
   mtx_unlock(&st->q_lock);
}

static int
panvk_android_export_cmp_u64(const void *a, const void *b)
{
   const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;

   return x < y ? -1 : x > y ? 1 : 0;
}

static void
panvk_android_release_report(struct panvk_android_release *st)
{
   mesa_logi("panvk:  release summary mode=%s calls=%" PRIu64
             " fast=%" PRIu64 " slow=%" PRIu64 " fast_fallbacks=%" PRIu64
             " fast_no_fence=%" PRIu64 " export_errors=%" PRIu64
             " merge_errors=%" PRIu64,
             st->mode == PANVK_ANDROID_RELEASE_CPU ? "cpu" : "auto", st->calls,
             st->fast_calls, st->slow_calls, st->fast_fallbacks,
             st->fast_no_fence, st->export_errors, st->merge_errors);

   if (!st->check_requested)
      return;

   mesa_logi("panvk:  export check: items=%" PRIu64 " dropped=%" PRIu64
             " timeouts=%" PRIu64 " | items-with-fd-before-cell=%" PRIu64
             " | pairs early=%" PRIu64 " late=%" PRIu64 " unseen=%" PRIu64
             " worst-negative=%" PRIu64 " ns",
             st->check_items, st->check_dropped, st->check_timeouts,
             st->check_early, st->check_pair_early, st->check_pair_late,
             st->check_pair_unseen, st->worst_negative_ns);
   if (st->n_lat == 0) {
      mesa_logi("panvk:  export check: fd-readable-minus-cell-visible: "
                "no samples");
      return;
   }
   qsort(st->lat, st->n_lat, sizeof(st->lat[0]), panvk_android_export_cmp_u64);
   mesa_logi("panvk:  export check: fd-readable-minus-cell-visible: "
             "n=%u p50=%" PRIu64 " ns p90=%" PRIu64 " ns min=%" PRIu64
             " ns max=%" PRIu64 " ns",
             st->n_lat, st->lat[st->n_lat / 2], st->lat[(st->n_lat * 9) / 10],
             st->lat[0], st->lat[st->n_lat - 1]);
}

void
panvk_android_release_init(struct panvk_device *device)
{
   struct panvk_android_release *st = &device->android_release;

   memset(st, 0, sizeof(*st));
   st->mode = panvk_android_release_mode_from_env();
   /* PANVK_KBASE_EXPORT_CHECK is deleted; the fd-vs-cell
    * self-check arm is off. */
   st->check_requested = false;
   st->check_on = st->check_requested;

   if (st->check_on)
      st->items = calloc(PANVK_ANDROID_EXPORT_CHECK_ITEMS, sizeof(*st->items));
   if (st->check_on && st->items == NULL) {
      mesa_loge("panvk: export check: item ring could not be allocated");
      st->check_on = false;
   }
   if (st->check_on) {
      if (mtx_init(&st->q_lock, mtx_plain) != thrd_success ||
          cnd_init(&st->q_cond) != thrd_success) {
         mesa_loge("panvk: export check: sync objects could not be created");
         free(st->items);
         st->items = NULL;
         st->check_on = false;
      } else if (thrd_create(&st->thread, panvk_android_export_check_thread,
                             st) != thrd_success) {
         mesa_loge("panvk: export check: thread could not be started");
         cnd_destroy(&st->q_cond);
         mtx_destroy(&st->q_lock);
         free(st->items);
         st->items = NULL;
         st->check_on = false;
      } else {
         st->thread_started = true;
      }
   }

   mesa_logi("panvk:  release mode=%s export_check=%d",
             st->mode == PANVK_ANDROID_RELEASE_CPU ? "cpu" : "auto",
             (int)st->check_on);
}

void
panvk_android_release_finish(struct panvk_device *device)
{
   struct panvk_android_release *st = &device->android_release;

   if (st->thread_started) {
      mtx_lock(&st->q_lock);
      st->stop = true;
      cnd_broadcast(&st->q_cond);
      mtx_unlock(&st->q_lock);
      thrd_join(st->thread, NULL);
      st->thread_started = false;
   }

   /* Close whatever the thread never got to (it is joined, so the ring is ours
    * alone now). */
   while (st->items != NULL && st->count > 0) {
      close(st->items[st->head].fd);
      st->head = (st->head + 1) % PANVK_ANDROID_EXPORT_CHECK_ITEMS;
      st->count--;
   }

   panvk_android_release_report(st);

   if (st->check_on) {
      cnd_destroy(&st->q_cond);
      mtx_destroy(&st->q_lock);
   }
   free(st->items);
   st->items = NULL;
   st->check_on = false;
}

/* Consume the wait semaphores the way a submit's wait does.  A temporary import
 * is stolen into the submit and destroyed there (vk_queue.c:272-276 with the
 * cleanup at :204-212); a permanent binary payload is not reset by the runtime
 * while threaded submit is off -- the next submission's
 * panvk_kbase_sync_set_pending() re-arms it. */
static void
panvk_android_release_consume(struct vk_device *device, uint32_t count,
                              const VkSemaphore *sems)
{
   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(vk_semaphore, sem, sems[i]);

      vk_semaphore_reset_temporary(device, sem);
   }
}

/* One entry per wait semaphore, plus the fds exported for it. */
#define PANVK_ANDROID_RELEASE_MAX_EXPORT_FDS 12

struct panvk_android_release_wait {
   enum panvk_kbase_sync_class cls;
   void *data;
   panvk_kbase_export_func export_fn;
   uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT];
};

static int
panvk_android_merge_fds(int *fds, unsigned n)
{
   int acc = fds[0];

   for (unsigned i = 1; i < n; i++) {
      struct sync_merge_data md = {
         .fd2 = fds[i],
         .fence = -1,
      };

      snprintf(md.name, sizeof(md.name), "panvk-release");
      if (ioctl(acc, SYNC_IOC_MERGE, &md) < 0) {
         const int err = errno;

         mesa_loge("panvk: release: SYNC_IOC_MERGE failed: %s", strerror(err));
         for (unsigned j = i; j < n; j++)
            close(fds[j]);
         close(acc);
         return -1;
      }
      close(fds[i]);
      close(acc);
      acc = md.fence;
   }

   return acc;
}

/* Returns VK_SUCCESS whether or not it handled the call; *ran says which. */
static VkResult
panvk_android_release_fast(struct vk_device *device, struct panvk_device *pdev,
                           uint32_t count, const VkSemaphore *sems, bool *ran,
                           int *out_fd)
{
   struct panvk_android_release *st = &pdev->android_release;
   int fds[PANVK_ANDROID_RELEASE_MAX_EXPORT_FDS];
   const volatile uint64_t *cells[PANVK_ANDROID_RELEASE_MAX_EXPORT_FDS];
   uint64_t tgts[PANVK_ANDROID_RELEASE_MAX_EXPORT_FDS];
   STACK_ARRAY(struct panvk_android_release_wait, waits, count);
   bool any_pending = false;
   unsigned n_fds = 0;

   *ran = false;
   *out_fd = -1;

   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(vk_semaphore, sem, sems[i]);
      struct vk_sync *sync = sem->temporary ? sem->temporary : &sem->permanent;

      waits[i] = (struct panvk_android_release_wait){0};
      waits[i].cls = panvk_kbase_sync_peek(sync, &waits[i].data,
                                           &waits[i].export_fn,
                                           waits[i].targets);
      if (waits[i].cls == PANVK_KBASE_SYNC_OTHER) {
         STACK_ARRAY_FINISH(waits);
         return VK_SUCCESS;
      }
      any_pending |= waits[i].cls == PANVK_KBASE_SYNC_PENDING;
   }

   if (!any_pending) {
      /* Everything the frame depends on is already complete. */
      panvk_android_release_consume(device, count, sems);
      st->fast_calls++;
      st->fast_no_fence++;
      *ran = true;
      if (panvk_android_release_trace())
         mesa_logi("panvk: release: %u semaphore(s) all signalled, -1", count);
      STACK_ARRAY_FINISH(waits);
      return VK_SUCCESS;
   }

   if ((uint64_t)count * PANVK_KBASE_SYNC_TARGET_COUNT >
       PANVK_ANDROID_RELEASE_MAX_EXPORT_FDS) {
      /* More pending pairs than the fast path will carry: use the CPU wait. */
      STACK_ARRAY_FINISH(waits);
      return VK_SUCCESS;
   }

   for (uint32_t i = 0; i < count; i++) {
      int f[PANVK_KBASE_SYNC_TARGET_COUNT];
      const volatile uint64_t *h[PANVK_KBASE_SYNC_TARGET_COUNT];
      int ret;

      if (waits[i].cls != PANVK_KBASE_SYNC_PENDING)
         continue;

      ret = waits[i].export_fn(waits[i].data, waits[i].targets, f, h);
      if (ret != 0) {
         for (unsigned j = 0; j < n_fds; j++)
            close(fds[j]);
         st->export_errors++;
         /* B.114(b): the CQS wait may already be queued with no fence behind
          * it.  Logged, not repaired this round. */
         mesa_loge("panvk: release: KCPU export failed (%d) for semaphore %u; "
                   "falling back to the CPU wait", ret, i);
         STACK_ARRAY_FINISH(waits);
         return VK_SUCCESS;
      }
      for (unsigned p = 0; p < PANVK_KBASE_SYNC_TARGET_COUNT; p++) {
         if (f[p] < 0)
            continue;
         fds[n_fds] = f[p];
         cells[n_fds] = h[p];
         tgts[n_fds] = waits[i].targets[p];
         n_fds++;
      }
   }

   if (n_fds == 0) {
      /* Pending, but no subqueue of that submission is armed: nothing left to
       * wait for. */
      panvk_android_release_consume(device, count, sems);
      st->fast_calls++;
      st->fast_no_fence++;
      *ran = true;
      STACK_ARRAY_FINISH(waits);
      return VK_SUCCESS;
   }

   const int fd = n_fds == 1 ? fds[0] : panvk_android_merge_fds(fds, n_fds);
   if (fd < 0) {
      st->merge_errors++;
      STACK_ARRAY_FINISH(waits);
      return VK_SUCCESS;
   }

   if (st->check_on)
      panvk_android_export_check_push(st, fd, cells, tgts, n_fds);

   panvk_android_release_consume(device, count, sems);
   st->fast_calls++;
   *ran = true;
   *out_fd = fd;
   if (panvk_android_release_trace())
      mesa_logi("panvk: release: %u semaphore(s) -> %u exported fd(s), "
                "fence fd=%d", count, n_fds, fd);
   STACK_ARRAY_FINISH(waits);
   return VK_SUCCESS;
}

/* /B.103 with the error handling: wait for the frame on the CPU.
 * Every failure is propagated instead of being reported as "VK_SUCCESS with no
 * fence" (which told the display the buffer was ready while the GPU was still
 * drawing into it). */
static VkResult
panvk_android_release_slow(VkQueue queue_h, struct vk_device *device,
                           uint32_t count, const VkSemaphore *sems, int *out_fd)
{
   const VkDevice device_h = vk_device_to_handle(device);
   const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence = VK_NULL_HANDLE;
   VkResult result;

   result = device->dispatch_table.CreateFence(device_h, &fence_info, NULL,
                                               &fence);
   if (result != VK_SUCCESS) {
      mesa_loge("panvk: release: CreateFence failed (%d)", (int)result);
      return result;
   }

   STACK_ARRAY(VkSemaphoreSubmitInfo, wait_infos, count);
   for (uint32_t i = 0; i < count; i++) {
      wait_infos[i] = (VkSemaphoreSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = sems[i],
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
   }
   const VkSubmitInfo2 submit_info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = count,
      .pWaitSemaphoreInfos = wait_infos,
   };
   result = device->dispatch_table.QueueSubmit2(queue_h, 1, &submit_info, fence);
   STACK_ARRAY_FINISH(wait_infos);

   if (result != VK_SUCCESS) {
      mesa_loge("panvk: release: the wait-only submission failed (%d)",
                (int)result);
   } else {
      result = device->dispatch_table.WaitForFences(device_h, 1, &fence, VK_TRUE,
                                                    PANVK_ANDROID_RELEASE_TIMEOUT_NS);
      if (result != VK_SUCCESS)
         mesa_loge("panvk: release: waiting for the frame's semaphores failed (%d)",
                   (int)result);
   }
   device->dispatch_table.DestroyFence(device_h, fence, NULL);

   *out_fd = -1;
   if (result == VK_SUCCESS && panvk_android_release_trace())
      mesa_logi("panvk: release: waited for %u semaphore(s) on the CPU, -1",
                count);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_QueueSignalReleaseImageANDROID(VkQueue queue_h, uint32_t waitSemaphoreCount,
                                     const VkSemaphore *pWaitSemaphores,
                                     VkImage image, int *pNativeFenceFd)
{
   (void)image;

   VK_FROM_HANDLE(vk_queue, queue, queue_h);
   struct vk_device *device = queue->base.device;
   VK_FROM_HANDLE(panvk_device, pdev, vk_device_to_handle(device));
#ifdef PANVK_KBASE_DIAG
   panvk_kbase_diag_present_inc();
#endif
   M421_TL(PANVK_M421_TL_PRESENT, 0, 0, 0);

   /* -1 = "there is no fence to wait for"; only ever returned when the work is
    * known to be complete. */
   *pNativeFenceFd = -1;

   if (waitSemaphoreCount == 0 || pWaitSemaphores == NULL)
      return VK_SUCCESS;

   pdev->android_release.calls++;

   /* A lost device must not be asked for more fences: the KCPU queue would be
    * fed waits that can never be satisfied and every later fence would sit
    * behind them (B.114(a)).  The caller has to learn about the loss rather
    * than receive a "ready" -1. */
   if (vk_queue_is_lost(queue) ||
       panvk_kbase_propagate_fault(device, "android release")) {
      panvk_kbase_lost_log(device, __FILE__, __LINE__, VK_ERROR_DEVICE_LOST,
                           "queueSignalReleaseImageANDROID: refuse to export "
                           "(queue_lost=%d)", (int)vk_queue_is_lost(queue));
      mesa_loge("panvk: release: device lost; no fence is exported");
      return VK_ERROR_DEVICE_LOST;
   }

   if (pdev->android_release.mode == PANVK_ANDROID_RELEASE_AUTO) {
      bool ran = false;
      const VkResult result =
         panvk_android_release_fast(device, pdev, waitSemaphoreCount,
                                    pWaitSemaphores, &ran, pNativeFenceFd);

      if (ran)
         return result;
      pdev->android_release.fast_fallbacks++;
   }

   pdev->android_release.slow_calls++;
   return panvk_android_release_slow(queue_h, device, waitSemaphoreCount,
                                     pWaitSemaphores, pNativeFenceFd);
}
