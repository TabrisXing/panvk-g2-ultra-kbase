/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_PHYSICAL_DEVICE_H
#define PANVK_PHYSICAL_DEVICE_H

#include <stdint.h>
#include <sys/types.h>

#include "panvk_instance.h"
#include "panvk_macros.h"

#include "vk_physical_device.h"
#include "vk_sync.h"
#include "vk_sync_timeline.h"
#include "vk_util.h"
#include "wsi_common.h"

#include "lib/kmod/pan_kmod.h"

struct pan_model;
struct pan_blendable_format;
struct pan_format;
struct panvk_instance;
/* panvk_kbase_native_timeline() takes the physical device (the switch is
 * per physical device now); the full definition is at the bottom of this file. */
struct panvk_physical_device;

/* Bind a kbase vk_sync to a 64-bit object that lives outside this vk_sync --
 * the backend's per-queue sync object, which the submit path signals with a
 * system-scope SYNC_ADD64.  From then on get_value()/wait() read *that*
 * address instead of the sync's own allocation.
 */
void panvk_kbase_sync_bind(struct vk_sync *sync, void *host_addr);

/* W153: submit/completion decoupling, after funnymdzz/mesa's kbase backend
 * (Mesa licensed; see W144-wait-compare/b-funnymdzz).  A submission no longer
 * waits for the GPU: it only records, per subqueue, the completion seqno this
 * submission will write, and arms each signal sync with those targets
 * ("pending").  The wait happens where the API asks for it (vkWaitForFences /
 * vkQueueWaitIdle / WSI), inside the sync type below.
 *
 * PANVK_KBASE_SYNC_TARGET_COUNT must be >= PANVK_SUBQUEUE_COUNT (asserted in
 * the CSF submit path).
 */
#define PANVK_KBASE_SYNC_TARGET_COUNT 3

typedef VkResult (*panvk_kbase_sync_wait_func)(
   void *data, const uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT],
   uint64_t abs_timeout_ns);

/* turn a pending payload's (cell, target) pairs into real sync_file fds
 * through the KCPU export primitive. `data`/`targets` are the ones the pending
 * payload carries; the cell's *GPU* address is only known to the per-arch queue
 * code (queue->progress[i].gpu), so this stays a per-arch function that the
 * shared Android release path reaches through this pointer -- panvk_android.c
 * is compiled once, not per arch.
 *
 * On success fds[i] is >= 0 for every subqueue that is armed and has a
 * non-zero target (and < 0 otherwise); hosts[i] (may be NULL) receives that
 * cell's host address for the export self-check. Returns 0, or a negative
 * errno after closing whatever it had already exported.
 */
typedef int (*panvk_kbase_export_func)(
   void *data, const uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT],
   int fds[PANVK_KBASE_SYNC_TARGET_COUNT],
   const volatile uint64_t *hosts[PANVK_KBASE_SYNC_TARGET_COUNT]);

VkResult kbase_cpu_sync_wait_many(struct vk_device *device, uint32_t wait_count,
                                 const struct vk_sync_wait *waits,
                                 enum vk_sync_wait_flags wait_flags,
                                 uint64_t abs_timeout_ns);

void panvk_kbase_sync_set_pending(
   struct vk_sync *sync, void *data, panvk_kbase_sync_wait_func wait,
   panvk_kbase_export_func export_fn,
   const uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT]);

/* what the Android release path may do with one submit-wait sync.
 *
 * The release fast path may only run when every wait semaphore is either
 * already complete or armed-but-not-yet-signalled; anything else (a sync that
 * is not our binary cpu sync at all -- e.g. the DRM-syncobj type, or a timeline
 * -- plus RESET/WAITING/FAILED) must fall back to the CPU wait.
 */
enum panvk_kbase_sync_class {
   PANVK_KBASE_SYNC_OTHER = 0,
   PANVK_KBASE_SYNC_SIGNALED,
   PANVK_KBASE_SYNC_PENDING,
};

enum panvk_kbase_sync_class
panvk_kbase_sync_peek(struct vk_sync *sync, void **data,
                      panvk_kbase_export_func *export_fn,
                      uint64_t targets[PANVK_KBASE_SYNC_TARGET_COUNT]);

/* W154: wait on a bare seqno cell -- a kbase group sync object the GPU writes
 * and the CPU reads -- without a vk_sync instance on it.  Same polling loop as
 * the kbase vk_sync wait (µs slice with reset-on-wakeup), so the decoupled
 * submit keeps the wait behaviour the default path was tuned to.
 */
VkResult panvk_kbase_wait_cell(struct vk_device *device,
                               const volatile uint64_t *cell, uint64_t target,
                               uint64_t abs_timeout_ns, const char *tag);

/* (measurement only, PANVK_KBASE_TIMING): the wrapper the backend copies
 * into the ring writes its own GPU SYSTEM_TIMESTAMP at five points of its
 * execution into the free 4 KiB block of the group sync object the completion
 * cell lives in (cells at [0,48), crumb slots at [2048,2096), object size
 * 2 * ALIGN_POT(3*16, 4096) = 8192 B). These are the two constants both sides
 * of that contract need: the emitter (panvk_vX_gpu_queue.c) and the reader. */
#define PANVK_KBASE_M309_TS_OFF 4096
#define PANVK_KBASE_M309_NTS 5
/* Each subqueue gets its own 64-byte block inside that region.  The three
 * completion cells are only 16 bytes apart (sync_va = base + q*16), so a
 * per-subqueue block is addressed relative to *that subqueue's* sync VA. */
#define PANVK_KBASE_M309_TS_STRIDE 64

static inline uint64_t
panvk_kbase_m309_ts_off(unsigned subqueue)
{
   return PANVK_KBASE_M309_TS_OFF + (uint64_t)subqueue * PANVK_KBASE_M309_TS_STRIDE;
}

/* Which subqueue's completion cell the next panvk_kbase_wait_cell()/vk_sync_wait
 * belongs to, so the timeline entry can attribute its instants. Set by
 * kbase_progress_wait(); -1 = unknown. Measurement only. */
void panvk_kbase_wait_set_subqueue(int idx);

#ifdef PANVK_KBASE_DIAG
/* step 3 (FPS triage). Everything here is DIAG-only; with the option
 * off the header, the definitions and every call site disappear. */
bool panvk_kbase_diag_busy_on(void);
void panvk_kbase_diag_busy_add(uint64_t t0, uint64_t t1);
void panvk_kbase_diag_wrapper_add(void);
void panvk_kbase_diag_flush2_add(void);
void panvk_kbase_diag_slot_wait_add(uint64_t waits, uint64_t ns);
void panvk_kbase_diag_rates_line(char *buf, size_t len, uint64_t submits_now);
#endif


/* PANVK_KBASE_DEFERRED_SYNC: 1 = decoupled, 0 = old blocking submit */


/* W173 arm Q (diagnostic, default off, NOT part of the fixed semantics): hold
 * an in-flight command buffer's chunk BOs out of the free list until the GPU
 * passes the target. */
bool panvk_kbase_w173_quarantine_on(void);

void panvk_kbase_w172_note_submit(const void *vk_cb, const void *pool,
                                  const volatile uint64_t *const *cells,
                                  const uint64_t *targets, unsigned n);
bool panvk_kbase_w172_pending_info(const void *vk_cb, uint64_t *targets,
                                   const volatile uint64_t **cells, unsigned *n);

bool panvk_kbase_deferred_sync(void);

/* the native timeline cell type. When PANVK_KBASE_NATIVE_TIMELINE=1
 * (default OFF) the kbase device registers `kbase_timeline_cell_type` as its
 * timeline sync type instead of the runtime's emulated `vk_sync_timeline`
 * wrapper, so the GPU carries the timeline waits and signals itself:
 * - GPU signal = SYNC_SET64(system) into the semaphore's CSF_EVENT cell,
 * emitted after the submission's completion markers;
 * - GPU wait = SYNC_WAIT64(>=) on that cell, emitted before the CALL;
 * - CPU signal = write the cell + MSYNC + CS_EVENT_SIGNAL;
 * - CPU wait = slice poll of the cell (no KCPU fd in this first stage);
 * - export = kbase_kmod_export_sync_file() on the same cell.
 * Binary semaphores and fences keep using kbase_cpu_sync unchanged.
 *
 * the switch is read PER PHYSICAL DEVICE (panvk_physical_device_init
 * stores it in `native_timeline`), not cached process-wide. mesa's
 * os_get_option()/debug_get_option() memoizes every name in a static hash table
 * and the old `static int on` did the same, so the first cell of the measurement
 * runner froze the mode for every later cell in the same process. getenv() is
 * what PANVK_ANDROID_RELEASE_MODE uses for exactly this reason, and the runner
 * builds a fresh instance -- and therefore a fresh physical device -- per cell,
 * so reading it here makes the switch per-cell.
 */
bool panvk_kbase_native_timeline(const struct panvk_physical_device *pdev);

/* True for a vk_sync created from kbase_timeline_cell_type.  Lets the submit
 * path (csf/panvk_vX_gpu_queue.c) tell the GPU-carried timeline waits/signals
 * apart from the CPU-carried kbase_cpu_sync ones without knowing the type
 * object. */
bool panvk_kbase_is_timeline_cell(const struct vk_sync *sync);

/* The cell's GPU address (SAME_VA: also its host address). */
uint64_t panvk_kbase_timeline_cell_va(const struct vk_sync *sync);

/* Called by the submit path when it compiles the GPU SYNC_SET64 for this sync,
 * so a later export_sync_file() waits for the value that signal will write. */
void panvk_kbase_timeline_cell_arm(struct vk_sync *sync, uint64_t value);

/* (2d): dump every live native timeline cell (address + current value),
 * used by the failure classifier. */
void panvk_kbase_timeline_cell_dump(void);

/* stop the backward sampler (panvk_physical_device_finish()). */
void panvk_kbase_timeline_sampler_stop(void);
void panvk_kbase_timeline_note_op(uint64_t va, bool is_wait, uint64_t value);


/* (p): every DEVICE_LOST / lost-marking path reports itself. Error paths
 * only, so the hot path pays nothing; a per-process cap keeps a pathological
 * run from flooding the log. Prints the reason, the call site, the decoded
 * CSF fault (if any) and -- from the arch-side wrapper -- the per-subqueue
 * completion cells against the targets the driver last published. */
void panvk_kbase_lost_log(struct vk_device *vk_dev, const char *file, int line,
                          VkResult result, const char *fmt, ...)
   PRINTFLIKE(5, 6);

/* (p2): the diagnostic lines also go to a file we can read over adb (the
 * container's logcat polling missed every MESA line of the first real-device
 * diagnostic run). Declared in *every* build because the always-on lost logger
 * calls it; the implementation is a no-op unless PANVK_KBASE_DIAG is defined.
 * Override the path with PANVK_M403_FILE. */
void panvk_m403_file_log(const char *fmt, ...) PRINTFLIKE(1, 2);

/* bring-up diagnostics. instrumentation covered only
 * the DEVICE_LOST paths and the 5 s resource line, which is why "Eden sees 0
 * physical devices" had no log line anywhere. Everything below is
 * PANVK_KBASE_DIAG-only; with the switch off the macro expands to nothing, so
 * the diagnostic package is the only build whose bytes change. */
#ifdef PANVK_KBASE_DIAG
/* diagnostics (see kbase_kmod.c's 5 s resource line). Defined in
 * panvk_physical_device.c -- deliberately NOT in a panvk_vX_* file, which is
 * compiled once per arch and would give "multiple definition". */
#ifdef PANVK_KBASE_DIAG
unsigned panvk_kbase_diag_pushset_count(void);
unsigned panvk_kbase_diag_pushset_steal_count(void);
void panvk_kbase_diag_pushset_steal_inc(void);
/* diagnostics. */
unsigned panvk_kbase_diag_pushset_max_slots(void);
void panvk_kbase_diag_pushset_note_slots(unsigned slots);
unsigned panvk_kbase_diag_push_overflow_layouts(void);
void panvk_kbase_diag_push_overflow_layout_inc(void);
/* TLS attribution. */
unsigned panvk_kbase_diag_tls_bo_max(void);
unsigned panvk_kbase_diag_tls_per_thread(void);
void panvk_kbase_diag_tls_note(unsigned bo_size, unsigned per_thread);
const char *panvk_kbase_diag_queues_line(void);
void panvk_kbase_diag_pushset_add(int delta);
/* how many images the Android WSI released (PRESENT), in and out of
 * the timeline window, so the 5 s line can carry present=N/s. */
void panvk_kbase_diag_present_inc(void);
void panvk_kbase_diag_check_pushset_list(const struct list_head *head,
                                         const char *where);
void panvk_kbase_diag_set_queue_printer(const char *(*fn)(void));
#endif

#define M403_DIAG_LOGE(...)                                                    \
   do {                                                                        \
      mesa_loge(__VA_ARGS__);                                                  \
      panvk_m403_file_log(__VA_ARGS__);                                        \
   } while (0)
#else
#define M403_DIAG_LOGE(...) ((void)0)
#endif

#ifdef PANVK_KBASE_DIAG
/* (p) step 2b: live kbase_cpu_sync count for the resource logger
 * (kbase_kmod.c); diagnostic builds only. */
unsigned panvk_kbase_diag_sync_count(void);
#endif

/* W165: a decoded CSF fatal is propagated from every wait path. */
bool panvk_kbase_propagate_fault(struct vk_device *device, const char *where);

uint64_t panvk_kbase_sync_dev_addr(struct vk_sync *sync);



struct panvk_physical_device {
   struct vk_physical_device vk;

   /* True when the device was opened from a kbase node (/dev/mali0) rather
    * than a DRM node.  kbase has no DRM syncobj support.  Must not be the
    * first member: vk.base has to stay at offset 0.
    */
   bool is_kbase;

   /* PANVK_KBASE_NATIVE_TIMELINE for THIS physical device (read from
    * getenv() in panvk_physical_device_init, before get_device_sync_types()
    * picks the timeline sync type). Per physical device on purpose: the runner
    * switches the mode between cells of one process, and each cell makes a new
    * instance. Only ever true on kbase with the deferred sync path active.
    */
   bool native_timeline;

   struct {
      struct pan_kmod_dev *dev;
   } kmod;

   const struct pan_model *model;

   union {
      struct {
         struct {
            uint32_t chunk_size;
            uint32_t initial_chunks;
            uint32_t max_chunks;
         } tiler;
      } csf;
   };

   struct {
      dev_t primary_rdev;
      dev_t render_rdev;
   } drm;

   struct {
      const struct pan_blendable_format *blendable;
      const struct pan_format *all;
   } formats;

   char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
   uint8_t cache_uuid[VK_UUID_SIZE];

   struct {
      VkMemoryHeap heaps[1];
      uint32_t heap_count;

      VkMemoryType types[4];
      uint32_t type_count;

      uint64_t max_supported_va;
      alignas(8) uint64_t heap_used;
   } memory;

   struct vk_sync_type drm_syncobj_type;
   struct vk_sync_timeline_type sync_timeline_type;
   const struct vk_sync_type *sync_types[3];

   struct wsi_device wsi_device;

   uint64_t compute_core_mask;
   uint64_t fragment_core_mask;
};

VK_DEFINE_HANDLE_CASTS(panvk_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

static inline struct panvk_physical_device *
to_panvk_physical_device(struct vk_physical_device *phys_dev)
{
   return container_of(phys_dev, struct panvk_physical_device, vk);
}

float panvk_get_gpu_system_timestamp_period(
   const struct panvk_physical_device *device);

VkResult panvk_physical_device_init(struct panvk_physical_device *device,
                                    struct panvk_instance *instance,
                                    drmDevicePtr drm_device);

void panvk_physical_device_finish(struct panvk_physical_device *device);


VkSampleCountFlags panvk_get_sample_counts(unsigned arch,
                                           unsigned max_tib_size,
                                           unsigned max_cbuf_atts,
                                           unsigned format_size);

VkDeviceSize
panvk_get_max_resource_size(const struct panvk_physical_device *device);

VkDeviceSize
panvk_get_max_buffer_size(const struct panvk_physical_device *device);

#ifdef PAN_ARCH
void panvk_per_arch(get_physical_device_extensions)(
   const struct panvk_physical_device *device,
   const struct panvk_instance *instance,
   struct vk_device_extension_table *ext);

void panvk_per_arch(get_physical_device_features)(
   const struct panvk_instance *instance,
   const struct panvk_physical_device *device, struct vk_features *features);

void panvk_per_arch(get_physical_device_properties)(
   const struct panvk_instance *instance,
   const struct panvk_physical_device *device,
   struct vk_properties *properties);
#endif

#endif


/* ==========================================================================
 * step 1d: CPU-time account of the submit/synchronisation path.
 *
 * APPENDED *AFTER* THE INCLUDE GUARD ON PURPOSE. hard constraint is
 * that a build without -DPANVK_KBASE_DIAG is byte-identical to the build made
 * before the change. The bionic arm is compiled with -gline-tables-only, so
 * moving any existing source line moves.debug_line and every later
 * DW_AT_decl_line in.debug_info -- the.so bytes change even when the machine
 * code does not. Every call site is therefore a 1:1 line replacement and
 * every definition is appended at the end of its file, so that with the switch
 * off not one line number moves and the preprocessed output is unchanged.
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG
#ifndef PANVK_M412_DIAG_H
#define PANVK_M412_DIAG_H

/* The ten API entries this account covers.  The counters live in
 * panvk_physical_device.c (compiled once): a panvk_vX_* file is compiled once
 * per arch and linked together, so per-arch counters would collide. */
enum panvk_m412_ev {
   PANVK_M412_EV_QUEUE_SUBMIT = 0,
   PANVK_M412_EV_QUEUE_SUBMIT2,
   PANVK_M412_EV_WAIT_FENCES,
   PANVK_M412_EV_WAIT_SEMAPHORES,
   PANVK_M412_EV_GET_FENCE_STATUS,
   PANVK_M412_EV_GET_QUERY_RESULTS,
   PANVK_M412_EV_QUEUE_PRESENT,
   PANVK_M412_EV_ACQUIRE_NEXT_IMAGE,
   PANVK_M412_EV_BEGIN_CMD,
   PANVK_M412_EV_END_CMD,
   PANVK_M412_EV_COUNT,
};

void panvk_m412_api_enter(void);
void panvk_m412_api_leave(unsigned ev);
bool panvk_m412_busy_on(void);

/* panvk_kbase_wait_target() fast/slow classification (set at entry). */
void panvk_m412_wt_prologue(const void *ks, const volatile uint64_t *cell,
                            uint64_t target);
bool panvk_m412_wait_was_slow(void);

/* kbase_progress_wait() fast/slow classification (B.274: the slot allocator
 * calls it on every submission, and the CQS registration is paid even when the
 * cell is already there). */
void panvk_m412_pw_prologue(struct vk_device *device, const void *sync,
                            const volatile uint64_t *cell, uint64_t target);

/* Histogram of "the GPU wrote the completion cell" -> "the CPU noticed". */
void panvk_m412_hist_sample(uint64_t t_cpu, uint64_t tc_gpu);

/* Task C: the busy union is kept for ONE device (see the implementation
 * comment in panvk_physical_device.c); the other device's intervals are only
 * counted, so the report can show whether that assumption held. */
void panvk_m412_busy_add(const void *dev, uint64_t t0, uint64_t t1);
uint64_t panvk_m412_other_iv(void);
const char *panvk_m412_busy_str(double pct, uint64_t dropped);

void panvk_kbase_diag_cpu_line(char *buf, size_t len);

/* Only the OUTERMOST instrumented entrypoint of a thread is timed.  Without
 * this, vkQueueSubmit (vk_common_QueueSubmit -> dispatch_table.QueueSubmit2)
 * and vkQueuePresentKHR (wsi -> QueueSubmit2) would be counted twice and the
 * per-item sum would exceed the wall clock. */
#define M412_EV_PROLOGUE(ev) do { panvk_m412_api_enter(); } while (0)
#define M412_EV_RET(ev, r) (panvk_m412_api_leave((ev)), (r))

#define M412_WT_PROLOGUE(ks, cell, target)                                     \
   do {                                                                        \
      panvk_m412_wt_prologue((ks), (cell), (target));                          \
   } while (0)

#define M412_PW_PROLOGUE(device, sync, cell, target)                           \
   do {                                                                        \
      panvk_m412_pw_prologue((device), (sync), (cell), (target));              \
   } while (0)

/* The wrapper interval [tw0,tc] feeds the busy union and, on the slow
 * path only, the latency sample (`t1` is `tc`, the GPU timestamp of the
 * completion write). */
#define M412_BUSY_ADD(dev, t0, t1)                                             \
   do {                                                                        \
      const uint64_t _m412_now = os_time_get_nano();                           \
      panvk_m412_busy_add((dev), (t0), (t1));                                  \
      if (panvk_m412_wait_was_slow())                                          \
         panvk_m412_hist_sample(_m412_now, (t1));                              \
   } while (0)

#define M412_BUSY_ON() panvk_m412_busy_on()
#define M412_BUSY_STR(pct, dropped) panvk_m412_busy_str((pct), (dropped))
#define M412_OTHER_IV() panvk_m412_other_iv()

#endif /* PANVK_M412_DIAG_H */

#else /* !PANVK_KBASE_DIAG: every call site expands to nothing. */

/* also repairs a pre-existing wound: since t3 the two calls below
 * are *not* guarded by #ifdef PANVK_KBASE_DIAG while their declarations are, so
 * this arm has not compiled since (an implicit function declaration is an error
 * in C11). The macro forms exist in both builds, so the arm compiles again and
 * the call sites stay 1:1 line replacements. */
#define M412_EV_PROLOGUE(ev) do { } while (0)
#define M412_EV_RET(ev, r) (r)
#define M412_WT_PROLOGUE(ks, cell, target) do { } while (0)
#define M412_PW_PROLOGUE(device, sync, cell, target) do { } while (0)
#define M412_BUSY_ADD(dev, t0, t1) do { } while (0)
#define M412_BUSY_ON() (false)
#define M412_BUSY_STR(pct, dropped) ((const char *)"")
#define M412_OTHER_IV() (0)

#endif /* PANVK_KBASE_DIAG */


/* ==========================================================================
 * step 2-cap ("tex"): what did this draw actually sample, and is that
 * texture itself correct?
 *
 * APPENDED AFTER EVERYTHING ON PURPOSE. hard constraint is that
 * a build without -DPANVK_KBASE_DIAG is byte-identical to the build made before
 * the change: the diagnostic arms carry -gline-tables-only, so inserting one
 * line anywhere above existing code renumbers every later source line and
 * changes.debug_line (and therefore the.so bytes) even when no machine code
 * changes. So every definition of this step lives after the last line of its
 * file, and every call site is a 1:1 line replacement (the macro is appended on
 * the same physical line as an existing statement).
 *
 * With the switch off the macros below expand to nothing and nothing else of
 * this step exists.
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG
#ifndef PANVK_M412_2CAP_H
#define PANVK_M412_2CAP_H

#include <stdbool.h>
#include <stdint.h>

/* Process-wide VkImage histogram, from panvk_image_init(). */
void panvk_m412_cap_note_image(const void *image);

/* Descriptor-set -> VkImageView shadow map, fed by write_image_view_desc().
 * Keyed by (set, set->layout, binding, elem); the layout pointer is what makes
 * a recycled set address distinguishable from the set that was written. */
void panvk_m412_cap_note_iview(const void *set, const void *layout,
                               uint32_t binding, uint32_t elem,
                               const void *iview);
void panvk_m412_cap_clear_iview(const void *set, const void *layout,
                                uint32_t binding, uint32_t elem);
const void *panvk_m412_cap_lookup_iview(const void *set, const void *layout,
                                        uint32_t binding, uint32_t elem);

/* NIR discard/terminate/demote census, keyed by the compiled variant. */
void panvk_m412_cap_note_nir(const void *nir, const void *variant,
                             unsigned stage);
bool panvk_m412_cap_nir_flags(const void *variant, unsigned stage,
                              bool *discard, bool *terminate, bool *demote);

/* Append the histogram section to a FILE* (passed as void* to keep <stdio.h>
 * out of this header). */
void panvk_m412_cap_hist_dump(void *file);

#define M412_CAP_NOTE_IMAGE(image) panvk_m412_cap_note_image((image))

#define M412_CAP_NOTE_IVIEW(set, binding, elem, iview)                         \
   panvk_m412_cap_note_iview((set), (set)->layout, (binding), (elem), (iview))

#define M412_CAP_CLEAR_IVIEW(set, binding, elem)                               \
   panvk_m412_cap_clear_iview((set), (set)->layout, (binding), (elem))

#define M412_CAP_NOTE_NIR(nir, variant, stage)                                 \
   panvk_m412_cap_note_nir((nir), (variant), (stage))

#endif /* PANVK_M412_2CAP_H */

#else /* !PANVK_KBASE_DIAG: every hook of step 2-cap expands to nothing. */

#define M412_CAP_NOTE_IMAGE(image) do { } while (0)
#define M412_CAP_NOTE_IVIEW(set, binding, elem, iview) do { } while (0)
#define M412_CAP_CLEAR_IVIEW(set, binding, elem) do { } while (0)
#define M412_CAP_NOTE_NIR(nir, variant, stage) do { } while (0)

#endif /* PANVK_KBASE_DIAG */


/* ==========================================================================
 * step 1e (increment on the 1d block above): which mechanism ended the
 * slow path of panvk_kbase_wait_target() -- poll() waking us (the event
 * channel) or a slice timeout with a re-read of the completion cell.
 *
 * APPENDED AT THE VERY END OF THIS FILE (after the step 2-cap block) ON PURPOSE:
 * this header is included by every panvk TU and the diagnostic arms are built
 * with -gline-tables-only, so inserting a line anywhere above moves the line
 * numbers of everything below it and changes the object bytes. Appending here
 * moves nothing; with the switch off the block below only defines an empty
 * macro.
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG
#ifndef PANVK_M412_1E_DIAG_H
#define PANVK_M412_1E_DIAG_H

/* Called at the slow path's single exit (the trace site), where this
 * wait's own `slices`/`poll_wakeups` are already known. Only a wait that
 * really went around the loop is counted: a fast path (cell already at the
 * target) never calls poll(), i.e. both are 0. */
void panvk_m412_wt_wake(unsigned slices, unsigned poll_wakeups);

#define M412_WT_WAKE(slices, poll_wakeups)                                     \
   do {                                                                        \
      panvk_m412_wt_wake((slices), (poll_wakeups));                            \
   } while (0)

#endif /* PANVK_M412_1E_DIAG_H */
#else /* !PANVK_KBASE_DIAG */
#define M412_WT_WAKE(slices, poll_wakeups) do { } while (0)
#endif /* PANVK_KBASE_DIAG */


/* ==========================================================================
 * step 2 (submit -> GPU start): the wait-side hook.
 *
 * APPENDED AT THE VERY END OF THIS FILE (after the 1e block) ON PURPOSE:
 * this header is included by every panvk TU and the diagnostic arms are built
 * with -gline-tables-only, so inserting one line anywhere above moves the line
 * numbers of everything below it and changes the object bytes. With the switch
 * off the macro below expands to an empty statement and nothing else of this
 * step exists.
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG
#ifndef PANVK_M413_DIAG_H
#define PANVK_M413_DIAG_H

/* One call per wait that read the per-subqueue timestamp block.
 * cell THIS subqueue's group-sync cell -- the same value the wait path
 * holds as `host`, which is what identifies the subqueue (and the
 * record) without any shared mutable index
 * target the seqno this wait is for (identifies the wrapper)
 * tw0/nts/changed what the read of the block happened to see; the hook
 * keeps them in the signature but re-reads the block it wants (that
 * read is derived from the process-global subqueue index, see the
 * implementation) */
void panvk_m413_wait_sample(const void *cell, uint64_t target, uint64_t tw0,
                            unsigned nts, unsigned changed);

/* The ` DIAG SUBMITLAT` line printer (the kbase 5 s thread calls it). */
void panvk_kbase_diag_submitlat_line(char *buf, size_t len);

#define M413_WAIT_SAMPLE(block, target, tw0, nts, changed)                     \
   panvk_m413_wait_sample((block), (target), (tw0), (nts), (changed))

#endif /* PANVK_M413_DIAG_H */
#else /* !PANVK_KBASE_DIAG */
#define M413_WAIT_SAMPLE(block, target, tw0, nts, changed) do { } while (0)
#endif /* PANVK_KBASE_DIAG */


/* ==========================================================================
 * The frame capture walks the descriptor sets a draw actually used.  A push
 * descriptor set does not keep its layout: the push path assigns it for the
 * duration of the write and clears it again (the layout belongs to the pipeline
 * layout, not to the set), so from the draw hook a push set looks layout-less
 * and the capture would skip every texture it binds.  The push path notes the
 * layout here instead, and the capture reads it back.
 *
 * APPENDED AT THE VERY END OF THIS FILE ON PURPOSE (same reason as every block
 * above: a line inserted earlier renumbers later code and moves .debug_line).
 * With the switch off both macros expand to nothing.
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG
#ifndef PANVK_M419_CAP_H
#define PANVK_M419_CAP_H

void panvk_m412_cap_note_push_layout(const void *set, const void *layout);
const void *panvk_m412_cap_push_layout(const void *set);

#define M419_CAP_NOTE_PUSH_LAYOUT(set, layout)                                 \
   panvk_m412_cap_note_push_layout((set), (layout))

#endif /* PANVK_M419_CAP_H */
#else /* !PANVK_KBASE_DIAG */
#define M419_CAP_NOTE_PUSH_LAYOUT(set, layout) do { } while (0)
#endif /* PANVK_KBASE_DIAG */


/* ==========================================================================
 * where does one vkQueueSubmit spend its time?
 *
 * The submit path is accounted in six named pieces plus an explicit remainder,
 * and the pieces tile the whole instrumented API call by construction:
 *
 * runtime API entry -> our driver_submit entry (loader + runtime bookkeeping)
 * wait panvk_queue_submit_kbase_wait() (CPU waiting on semaphores)
 * slot wrapper-slot reuse guard wait
 * wrap wrapper generation
 * ring ring write + GROUP_SUBMIT/KICK
 * signal signal/fence processing
 * other everything else of the API call (total - the six pieces above)
 *
 * The caller's thread id and name are recorded too: the first question about a
 * 2.7 ms submit is which thread is paying it.
 *
 * Only the OUTERMOST instrumented API entry of a thread is accounted (the same
 * rule the CPU account uses), so a present -> submit2 nesting is not counted
 * twice and the sum of the pieces still equals that call's wall time.
 *
 * APPENDED AT THE END OF THE FILE: with the switch off every macro below
 * expands to nothing.
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG
#ifndef PANVK_M419_SUBMIT_H
#define PANVK_M419_SUBMIT_H

enum panvk_m419_seg {
   PANVK_M419_SEG_RUNTIME = 0,
   PANVK_M419_SEG_WAIT,
   PANVK_M419_SEG_SLOT,
   PANVK_M419_SEG_WRAP,
   PANVK_M419_SEG_RING,
   PANVK_M419_SEG_SIGNAL,
   PANVK_M419_SEG_OTHER,
   PANVK_M419_SEG_COUNT,
};

uint64_t panvk_m419_now(void);
void panvk_m419_seg_add(unsigned seg, uint64_t ns);
/* Entry of panvk_queue_submit()/panvk_queue_submit2()'s driver callback. */
void panvk_m419_driver_enter(void);
/* The wait segment booked inside panvk_queue_submit_ioctl() is subtracted from
 * the ioctl segment (ring) so the two cannot overlap. */
uint64_t panvk_m419_take_wait_ns(void);
uint64_t panvk_m419_take_slot_ns(void);
void panvk_m419_submit_api_account(uint64_t now);

/* The `PANVK-DIAG SUBMIT` line printer (the kbase 5 s thread calls it). */
void panvk_kbase_diag_submit_line(char *buf, size_t len);

#define M419_NOW() panvk_m419_now()
#define M419_SEG(seg, ns) panvk_m419_seg_add((seg), (ns))
#define M419_SEG_FROM(seg, t0)                                                 \
   panvk_m419_seg_add((seg), panvk_m419_now() - (t0))
#define M419_DRIVER_ENTER() panvk_m419_driver_enter()
#define M419_TAKE_WAIT_NS() panvk_m419_take_wait_ns()
#define M419_TAKE_SLOT_NS() panvk_m419_take_slot_ns()

#endif /* PANVK_M419_SUBMIT_H */

#else /* !PANVK_KBASE_DIAG */
#define M419_NOW() (0ull)
#define M419_SEG(seg, ns) do { } while (0)
#define M419_SEG_FROM(seg, t0) do { } while (0)
#define M419_DRIVER_ENTER() do { } while (0)
#define M419_TAKE_WAIT_NS() (0ull)
#define M419_TAKE_SLOT_NS() (0ull)
#endif /* PANVK_KBASE_DIAG */


/* ==========================================================================
 * what kind of sync object is the submit path's CPU wait actually spent
 * on?
 *
 * One submit waits on a whole set of sync objects in a single
 * vk_sync_wait_many(), so the measured wait time cannot be split per object by
 * construction. It CAN be split per *kind* whenever the set is homogeneous
 * (every wait of the submit is of one kind), which is the common case; a mixed
 * set only contributes to the per-kind object counts, never to a kind's time.
 *
 * The kinds are the ones this backend can actually produce:
 * acquire a swapchain-acquire semaphore (marked by the WSI acquire path)
 * binary an ordinary binary semaphore on the deferred kbase_cpu_sync type
 * timeline a simulated timeline point (vk_sync_timeline over the CPU type)
 * other anything else, e.g. the CSF 64-bit sync type
 * There is no "fence" bucket: vkQueueSubmit takes no fence waits, and the
 * VkFence waits the application makes are outside this path.
 *
 * APPENDED AT THE END OF THE FILE: with the switch off every macro below
 * expands to nothing.
 * ========================================================================== */
#ifndef PANVK_M420_WAITKIND_H
#define PANVK_M420_WAITKIND_H

/* Defined in every build: the submit path sizes a local array by it, and with
 * the switch off that array is simply never filled. */
enum panvk_m419_wait_kind {
   PANVK_M419_WAIT_ACQUIRE = 0,
   PANVK_M419_WAIT_BINARY,
   PANVK_M419_WAIT_TIMELINE,
   PANVK_M419_WAIT_OTHER,
   PANVK_M419_WAIT_KIND_COUNT,
   /* Not a kind: a submit whose wait set mixes several kinds.  Its time is
    * booked here so the per-kind times still tile the wait segment. */
   PANVK_M419_WAIT_MIXED = PANVK_M419_WAIT_KIND_COUNT,
   PANVK_M419_WAIT_BUCKETS,
};

#endif /* PANVK_M420_WAITKIND_H */

#ifdef PANVK_KBASE_DIAG
#ifndef PANVK_M420_WAITKIND_IMPL_H
#define PANVK_M420_WAITKIND_IMPL_H

unsigned panvk_m419_classify_sync(const void *sync);
void panvk_m419_wait_note(uint64_t ns, unsigned n_kinds, const unsigned *objs);
void panvk_m419_note_acquire_sync(const void *sync);

#define M419_CLASSIFY_SYNC(sync) panvk_m419_classify_sync((sync))
#define M419_WAIT_NOTE(ns, nk, objs) panvk_m419_wait_note((ns), (nk), (objs))
#define M419_NOTE_ACQUIRE_SYNC(sync) panvk_m419_note_acquire_sync((sync))

#endif /* PANVK_M420_WAITKIND_IMPL_H */
#else /* !PANVK_KBASE_DIAG */
#define M419_CLASSIFY_SYNC(sync) (0u)
#define M419_WAIT_NOTE(ns, nk, objs) do { } while (0)
#define M419_NOTE_ACQUIRE_SYNC(sync) do { } while (0)
#endif /* PANVK_KBASE_DIAG */

#ifndef PANVK_M421_TIMELINE_H
#define PANVK_M421_TIMELINE_H

#ifdef PANVK_KBASE_DIAG
/* The submit-path timeline: one record per event, CPU timestamp (see
 * panvk_vX_diag_capture.c).  Every record carries the submit sequence number
 * it belongs to, so a submit's CPU phases and its GPU wrapper timestamps --
 * which are on the same clock axis -- can be merged offline.
 */
enum panvk_m421_tl_type {
   PANVK_M421_TL_SUBMIT_ENTER = 1,
   PANVK_M421_TL_SUBMIT_EXIT,
   PANVK_M421_TL_WAIT_BEGIN,
   PANVK_M421_TL_WAIT_END,
   PANVK_M421_TL_WRAP_BEGIN,
   PANVK_M421_TL_WRAP_END,
   PANVK_M421_TL_RING_BEGIN,
   PANVK_M421_TL_RING_END,
   PANVK_M421_TL_SIGNAL_BEGIN,
   PANVK_M421_TL_SIGNAL_END,
   PANVK_M421_TL_PASS_BEGIN,
   PANVK_M421_TL_PASS_END,
   PANVK_M421_TL_PRESENT,
   PANVK_M421_TL_WRAPPER,
   PANVK_M421_TL_WRAPPER_TS,
   PANVK_M421_TL_SIGNAL_OBJ,
   PANVK_M421_TL_APPWAIT_ENTER,
   PANVK_M421_TL_APPWAIT_EXIT,
};

/* `what` of an application-side wait record. */
enum panvk_m421_appwait_kind {
   PANVK_M421_APPWAIT_FENCES = 0,
   PANVK_M421_APPWAIT_SEMAPHORES,
   PANVK_M421_APPWAIT_COUNTER,
};

void panvk_m421_tl(unsigned type, uint64_t a, uint64_t b, uint32_t aux);
/* Opens a submit sequence; the number comes back in every record of that
 * submit, including the ones emitted from the wrapper-generation loop. */
uint32_t panvk_m421_tl_submit_begin(uint32_t cmdbuf_count);
/* One wrapper, one record: the submit sequence, the subqueue, the index inside
 * the submit, its global tracker index `n`, the completion value it publishes
 * and whether it is the synthesized no-CALL wrapper. */
void panvk_m421_tl_wrapper(unsigned subqueue, unsigned index, uint32_t n,
                           uint64_t target, bool empty);
/* This submit will signal `sync`; the value is what a later wait can name. */
void panvk_m421_tl_signal_obj(const void *sync, uint64_t value);
/* What the app-side wait calls (vkWaitForFences / vkWaitSemaphores /
 * vkGetSemaphoreCounterValue) are about to wait for. */
void panvk_m421_tl_appwait_enter(unsigned what, uint64_t obj, uint64_t value);
void panvk_m421_tl_appwait_exit(unsigned what, uint64_t result);

/* The per-wrapper timestamp tracker. Every wrapper owns one 64 B entry
 * of a dedicated BO, so the five GPU timestamps a reader takes are the ones
 * *that* wrapper wrote (PITFALLS 155). `panvk_m421_track_wrapper` zeroes the
 * entry and returns its GPU address, or 0 when tracking is off. */
uint64_t panvk_m421_track_wrapper(struct panvk_device *dev, unsigned subqueue,
                                  unsigned index, uint64_t target, bool empty);
/* The CPU has finished writing the ring: stamp the doorbell instant for every
 * wrapper this thread handed out since the last call. */
void panvk_m421_track_kick(void);
/* The 5 s line's busy account, taken from the tracker (never from a sampled
 * read): union of every tracked wrapper's [tw0, tc], plus how many wrappers the
 * window had and how many of them had timestamps. */
void panvk_m421_track_line(char *buf, size_t len, double win_ms);
/* The window's timestamp table (called with a FILE*, passed as void* to keep
 * <stdio.h> out of this header). */
void panvk_m421_track_dump(void *file);

#define M421_TL(type, a, b, aux) panvk_m421_tl((type), (a), (b), (aux))
#define M421_TL_SUBMIT_BEGIN(n) panvk_m421_tl_submit_begin(n)
#define M421_TL_WRAPPER(subq, idx, n, target, empty)                           \
   panvk_m421_tl_wrapper((subq), (idx), (n), (target), (empty))
#define M421_TRACK_WRAPPER(dev, subq, idx, target, empty)                      \
   panvk_m421_track_wrapper((dev), (subq), (idx), (target), (empty))
#define M421_TRACK_KICK() panvk_m421_track_kick()
#define M421_TL_SIGNAL_OBJ(sync, value) panvk_m421_tl_signal_obj((sync), (value))
#define M421_TL_APPWAIT_ENTER(what, obj, value)                                \
   panvk_m421_tl_appwait_enter((what), (obj), (value))
#define M421_TL_APPWAIT_EXIT(what, result) panvk_m421_tl_appwait_exit((what), (result))
#else /* !PANVK_KBASE_DIAG */
#define M421_TL(type, a, b, aux) do { } while (0)
#define M421_TL_SUBMIT_BEGIN(n) (0)
#define M421_TL_WRAPPER(subq, idx, n, target, empty) do { } while (0)
#define M421_TRACK_WRAPPER(dev, subq, idx, target, empty) (0ull)
#define M421_TRACK_KICK() do { } while (0)
#define M421_TL_SIGNAL_OBJ(sync, value) do { } while (0)
#define M421_TL_APPWAIT_ENTER(what, obj, value) do { } while (0)
#define M421_TL_APPWAIT_EXIT(what, result) do { } while (0)
#endif /* PANVK_KBASE_DIAG */

#endif /* PANVK_M421_TIMELINE_H */

#ifdef PANVK_KBASE_DIAG
/* which `location` outputs the fragment shader's NIR writes. The 
 * census already caches one entry per compiled variant; this reads the
 * outputs_written bitmask out of that same entry, so a "the compiler never
 * emitted the store for location >= 1" can be told apart from "the GPU dropped
 * the render target". */
uint64_t panvk_m412_cap_nir_outputs(const void *variant, unsigned stage);
#endif


/* ==========================================================================
 * per-render-pass identity and per-pass GPU timestamps.
 *
 * The pass is the unit the frame is actually made of, so the submit-path
 * timeline alone cannot say where a frame's GPU time goes. This block gives
 * every render pass
 *
 * V0 the tiler subqueue reaches the pass (CmdBeginRendering)
 * V1 the pass's tiling is finished, before the fragment queue is notified
 * F0 the fragment subqueue reaches the pass, before it waits for tiling
 * F1 the wait for tiling is over, before RUN_FRAGMENT
 * F2 this pass's fragment job completed
 *
 * one 64 B entry of a dedicated 16 MiB BO, and records the pass's identity
 * (attachments, render area, draw counts, the commands recorded between this
 * pass and the previous one) next to it.
 *
 * APPENDED AT THE VERY END OF THIS FILE ON PURPOSE: the diagnostic arms are
 * built with -gline-tables-only, so inserting a line anywhere above renumbers
 * every later source line and changes.debug_line. All definitions live at the
 * end of csf/panvk_vX_diag_capture.c, and every call site replaces exactly one
 * line in place. With the switch off the macros below expand to nothing.
 * ========================================================================== */
#ifndef PANVK_M422C_DIAG_H
#define PANVK_M422C_DIAG_H

#ifdef PANVK_KBASE_DIAG
struct panvk_cmd_buffer;
struct panvk_device;

/* Command kinds of "what was recorded between this pass and the previous one".
 * The order is part of the dump format; append, never renumber. */
enum panvk_m422c_cmd {
   PANVK_M422C_CMD_BARRIER = 0,
   PANVK_M422C_CMD_COPY_B2I,
   PANVK_M422C_CMD_COPY_I2I,
   PANVK_M422C_CMD_COPY_I2B,
   PANVK_M422C_CMD_COPY_B2B,
   PANVK_M422C_CMD_BLIT,
   PANVK_M422C_CMD_RESOLVE,
   PANVK_M422C_CMD_CLEAR_IMAGE,
   PANVK_M422C_CMD_DISPATCH,
   PANVK_M422C_CMD_FILL_UPDATE,
   PANVK_M422C_CMD_QUERY,
   PANVK_M422C_CMD_EVENT,
   PANVK_M422C_CMD_COUNT,
};

/* A release-path frame boundary.  The app-facing vkQueuePresentKHR hook never
 * fired on the device (Eden presents through the Android WSI entrypoints), so
 * the frame is cut on these two instead. */
#define PANVK_M422C_TL_ACQUIRE 30

/* Cross-subqueue waits, by the reason the wait was emitted.  Every emission
 * point of this driver is listed here on purpose: the three subqueues appear to
 * finish together because they wait for each other, and "which wait" is the
 * question. */
enum panvk_m422c_xq {
   PANVK_M422C_XQ_BARRIER = 0, /* emit_barrier_insert_waits(): barrier deps */
   PANVK_M422C_XQ_TILING,      /* wait_finish_tiling(): fragment waits for VT */
   PANVK_M422C_XQ_DESC_RING,   /* cs_render_desc_ringbuf_reserve(): ring full */
   PANVK_M422C_XQ_OTHER,       /* other waits; the Cmd*Event2 calls are their
                                * own command class in the pass table */
   PANVK_M422C_XQ_COUNT,
};

void panvk_m422c_pass_begin(struct panvk_cmd_buffer *cmdbuf);
void panvk_m422c_pass_tiling_end(struct panvk_cmd_buffer *cmdbuf);
void panvk_m422c_pass_frag_wait_end(struct panvk_cmd_buffer *cmdbuf);
void panvk_m422c_pass_f2(struct panvk_cmd_buffer *cmdbuf);
void panvk_m422c_pass_end(struct panvk_cmd_buffer *cmdbuf);
void panvk_m422c_cmd(struct panvk_cmd_buffer *cmdbuf, unsigned what);
void panvk_m422c_draw(struct panvk_cmd_buffer *cmdbuf, unsigned n_draws);
void panvk_m422c_clear_att(struct panvk_cmd_buffer *cmdbuf);
void panvk_m422c_xq_wait(struct panvk_cmd_buffer *cmdbuf, unsigned what);
/* one pass-table line per barrier that reaches the command stream. */
struct panvk_cs_deps;
void panvk_m422c_barrier(struct panvk_cmd_buffer *cmdbuf,
                         const struct panvk_cs_deps *deps);
void panvk_m422c_stage_masks(struct panvk_cmd_buffer *cmdbuf, uint32_t src,
                             uint32_t dst);
/* one pass-table line per barrier *emission* (a merged union reaches
 * the stream once, however many barriers it folded), and one per deferred
 * invalidation that a subqueue performs before its next job. */
void panvk_m422c_barrier_emit(struct panvk_cmd_buffer *cmdbuf, uint32_t kind,
                              uint32_t mask);
/* the three stamps of a pass's four-part split. */
void panvk_m422c_stamp_va(struct panvk_cmd_buffer *cmdbuf);
void panvk_m422c_stamp_fa(struct panvk_cmd_buffer *cmdbuf);
void panvk_m422c_stamp_fb(struct panvk_cmd_buffer *cmdbuf);
/* the delayed stamp that marks this pass's tiling job as done. */
void panvk_m422c_pass_tiling_done(struct panvk_cmd_buffer *cmdbuf);
/* The pass table, written next to the timeline when its window closes. */
void panvk_m422c_dump(void);

#define M422C_PASS_BEGIN(c) panvk_m422c_pass_begin((c))
#define M422C_PASS_TILING_END(c) panvk_m422c_pass_tiling_end((c))
#define M422C_PASS_FRAG_WAIT_END(c) panvk_m422c_pass_frag_wait_end((c))
#define M422C_PASS_F2(c) panvk_m422c_pass_f2((c))
#define M422C_PASS_END(c) panvk_m422c_pass_end((c))
#define M422C_CMD(c, what) panvk_m422c_cmd((c), (what))
#define M422C_DRAW(c, n) panvk_m422c_draw((c), (n))
#define M422C_CLEAR_ATT(c) panvk_m422c_clear_att((c))
#define M422C_XQ_WAIT(c, what) panvk_m422c_xq_wait((c), (what))
#define M422C_BARRIER(c, d) panvk_m422c_barrier((c), (d))
#define M422C_BARRIER_EMIT(c, k, m) panvk_m422c_barrier_emit((c), (k), (m))
#define M422C_STAGE_MASKS(c, src, dst) panvk_m422c_stage_masks((c), (src), (dst))
#define M422C_STAMP_VA(c) panvk_m422c_stamp_va((c))
#define M422C_STAMP_FA(c) panvk_m422c_stamp_fa((c))
#define M422C_STAMP_FB(c) panvk_m422c_stamp_fb((c))
#define M422C_PASS_TILING_DONE(c) panvk_m422c_pass_tiling_done((c))

/* The GPU clock (KBASE_IOCTL_GET_CPU_GPU_TIMEINFO's cycle counter), sampled by
 * the kbase 5 s thread and by the two endpoints of the pass window. */
void kbase_m422c_hw_now(void);
void kbase_m422c_hw_append(char *buf, size_t len);
uint32_t kbase_m422c_hw_n(void);
const char *kbase_m422c_hw_state_name_at(uint32_t i, uint64_t *t_ns,
                                         uint32_t *mhz_x10);
#define M422C_TL_ACQUIRE() M421_TL(PANVK_M422C_TL_ACQUIRE, 0, 0, 0)
#else /* !PANVK_KBASE_DIAG */
#define M422C_PASS_BEGIN(c) do { } while (0)
#define M422C_PASS_TILING_END(c) do { } while (0)
#define M422C_PASS_FRAG_WAIT_END(c) do { } while (0)
#define M422C_PASS_F2(c) do { } while (0)
#define M422C_PASS_END(c) do { } while (0)
#define M422C_CMD(c, what) do { } while (0)
#define M422C_DRAW(c, n) do { } while (0)
#define M422C_CLEAR_ATT(c) do { } while (0)
#define M422C_XQ_WAIT(c, what) do { } while (0)
#define M422C_BARRIER(c, d) do { } while (0)
#define M422C_BARRIER_EMIT(c, k, m) do { } while (0)
#define M422C_STAGE_MASKS(c, src, dst) do { } while (0)
#define M422C_STAMP_VA(c) do { } while (0)
#define M422C_STAMP_FA(c) do { } while (0)
#define M422C_STAMP_FB(c) do { } while (0)
#define M422C_PASS_TILING_DONE(c) do { } while (0)
#define M422C_TL_ACQUIRE() do { } while (0)
#endif /* PANVK_KBASE_DIAG */

#endif /* PANVK_M422C_DIAG_H */
