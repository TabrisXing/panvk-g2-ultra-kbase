/*
 * Copyright © 2026
 * SPDX-License-Identifier: MIT
 */

/**
 * \file kbase_kmod.c
 *
 * Minimal kbase (Arm Mali kernel driver) backend.
 *
 * This backend exists to bring up a panvk physical device on devices whose GPU
 * is driven by the proprietary-but-GPL kbase kernel module (/dev/mali0) rather
 * than by panthor, so that enumeration and property queries work.
 *
 * It deliberately does NOT do any GPU work: no queue is created, no tiler heap
 * is allocated and no command stream is submitted.  Every op that would need
 * to touch the GPU is a stub that logs and fails, so that the next bring-up
 * stage can see exactly which entry point it reached.
 */

#include <assert.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <poll.h>
#include <sched.h>
#include <pthread.h>
#include <execinfo.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <sys/syscall.h>
#include <time.h>
#include "util/os_time.h"

/* EXEC_VA zone size: the vendor asks for 4 GiB (1<<32 bytes >> page shift). */
#define KBASE_EXEC_VA_PAGES (1ull << 20)


#include "kbase_kmod.h"
#include "kbase_ring_math.h"

#define MALI_USE_CSF 1
#include "kbase-uapi/gpu/arm/midgard/mali_kbase_ioctl.h"
#include "kbase-uapi/gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h"
#include "mali_base_csf_kernel.h"

#include "util/u_debug.h"

/* Forward declarations for helpers used by the early (BO lifecycle) code. */
static uint64_t kbase_ring_extract(const void *user_io, uint32_t blk);
static void kbase_w66_decode_wrapper(const uint8_t *buf, uint32_t len,
                                     uint64_t *call_target, uint32_t *call_len,
                                     uint64_t *completion, bool *have_call,
                                     uint64_t *sync_address);

#include <errno.h>
#include <inttypes.h>
#include <string.h>
#include <sys/stat.h>

/* --- W30 CTS session accounting ------------------------------------------
 *
 * A "session" is one approved automated run (see kbase-backend-ops.md): many
 * processes, thousands of KICKs, no per-process approval.  The runner cannot
 * see inside a test process, so the backend counts what decides whether the
 * session may continue -- KICKs issued and CSF notifications by class -- prints
 * the totals at exit, and writes an immediate marker line when something goes
 * wrong (a fault or a progress timeout), so the runner can stop the session
 * instead of waiting for the current chunk to time out.
 *
 * The marker file is only opened when KBASE_SESSION_MARKER names one, so
 * ordinary runs keep their previous behaviour.
 */
struct kbase_session_counters {
   unsigned kicks;
   unsigned notif_other;
   unsigned notif_cpu_dump;   /* W160: non-EVENT, non-group-error types */
   unsigned notif_group_error;
   unsigned faults;
   unsigned timeouts;
   /* advisory tiler-heap-OOM notifications. Deliberately NOT counted as
    * faults -- see kbase_kmod_csf_mark_fault(). */
   unsigned tiler_oom;
   bool exit_registered;
};

static struct kbase_session_counters g_session;

/* --- KICK_ONE / DOORBELL arm ---------------------------------
 *
 * Per-run accounting and state for the KICK policy arms. Everything here is
 * gated on kbase_m206_arm_on(); since that is TRUE by default
 * because KICK_ONE itself is the default policy, so the counters, the stall
 * probe and the exit dump are all part of the default path now. None of them
 * touches the command stream or the KICK/doorbell decisions.
 */
static struct {
   uint64_t ioctls;    /* KBASE_IOCTL_CS_QUEUE_KICK issued while the arm is on */
   uint64_t submits;   /* group_submit calls while the arm is on */
   uint64_t warmup;    /* submissions that ran the warm-up (kick every queue) */
   uint64_t steady;    /* submissions that ran the steady state */
   uint64_t doorbells; /* doorbell-page writes (KICK_DOORBELL / DOORBELL) */
   uint64_t kick_warmup;  /* KICKs issued by the warm-up phase */
   uint64_t kick_idle;    /* KICKs issued by the steady-state idle decision */
   uint64_t kick_rescue;  /* KICKs issued by the wait-path rescue */
   uint64_t busy_submits; /* hybrid: submissions judged busy (doorbell ring) */
   uint64_t idle_submits; /* hybrid: submissions judged idle (KICK_ONE) */
   /* mode 2 (PANVK_KBASE_DOORBELL=2) */
   uint64_t active_submits;   /* steady submissions decided from CS_ACTIVE */
   uint64_t kick_recheck;     /* mode 2: KICK decided after the re-check saw CS_ACTIVE=0 */
   uint64_t kick_act0;        /* mode 2: KICK decided because CS_ACTIVE bit0 was 0 */
   uint64_t act_ring_ok;      /* doorbell written, re-check still 1 -> zero ioctl */
   uint64_t kick_decisions;   /* mode 2: submissions that decided "KICK the first queue" */
   uint64_t kick_ioctls;      /* every KICK actually issued by the arm (warm-up incl.) */
   /* step 1b: forced verification of the mode-3 re-check insurance. The
    * diagnostic delays the doorbell write by PANVK_KBASE_M3_RACE_US on every
    * PANVK_KBASE_M3_RACE_EVERY-th steady submission, then watches what the
    * re-check saw and whether that submission's work was consumed within 50 ms.
    * All zero unless PANVK_KBASE_M3_RACE_EVERY is set.
    */
   uint64_t race_calls;       /* steady submissions counted by the every-N gate */
   uint64_t race_sleeps;      /* submissions whose doorbell write was delayed */
   uint64_t race_recheck1;    /* ... the re-check read CS_ACTIVE bit0 == 1 */
   uint64_t race_recheck0;    /* ... the re-check read CS_ACTIVE bit0 == 0 */
   uint64_t race_kick_from_0; /* ... KICK_ONE added because the re-check read 0 */
   uint64_t race_watched;     /* delayed submissions whose consumption was timed */
   uint64_t race_consumed;    /* ... every published queue consumed within 50 ms */
   uint64_t race_timeout;     /* ... NOT consumed within 50 ms */
   uint64_t race_consumed_r1; /* ... split by what the re-check had read */
   uint64_t race_timeout_r1;  /* ... split by what the re-check had read */
   /* (1b) PANVK_KBASE_S2_DOORBELL: the mode-3 idle path's CS_ACTIVE read
    * and what it decided. The doorbell is rung when bit0 is 1 and the re-check
    * confirms; CS_ACTIVE=0 and a failed re-check still KICK_ONE.
    */
   uint64_t s2_idle_reads;     /* idle submissions whose output page was read */
   uint64_t s2_idle_doorbell;  /* ... bit0 == 1 -> doorbell written */
   uint64_t s2_idle_ring_ok;   /* ... re-check still 1 -> zero ioctl */
   uint64_t s2_idle_kick0;     /* ... bit0 == 0 -> KICK_ONE */
   uint64_t s2_idle_recheck;   /* ... re-check read 0 -> KICK_ONE */
} g_m206;

/* The devs that own groups. panvk creates the groups on the LOGICAL device's
 * kmod dev, which is NOT the one the fence-wait loop is handed
 * (panvk_kbase_wait_target() only has pdev->kmod.dev, the physical device's).
 * walked the passed-in dev anyway, so its wait-site stall probe silently
 * scanned an empty groups[] and never printed a single `site=wait` line; the
 * rescue would have been equally dead. Every dev that creates a group is
 * therefore registered here and the wait-path entry points walk this list.
 */
#define KBASE_M206_MAX_DEVS 4
static struct kbase_kmod_dev *g_m206_devs[KBASE_M206_MAX_DEVS];
static unsigned g_m206_dev_count;

/* (step 1c): one plain mutex for both registries. The writers
 * (kbase_m206_note_dev, the forget_dev pair, the page-sharing
 * registration) run on the thread that creates or destroys a device, while the
 * readers run on whatever thread is waiting on a fence
 * (kbase_m206_probe_all_devs, pan_kmod_kbase_doorbell_rescue) and in the atexit
 * handler (kbase_m206_dump_all). Nothing protected them before: the packed
 * tables make that worse, because a reader that has already read
 * g_m206_dev_count can still see the NULL that "g_m206_devs[--count] = NULL"
 * leaves behind after the shift. The walks never call back into the writers,
 * so holding the lock for a whole walk cannot deadlock.
 */
static pthread_mutex_t g_m2_reg_lock = PTHREAD_MUTEX_INITIALIZER;

static bool kbase_kick_one(void);
static bool kbase_kick_doorbell(void);
static int kbase_doorbell_mode(void);
static bool kbase_stall_probe_all(void);
static bool kbase_trace(void);
static bool kbase_s2_doorbell(void);
static int kbase_m3_race_every(void);
static uint64_t kbase_m3_race_us(void);
static void kbase_m206_dump_all(const char *site);
static void kbase_m206_probe_all_devs(const char *site);

static void
kbase_m206_note_dev(struct kbase_kmod_dev *kdev)
{
   pthread_mutex_lock(&g_m2_reg_lock);

   for (unsigned i = 0; i < g_m206_dev_count; i++) {
      if (g_m206_devs[i] == kdev)
         goto out;
   }

   if (g_m206_dev_count < KBASE_M206_MAX_DEVS)
      g_m206_devs[g_m206_dev_count++] = kdev;
out:
   pthread_mutex_unlock(&g_m2_reg_lock);
}

/* the registries hold *bare* device pointers and the
 * atexit handlers walk them (kbase_session_exit -> kbase_m206_dump_all("exit"),
 * kbase_kick_one_probe_all(), the page-sharing loop). A destroyed device
 * used to stay in the table, so every one of those walks dereferenced freed
 * memory -- silent while the freed chunk stayed mapped, a hard SIGSEGV once the
 * struct grew past the allocator's mmap threshold (+160 KB). Forget the
 * device before it is freed; the tables stay packed so "registered" is exactly
 * what the exit walk may touch.
 */
static void
kbase_m206_forget_dev(struct kbase_kmod_dev *kdev)
{
   pthread_mutex_lock(&g_m2_reg_lock);

   for (unsigned i = 0; i < g_m206_dev_count; i++) {
      if (g_m206_devs[i] != kdev)
         continue;

      for (unsigned j = i + 1; j < g_m206_dev_count; j++)
         g_m206_devs[j - 1] = g_m206_devs[j];
      g_m206_devs[--g_m206_dev_count] = NULL;
      break;
   }

   pthread_mutex_unlock(&g_m2_reg_lock);
}

/* PANVK_KBASE_TRACE gates the submit path's per-submission / per-queue
 * logs. The early falsification arms were measured through stdio: a single
 * w179-bench run of the SHADING scene wrote ~1.6 MB of stderr, because the ring
 * write, the publish, every decision and every kick/left-un-kicked event printed
 * a line. That is instrumentation, not behaviour, so it now costs nothing
 * unless it is asked for. The switch is read ONCE and cached; the counters
 * behind the ARM/SESSION summary lines keep accumulating either way, and the
 * error paths (mesa_loge: faults, device lost, MISMATCH, failed ioctls), the
 * RESCUE line and the process-level summaries keep their unconditional
 * behaviour.
 */
static bool
kbase_trace(void)
{
   /* (1c): the cached value lives in pan_kmod.c so that panvk and this
    * backend share exactly one read of PANVK_KBASE_TRACE.
    */
   return pan_kmod_trace();
}

#define KBASE_TRACE(...)                                                       \
   do {                                                                        \
      if (kbase_trace())                                                       \
         mesa_logi(__VA_ARGS__);                                               \
   } while (0)

/* the same gate for the call sites that logged at another level, so
 * moving a per-BO line behind PANVK_KBASE_TRACE does not silently change its
 * MESA: level. All three are single statements, like KBASE_TRACE. */
#define KBASE_TRACE_D(...)                                                     \
   do {                                                                        \
      if (kbase_trace())                                                       \
         mesa_logd(__VA_ARGS__);                                               \
   } while (0)

#define KBASE_TRACE_W(...)                                                     \
   do {                                                                        \
      if (kbase_trace())                                                       \
         mesa_logw(__VA_ARGS__);                                               \
   } while (0)

/* (1b): mode 3's "group idle -> KICK_ONE" becomes "group idle but
 * CS_ACTIVE bit0 == 1 -> doorbell + confirm". This is the shape the closed
 * driver has: its post-doorbell helper (0x2e3e9a8) tests exactly CS_ACTIVE
 * bit0 and skips the KICK when it is still 1. This is the only
 * behaviour; PANVK_KBASE_S2_DOORBELL is gone.
 */
static bool
kbase_s2_doorbell(void)
{
   return true;
}

/* step 1b -- the forced re-check-insurance arm. DIAGNOSTIC ONLY, default
 * off. PANVK_KBASE_M3_RACE_EVERY=N delays the doorbell write of every N-th
 * steady mode-3 submission by PANVK_KBASE_M3_RACE_US microseconds (the sleep
 * sits after the "group busy" decision and before the doorbell write, so the
 * GPU has time to drain and the re-check gets a chance to see CS_ACTIVE go 0),
 * records what the re-check then read, and times how long that submission's
 * published work takes to be consumed.
 */
#define KBASE_M3_RACE_WATCH_NS ((uint64_t)50 * 1000 * 1000)

static int
kbase_m3_race_every(void)
{
   /* PANVK_KBASE_M3_RACE_{EVERY,US} are deleted (diagnostic arm). */
   return 0;
}

static uint64_t
kbase_m3_race_us(void)
{
   /* see kbase_m3_race_every(). */
   return 0;
}

/* The arm is "on" when any of the switches is set. Only then is
 * anything counted, armed or dumped. With KICK_ONE default-on this is true
 * unless every switch was explicitly turned off. */
static bool
kbase_m206_arm_on(void)
{
   return kbase_kick_one() || kbase_kick_doorbell() ||
          kbase_doorbell_mode() != 0 || kbase_stall_probe_all();
}

static void
kbase_session_publish(const char *why)
{
   char line[256];

   snprintf(line, sizeof(line),
            "KBASE_SESSION %s kicks=%u notifications=%u group_errors=%u "
            "faults=%u timeouts=%u tiler_oom=%u",
            why, g_session.kicks, g_session.notif_other,
            g_session.notif_group_error, g_session.faults, g_session.timeouts,
            g_session.tiler_oom);
   mesa_logi("kbase: %s", line);

   /* the arms report their own ioctl accounting. Printed only when an
    * arm is on, so the default arm's session line is byte-identical to the one
    * every earlier round produced.
    */
   if (kbase_m206_arm_on()) {
      snprintf(line, sizeof(line),
               "ARM %s ioctls=%" PRIu64 " submits=%" PRIu64
               " doorbells=%" PRIu64 " warmup_submits=%" PRIu64
               " steady_submits=%" PRIu64 " ioctls_per_submit=%.4f",
               why, g_m206.ioctls, g_m206.submits, g_m206.doorbells,
               g_m206.warmup, g_m206.steady,
               g_m206.submits ? (double)g_m206.ioctls / (double)g_m206.submits
                              : 0.0);
      mesa_logi("kbase: %s", line);

      /* the KICK breakdown the hybrid arm has to report (warm-up vs idle
       * decision vs rescue) plus the busy/idle decision counts.
       */
      snprintf(line, sizeof(line),
               "ARM %s doorbells=%" PRIu64 " kicks_warmup=%" PRIu64
               " kicks_idle=%" PRIu64 " kicks_rescue=%" PRIu64
               " busy_submits=%" PRIu64 " idle_submits=%" PRIu64,
               why, g_m206.doorbells, g_m206.kick_warmup, g_m206.kick_idle,
               g_m206.kick_rescue, g_m206.busy_submits, g_m206.idle_submits);
      mesa_logi("kbase: %s", line);
   }



   /* (1b): the S2 doorbell's own split (only when it is on). */
   if (kbase_s2_doorbell() && kbase_doorbell_mode() == 3) {
      snprintf(line, sizeof(line),
               "S2 END idle_reads=%" PRIu64 " idle_doorbell=%" PRIu64
               " idle_ring_ok=%" PRIu64 " idle_kick0=%" PRIu64
               " idle_recheck_kick=%" PRIu64 " kick_idle=%" PRIu64,
               g_m206.s2_idle_reads, g_m206.s2_idle_doorbell,
               g_m206.s2_idle_ring_ok, g_m206.s2_idle_kick0,
               g_m206.s2_idle_recheck, g_m206.kick_idle);
      mesa_logi("kbase: %s", line);
   }

   /* step 1b: the re-check-insurance arm's own summary (only when it is on). */
   if (kbase_m3_race_every() > 0) {
      snprintf(line, sizeof(line),
               "RACE END every=%d us=%" PRIu64 " calls=%" PRIu64
               " sleeps=%" PRIu64 " recheck1=%" PRIu64 " recheck0=%" PRIu64
               " kick_from_0=%" PRIu64 " watched=%" PRIu64 " consumed_50ms=%" PRIu64
               " timeout_50ms=%" PRIu64 " consumed_recheck1=%" PRIu64
               " timeout_recheck1=%" PRIu64,
               kbase_m3_race_every(), kbase_m3_race_us(), g_m206.race_calls,
               g_m206.race_sleeps, g_m206.race_recheck1, g_m206.race_recheck0,
               g_m206.race_kick_from_0, g_m206.race_watched, g_m206.race_consumed,
               g_m206.race_timeout, g_m206.race_consumed_r1,
               g_m206.race_timeout_r1);
      mesa_logi("kbase: %s", line);
   }

   /* mode 2 / mode 3: the accounting the task books ask for.
    * Printed only when mode 2 or 3 is on, so neither the default arm nor the
    * control changes.
    */
   if (kbase_doorbell_mode() == 2 || kbase_doorbell_mode() == 3) {
      /* self-check: the number of submissions that DECIDED to kick must
       * equal the number of steady-state KICK ioctls actually issued. When they
       * differ the round is void (shipped exactly that bug: mode 2 set
       * kicked_one and then fell into the "already kicked" skip, so no steady
       * KICK was ever issued while the decisions still said KICK_ONE).
       * the decisions must also split into the three reasons the mode
       * knows -- group idle, CS_ACTIVE=0, doorbell re-check failed. kick_idle
       * is 0 in mode 2, so the same check covers both modes.
       */
      const uint64_t steady_ioctls =
         g_m206.kick_ioctls - g_m206.kick_warmup;
      const bool mismatch = g_m206.kick_decisions != steady_ioctls ||
                            g_m206.kick_decisions !=
                               g_m206.kick_idle + g_m206.kick_recheck +
                                  g_m206.kick_act0;

      snprintf(line, sizeof(line),
               "ARM %s mode=%d decisions=%" PRIu64
               " kick_ioctls_steady=%" PRIu64
               " warmup_kicks=%" PRIu64 " doorbells=%" PRIu64
               " ring_accepted=%" PRIu64 " recheck_kicks=%" PRIu64
               " active0_kicks=%" PRIu64 " idle_kicks=%" PRIu64
               " busy_submits=%" PRIu64 " idle_submits=%" PRIu64
               " active_submits=%" PRIu64
               " submits=%" PRIu64 " ioctls_per_submit=%.4f%s",
               why, kbase_doorbell_mode(), g_m206.kick_decisions, steady_ioctls,
               g_m206.kick_warmup, g_m206.doorbells, g_m206.act_ring_ok,
               g_m206.kick_recheck, g_m206.kick_act0, g_m206.kick_idle,
               g_m206.busy_submits, g_m206.idle_submits,
               g_m206.active_submits,
               g_m206.submits,
               g_m206.submits ? (double)(g_m206.kick_ioctls) / (double)g_m206.submits
                              : 0.0,
               mismatch ? " MISMATCH" : "");
      mesa_logi("kbase: %s", line);
   }

   /* KBASE_SESSION_MARKER is deleted; the session summary is no longer
    * written to a file (the 5 s statistics line is the kept output).
    */
}

static void
kbase_session_exit(void)
{
   /* final per-queue INSERT/EXTRACT, so a run that ends at all proves
    * whether the queues that were published without a KICK ever had their work
    * consumed. No-op unless an arm is on.
    */
   if (kbase_m206_arm_on())
      kbase_m206_dump_all("exit");

   kbase_session_publish("END");
}

/* The two user-visible pages of a bound queue, from the kernel's
 * csf/mali_kbase_csf_registers.h (vendored next to this file).
 * The mmap order is doorbell / input / output, see
 * kbase_csf_user_io_pages_vm_fault().
 */
/* Full system barrier.  __sync_synchronize() is `dmb ish`, which is not
 * enough to order a store to Normal Non-Cacheable (write-combine) memory, and
 * the user-io pages are mapped exactly that way on this non-coherent device.
 */
static inline void
kbase_dsb_sy(void)
{
   __asm__ __volatile__("dsb sy" ::: "memory");
}

#define KBASE_USER_IO_PAGE_SIZE 4096
#define KBASE_USER_IO_INPUT_OFFSET KBASE_USER_IO_PAGE_SIZE
#define KBASE_USER_IO_OUTPUT_OFFSET (2 * KBASE_USER_IO_PAGE_SIZE)
#define CS_INSERT_LO 0x0000
#define CS_EXTRACT_INIT_LO 0x0008
#define CS_EXTRACT_LO 0x0000
#define CS_ACTIVE 0x0008
#include "drm-uapi/panthor_drm.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include "pan_props.h"
#include "pan_kmod_backend.h"
#include "util/log.h"

#define KBASE_DEVICE_NODE "/dev/mali0"

/* The sample device reports kbase UAPI 1.39; the vendored headers are r52p0
 * (1.33).  Accept anything >= 1.25, which is where the modern CSG create
 * layout and the property set we rely on landed, and log the actual value.
 */
#define KBASE_MIN_UAPI_MAJOR 1
#define KBASE_MIN_UAPI_MINOR 25

/* Every unimplemented entry point says so loudly and fails. */
#define KBASE_STUB(d, name)                                                     \
   mesa_logi("kbase: STUB %s reached (device %d, node " KBASE_DEVICE_NODE      \
             ") - not implemented in the enumeration-only backend",            \
             name, (d) ? (d)->fd : -1)

/* GPUPROP id carrying the v15 thread-activation granularity.
 *
 * VERIFIED against the vendor blob: kbase r56 gpuprop 88 is the thread
 * activation granularity (256).  `cmd gpu vkjson` from the closed driver reports
 * maxComputeWorkGroupInvocations = 1024, which is exactly what the upstream
 * formula produces from 256; see probe/docs/arch15-gap.md
 *
 * The r52p0 headers do not name id 88, but it is the only id this device
 * reports that they do not name, it is emitted between MAX_WORKGROUP_SIZE (19)
 * and MAX_BARRIER_SIZE (20) - exactly where a new u32 field would be inserted
 * in the thread_props section of struct gpu_props_user_data - and its value
 * (256) is a power of two in the same range as the other thread limits.
 *
 * panthor fills the same quantity from DISCOVER_THREAD_NUM_ACTIVE_GRANULARITY
 * (0x334, read as a raw 32-bit value) and hands it to userspace as
 * drm_panthor_gpu_info.thread_num_active_granularity.  panfrost's
 * pan_compute_max_usable_threads() asserts on a zero value for arch >= 15, so
 * without this field vkEnumeratePhysicalDevices() aborts on the sample device.
 *
 */
/* Named _UNVERIFIED historically; verified against the blob, see above. */
#define KBASE_GPUPROP_THREAD_NUM_ACTIVE_GRANULARITY_UNVERIFIED 88

/* One GPU command queue as this backend owns it: the ring buffer, the three
 * user-io pages and what we have published so far.
 */
struct kbase_kmod_queue {
   uint64_t cookie;
   uint64_t va;
   uint64_t size;
   void *host;
   void *user_io;

   /* Byte offset of this queue's block inside the shared user-io pages.
    * With UAPI >= 1.35 kbase gives a group ONE input page and ONE output page
    * and puts CSI k's state at k*16 inside them (capability 15; see
    * kbase_csf_alloc_command_stream_user_pages and the vm_fault real-page
    * branch).  CS_INSERT/CS_EXTRACT_INIT live at input+blk+0/+8 and
    * CS_EXTRACT/CS_ACTIVE at output+blk+0/+8.
    */
   uint32_t user_io_blk;

   /* Ring buffer insert offset published so far.  Absolute (never wrapped):
    * the position inside the ring is insert % size.  The kernel initialises
    * CS_INSERT and CS_EXTRACT_INIT to 0 when the queue is bound.
    */
   uint64_t insert;

   /* What insert would become if this submission were kicked.  Set while the
    * stream is written and only published once the KICK gate is open.
    */
   uint64_t pending_insert;

   /* W66: where the most recently placed stream starts in the ring and how long
    * it is, so a stall can be classified as "CS_EXTRACT is before the start of
    * the last published stream" (publication never seen) or "inside it" (the CS
    * stopped at an instruction -- a different bug, stop and disassemble).
    */
   uint64_t last_stream_off;
   uint32_t last_stream_size;
   /* W94: how many bytes were actually published for that stream (the
    * instruction bytes plus the zero padding to a cacheline).
    */
   uint32_t last_stream_publish_size;

   /* W66: how many streams have been placed on this queue, so the "wrapper
    * generated" line (Vulkan side) and the "copy" line (backend side) can be
    * paired even when several submissions are in flight.
    */
   uint32_t submit_step;

   /* (PANVK_KBASE_KICK_ONE only): has this queue ever been kicked? A
    * CSI's first KICK is what makes the kernel program it (panvk's program_cs
    * runs on the first kick, §2a), so the KICK_ONE arm counts a queue as
    * "kick-initialised" from its first accepted KBASE_IOCTL_CS_QUEUE_KICK and
    * keeps kicking every stream-bearing queue until all of them are (warm-up
    * phase of the kick loop in kbase_kmod_group_submit_nolock()).
    */
   bool kick_seen;

   /* stall probe state (diagnostic only, never a remedy). Armed when
    * this queue's CS_INSERT was published in a submission that did NOT kick it;
    * disarmed silently once CS_EXTRACT catches up. See
    * kbase_kick_one_probe_group().
    */
   bool probe_armed;
   bool probe_reported;
   uint64_t probe_insert;
   uint64_t probe_extract;
   /* the probe's window start. It was called "since the KICK this
    * submission issued" and printed as `since_last_kick_ns`, but the value is
    * `now - probe_t0`; probe_t0 is the publish (or doorbell-write) timestamp of
    * the submission that armed it, or the previous check when the queue was
    * advancing. probe_from records which of those it actually is, so the
    * printed "timed from" text cannot lie again.
    */
   uint64_t probe_t0;
   const char *probe_from;

   /* hybrid doorbell (PANVK_KBASE_DOORBELL=1): the completion value of the
    * last wrapper published on this queue (kbase_w66_decode_wrapper()'s
    * `completion`, which is panvk's progress[subqueue].seqno). The wrapper's
    * tail SETS the per-queue sync cell to that absolute value (cs_sync64_set,
    * not the kernel's ADD64), so `published_target > the cell` means "published
    * but not completed yet" -- the second half of the "is the group busy" test
    * in kbase_group_busy().
    */
   uint64_t published_target;

   /* wait-path rescue state: the last GROUP-level observation of this
    * queue, used only to detect progress (see struct kbase_kmod_group's
    * rescue_progress_t). The decision itself is group-level now: 
    * per-queue "1 ms without movement" could not tell a stall from a subqueue
    * waiting on another one's fence (SYNC_WAIT), so it rescued dependency waits.
    */
   uint64_t rescue_last_extract;
   uint64_t rescue_last_completed;
};

/* ---------------------------------------------------------------------------
 * KCPU sync_file export -- state.
 *
 * panvk waits for a submission by polling the group sync cell on the CPU. The
 * KCPU queue can instead hand us a *sync_file fd* that the kernel signals when
 * a CQS object -- any GPU-visible u64, here one completion cell of the group
 * sync BO -- reaches a value: enqueue CQS_WAIT_OPERATION and then FENCE_SIGNAL
 * on a KCPU queue, and FENCE_SIGNAL writes a fresh sync_file fd back into its
 * 12-byte payload. The fd is then an ordinary pollable fence.
 *
 * Three ABI facts from this depends on:
 * - KBASE_IOCTL_KCPU_QUEUE_ENQUEUE accepts exactly ONE command per call
 * (nr_commands > 1 -> EINVAL, the module's own "More than one commands
 * enqueued"), so wait and signal are two ioctls on the same queue; the
 * queue is ordered, which is what makes the signal run after the wait.
 * - the FENCE_SIGNAL payload is a *user pointer* to 12 bytes
 * { u32 fd; u32 pad; u8 force_signaled; u8 pad[3] } where `fd` is the
 * KBASE_IOCTL_STREAM_CREATE stream on input and the new sync_file fd on
 * output (written at offset 0).
 * - a CQS object only works in memory allocated with BASE_MEM_CSF_EVENT: that
 * flag is what gives the region the permanent kernel mapping
 * kbase_phy_alloc_mapping_get() needs, and it is why the group sync BO
 * below asks for it (landed 0/5 without it, 6/8 with it).
 *
 * The queue is per device and serialised by `lock`: one ordered KCPU ring
 * (depth 256) means exports are served in submission order, and a full ring
 * comes back as EBUSY and is reported, never retried in a loop.
 * ------------------------------------------------------------------------- */
struct kbase_export_fence_cmd {
   uint32_t fd;            /* in: stream fd   out: new sync_file fd */
   uint32_t padding;
   uint8_t force_signaled;
   uint8_t pad[3];
};

struct kbase_export_state {
   pthread_mutex_t lock;            /* guards the KCPU queue, stream and ioctls */
   bool created;
   uint8_t kcpu_id;
   int stream_fd;
   int dev_fd;
};

/* the native timeline cells live in one small BO. 256 cells x 16 B is
 * exactly one 4 KiB page, so a device that never creates a timeline semaphore
 * pays nothing and the CSF_EVENT allocation count stays 1 no matter how many
 * semaphores the application creates. SYNC_* targets must be 16 B aligned
 * (PITFALLS 35), which a 16 B slot stride gives for free.
 */
#define KBASE_CELL_POOL_CELLS 256
#define KBASE_CELL_BYTES 16

struct kbase_kmod_dev {
   struct pan_kmod_dev base;

   struct {
      uint16_t major;
      uint16_t minor;
   } uapi;

   uint32_t shader_core_count;

   /* GPU properties as reported by GPUPROPS, kept for follow-up stages. */
   struct {
      uint64_t raw_gpu_id;
      uint32_t raw_core_features;
      uint32_t raw_tiler_features;
      uint32_t raw_mem_features;
      uint32_t raw_l2_features;
      uint32_t raw_thread_features;
      uint32_t texture_features[4];
      uint32_t max_threads;
      uint32_t max_workgroup_size;
      uint32_t max_registers;
      uint32_t max_task_queue;
      uint32_t l2_num_slices;
      uint32_t tls_alloc;

      /* Read from the unverified id 88, or from the environment override. */
      uint32_t num_threads_active_granularity;
      bool granularity_is_unverified_gpuprop;
      const char *granularity_source;
   } gpu;

   /* Monotonic BO handle source.  The kbase cookie cannot be used as the
    * pan_kmod handle: once a region has been mmap()ed its cookie is released
    * and the kernel hands the same value to the next allocation (measured:
    * alloc A -> 0x41000, alloc B -> 0x42000, mmap(A), alloc C -> 0x41000).
    */
   uint32_t next_bo_handle;

   /* Command-stream interface information, filled from CS_GET_GLB_IFACE. */
   struct drm_panthor_csif_info csif;
   bool csif_valid;

   /* Raw values from CS_GET_GLB_IFACE that have no panthor counterpart; kept
    * for the logs and for the submit path.
    */
   uint32_t glb_version;
   uint32_t glb_instr_features;

   /* Queue groups.  kbase needs per-queue state that panthor keeps in the
    * kernel (ring buffer mapping, user-io pages), so the backend owns a small
    * fixed table.  Eight groups of up to eight queues is far more than the
    * three subqueues panvk creates per VkQueue.
    */
#define KBASE_MAX_GROUPS 8
   struct kbase_kmod_group {
      bool used;
      uint32_t handle;

      uint32_t queue_count;
      struct kbase_kmod_queue queues[PAN_KMOD_MAX_QUEUES_PER_GROUP];

      /* One 64-bit sync object per queue, in a BO this backend owns.  The
       * submit path appends a system-scope SYNC_ADD64 against it right after
       * the CALL, mirroring what panthor's kernel does in queue_run_job();
       * that is what makes the completion visible to the CPU on a
       * COHERENCY_NONE device (a CSG-scope sync written by the command stream
       * alone is not).
       */
      struct {
         uint64_t cookie;
         uint64_t va;
         uint64_t size;
         void *host;
      } sync_obj;

      /* group-level stall detector for the hybrid doorbell's RESCUE.
       *
       * rescue_progress_t is the group's "last progress" moment: it is
       * refreshed when ANY queue's CS_EXTRACT advances or ANY subqueue's
       * completion cell changes -- i.e. when the firmware is demonstrably
       * moving. A rescue KICK is issued only when at least one queue is behind
       * (CS_EXTRACT < CS_INSERT) AND T has passed since that moment, at most
       * once per stall event; any progress ends the event.
       *
       * 0 means "no progress observed yet": the timer then starts at the first
       * sample that sees a lagging queue, so a group that has never run does not
       * look like a group that has been stuck since group_create().
       */
      uint64_t rescue_progress_t;
      bool rescue_kicked;
   } groups[KBASE_MAX_GROUPS];

   /* --- deferred BO release (W34) -------------------------------------
    * A GPU job can still be reading a BO after the UMD decided it is done with
    * it: panvk frees command-buffer slabs when the app resets/frees the pool,
    * which it does once *its* fence signals.  If that fence is early (or the app
    * relies on the driver holding the memory until the GPU really finished),
    * freeing immediately becomes a translation fault on an address that by then
    * belongs to a *new* BO.  Freed BOs therefore wait here until every queue's
    * CS_EXTRACT has passed the CS_INSERT snapshot taken at free time, and are
    * then really released.  KBASE_NO_BO_QUARANTINE=1 disables the wait: that is
    * the A/B switch which tells "freed too early" apart from anything else.
    */
#define KBASE_MAX_TILER_HEAPS 8
   struct {
      bool used;
      uint64_t heap_va;
   } tiler_heaps[KBASE_MAX_TILER_HEAPS];

#ifdef PANVK_KBASE_DIAG
   /* (p) step 2b: BO accounting lives in file-scope globals
    * (g_m403_bo_stats), not here: panvk creates TWO kmod devs (the physical
    * device's and the logical device's, see the note below) and the BOs
    * are not necessarily allocated on the one the resource thread was started
    * for. Placeholder keeps the struct layout stable across both builds. */
   int m403_placeholder;
#endif

   /* Last CSF notification read off /dev/mali0, and whether one is pending.
    * Written by kbase_kmod_drain_notifications(), read by
    * kbase_kmod_group_get_state().
    */
   struct {
      bool error;
      struct pan_kmod_group_error error_info;
   } csf_event;

   /* KCPU sync_file export (see kbase_kmod_export_sync_file()). */
   struct kbase_export_state export_st;

   /* the CSF_EVENT cell pool the native timeline semaphores sit on
    * (see kbase_kmod_cell_alloc()). Allocated on first use, released in
    * dev_destroy(). Zero-initialised, so `host == NULL` means "not yet
    * allocated" without an explicit flag.
    */
   struct {
      pthread_mutex_t lock;
      uint64_t va;                 /* the BO's GPU/base address */
      void *host;                  /* CPU mapping (SAME_VA: host == va) */
      uint64_t size;
      uint64_t used_bitmap[KBASE_CELL_POOL_CELLS / 64];
      unsigned used;
   } cell_pool;
};

/* the KCPU sync_file export and its self-test (see the section next to
 * KBASE_GROUP_SYNC_STRIDE). Declared here because dev_destroy() is earlier in
 * the file than the definitions. */
static void kbase_export_init(struct kbase_kmod_dev *kdev, int fd);
static void kbase_export_teardown(struct kbase_kmod_dev *kdev);

/* basep_cs_queue_bind() requires exactly BASEP_QUEUE_NR_MMAP_USER_PAGES pages
 * (kbase_csf_cpu_mmap_user_io_pages() checks the length).
 */
#define KBASE_QUEUE_USER_IO_PAGES 3

/* Mirrors of struct basep_cs_stream_control / basep_cs_group_control from the
 * public headers (mali_base_csf_kernel.h); the vendored UAPI subset only
 * carries the ioctl structs.
 */
struct kbase_cs_stream_control {
   uint32_t features;
   uint32_t padding;
};

struct kbase_cs_group_control {
   uint32_t features;
   uint32_t stream_num;
   uint32_t suspend_size;
   uint32_t padding;
};


static struct kbase_kmod_dev *
to_kbase_kmod_dev(struct pan_kmod_dev *dev)
{
   return container_of(dev, struct kbase_kmod_dev, base);
}

/* --------------------------------------------------------------------------
 * GPUPROPS blob parsing
 *
 * The kernel returns a flat list of TLV entries, each being
 * u32 header = (prop_id << 2) | size_class     (size_class: 0=u8 1=u16
 * 2=u32 3=u64)
 * followed by the value.
 * ------------------------------------------------------------------------ */

static bool
gpuprops_lookup(const uint8_t *blob, size_t size, uint32_t prop_id,
                uint64_t *out)
{
   for (size_t off = 0; off + 4 <= size;) {
      uint32_t header;

      memcpy(&header, blob + off, 4);

      const uint32_t id = header >> 2;
      const uint32_t value_size = 1u << (header & 3);

      if (off + 4 + value_size > size)
         return false;

      if (id == prop_id) {
         uint64_t value = 0;
         memcpy(&value, blob + off + 4, value_size);
         *out = value;
         return true;
      }

      off += 4 + value_size;
   }

   return false;
}

/* --------------------------------------------------------------------------
 * Device lifetime
 * ------------------------------------------------------------------------ */

/* KBASE_IOCTL_MEM_JIT_INIT arguments, recovered from the vendor blob
 * (libGLES_mali.so, disassembled in /tmp/mali.asm):
 *
 * 0x13bc110  bl 0x2e42120            ; the context-setup call site
 * 0x2e4214c  bl 0x2e43650            ; ioctl(fd, 0x4018800e, &req)
 * 0x13bc100  mov w2, #0xff           ; max_allocations
 * 0x13bc104  mov w3, #0x5            ; trim_level
 * 0x13bc0f4  mov x9, #0x2000000000   ; 1 << 37
 * 0x13bc108  lsr x1, x9, x8          ; va_pages = (1<<37) >> log2(page_size)
 * 0x2e42138  str x1, [sp, #16]       ; phys_pages = va_pages
 *
 * log2(page_size) is 12 (the same shift derives the 4 GB EXEC_VA size in the
 * same function), so va_pages = 1 << 25 pages = 128 GiB of *virtual* address
 * space; JIT never commits physical pages up front.
 *
 * Why it is needed at all: for a 64-bit kbase context the CUSTOM_VA zone does
 * not exist until this ioctl carves it out of SAME_VA
 * (mali_kbase_reg_track.c:kbase_region_tracker_init_jit_64), and
 * kbase_mem_alloc() routes every allocation that is not SAME_VA or
 * FIXED/FIXABLE to it.  The tiler heap's context pool and its chunks are such
 * allocations, which is why CS_TILER_HEAP_INIT returned ENOMEM before.
 * See probe/docs/tiler-heap-enomem.md.
 *
 * It must be issued after SET_FLAGS and before any MEM_ALLOC
 * (kbase_region_tracker_init_jit() refuses once the context has allocations)
 * and may only be issued once per context (kctx->jit_va).
 */
/* How many CS registers at the *top* of the register file the submission path
 * keeps for itself.  Same value as panthor's CSF_UNPRESERVED_REG_COUNT.
 *
 * The CALL our UMD has to build -- panthor's kernel builds it -- takes its two
 * operands from exactly that window: the 64-bit address in d124 (r124:r125)
 * and the 32-bit length in r126.  So panvk is right to assume that only
 * r124-r127 may be clobbered between two submissions, and its own registers
 * (scratch from 66, subqueue context at 122) stay untouched.
 */
#define KBASE_FLUSH_KERNEL_REGS 4

#define KBASE_JIT_VA_PAGES ((uint64_t)1 << 25)
#define KBASE_JIT_MAX_ALLOCATIONS 255
#define KBASE_JIT_TRIM_LEVEL 5
#define KBASE_JIT_GROUP_ID 0

/* W159: MEM_ALIAS wraparound mirror for the descriptor ring.  kbase picks the
 * VA itself (get_unmapped_area rejects MAP_FIXED and address hints), so a BO
 * cannot be mapped twice back-to-back at a chosen address; packing it nents
 * times into one alias region gives the same contiguous 2x window, and the
 * helper refuses any region that crosses a 4G boundary so the ring wraparound
 * stays 32-bit encodable.  Adapted from funnymdzz's kbase backend
 * (kbase_kmod.c:1030-1100; Mesa licensed).
 */
struct base_mem_aliasing_info {
   uint64_t handle;   /* GPU VA of the source BO */
   uint64_t offset;   /* offset in pages */
   uint64_t length;   /* length in pages */
};

static uint64_t
kbase_kmod_alias_create(struct pan_kmod_dev *dev, uint64_t bo_va, uint64_t size,
                        uint32_t nents)
{
   const uint64_t page_size = 4096;
   const uint64_t total = size * nents;
   struct base_mem_aliasing_info ai[4];

   assert(nents >= 1 && nents <= ARRAY_SIZE(ai));
   assert(!(size % page_size) && !(bo_va % page_size));

   for (uint32_t i = 0; i < nents; i++) {
      ai[i] = (struct base_mem_aliasing_info){
         .handle = bo_va,
         .offset = 0,
         .length = size / page_size,
      };
   }

   for (unsigned attempt = 0; attempt < 16; attempt++) {
      /* CPU_WR is not allowed on alias regions, and the source BO must be
       * GPU-cached and share the same coherency domain.
       */
      union kbase_ioctl_mem_alias req = {
         .in = {
            /* PROT_GPU_RD|PROT_GPU_WR|PROT_CPU_RD per mali_kbase_mem_flags.h
             * (the KBase_* aliases are defined further down this file). */
            .flags = (1ull << 2) | (1ull << 3) | (1ull << 0),
            .stride = size / page_size,
            .nents = nents,
            .aliasing_info = (uintptr_t)ai,
         },
      };

      if (ioctl(dev->fd, KBASE_IOCTL_MEM_ALIAS, &req)) {
         mesa_loge("kbase: KBASE_IOCTL_MEM_ALIAS failed (flags=0x%llx stride=%llu "
                   "nents=%u size=%llu): %s", (unsigned long long)req.in.flags,
                   (unsigned long long)req.in.stride, nents,
                   (unsigned long long)size, strerror(errno));
         return 0;
      }

      void *ptr = mmap(NULL, total, PROT_READ, MAP_SHARED, dev->fd,
                       req.out.gpu_va);
      if (ptr == MAP_FAILED) {
         mesa_loge("kbase: mmap of alias region failed: %s", strerror(errno));
         struct kbase_ioctl_mem_free free_req = { .gpu_addr = req.out.gpu_va };

         ioctl(dev->fd, KBASE_IOCTL_MEM_FREE, &free_req);
         return 0;
      }

      uint64_t va = (uintptr_t)ptr;

      if ((va >> 32) == ((va + total - 1) >> 32)) {
         KBASE_TRACE("kbase: alias %u x %llu B at 0x%llx (page-aligned, single 4G "
                   "window)", nents, (unsigned long long)size,
                   (unsigned long long)va);
         return va;
      }

      munmap(ptr, total);
   }

   mesa_loge("kbase: could not get an alias mapping that does not cross a 4G "
             "boundary");
   return 0;
}

static void
kbase_kmod_alias_destroy(struct pan_kmod_dev *dev, uint64_t va, uint64_t size,
                         uint32_t nents)
{
   /* SAME_VA region: munmap() tears down the GPU mapping too. */
   munmap((void *)(uintptr_t)va, size * nents);
}

#ifdef PANVK_KBASE_DIAG
/* (p) step 2b: periodic resource accounting, **diagnostic builds only**
 * (`-DPANVK_KBASE_DIAG=1`, never in the release package).
 *
 * B.178: the real-device DEVICE_LOST happened at 68.1 s and 67.9 s in two
 * independent runs, so the first hypothesis is a resource that runs out rather
 * than a scene-specific GPU fault. This prints one line every 5 s so a
 * monotonic growth (or a hard ceiling) is visible in logcat after the fact.
 *
 * The thread is started at the end of kbase_kmod_dev_create() and stopped as
 * the *first* thing in kbase_kmod_dev_destroy(): PITFALLS 46 -- a polling
 * thread must never outlive the memory it walks.
 */
unsigned panvk_kbase_diag_sync_count(void); /* panvk_physical_device.c */
unsigned panvk_kbase_diag_pushset_count(void); /* panvk_vX_cmd_desc_state.c */
unsigned panvk_kbase_diag_pushset_steal_count(void); /* panvk_vX_cmd_desc_state.c */
/* . */
unsigned panvk_kbase_diag_pushset_max_slots(void); /* panvk_physical_device.c */
unsigned panvk_kbase_diag_push_overflow_layouts(void); /* panvk_physical_device.c */
/* . */
unsigned panvk_kbase_diag_tls_bo_max(void); /* panvk_physical_device.c */
unsigned panvk_kbase_diag_tls_per_thread(void); /* panvk_physical_device.c */
const char *panvk_kbase_diag_queues_line(void); /* panvk_vX_gpu_queue.c */
/* step 3. */
void panvk_kbase_diag_rates_line(char *buf, size_t len, uint64_t submits_now);

/* a process-level registry of *live* kmod devices, walked by ONE thread.
 *
 * bound the single thread to the first device and stopped it from
 * any device's destroy (`g_m403_diag.started`). In the container the
 * enumeration probe device is torn down a few ms after the real device is
 * created, so the 5 s line never printed once -- not even in a 26 s run
 * (facts B.194). Both halves are fixed here:
 * * every registered device is listed on every tick (own heaps/export
 * counters; the BO/ioctl/kick counters stay process-global, they always
 * were);
 * * the thread only stops when the LAST device is de-registered.
 * Lifecycle (PITFALLS 46): de-registration happens *before* the device is torn
 * down and takes the same lock the printer holds, so the walk can never touch
 * freed memory.
 */
#define M403_MAX_DEVS 8

static struct {
   pthread_mutex_t lock;
   pthread_cond_t cond;      /* CLOCK_MONOTONIC: the 5 s sleep is interruptible */
   bool cond_ready;
   pthread_t thread;
   bool thread_started;
   bool thread_joining;
   bool stop;
   unsigned n;
   uint64_t t0;
   struct kbase_kmod_dev *devs[M403_MAX_DEVS];
} g_m403_diag = {.lock = PTHREAD_MUTEX_INITIALIZER};

/* The stop path must not wait for the remainder of a 5 s sleep: a process that
 * creates and destroys two kmod devices paid ~9.5 s per test case in the
 * container (facts B.342).  pthread_cond_timedwait on a CLOCK_MONOTONIC
 * condition variable wakes up the moment the last device is unregistered.
 * Caller holds the lock. */
static void
kbase_m403_diag_cond_init(void)
{
   if (g_m403_diag.cond_ready)
      return;
   pthread_condattr_t attr;

   pthread_condattr_init(&attr);
   pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
   pthread_cond_init(&g_m403_diag.cond, &attr);
   pthread_condattr_destroy(&attr);
   g_m403_diag.cond_ready = true;
}

/* (p2, 真机会话保险): 把同一行也写进一个**我们能从 adb 读到的文件**。
 *
 * 为什么需要：真机上跑诊断驱动时，logcat 里一条 MESA 行都没抓到（外面这台手机
 * logcat 极吵 + 设备策略的 256 KiB 截断），而 Eden 的日志又会轮转 ⇒ 诊断输出
 * 可能整段丢失。驱动没有别的通道，唯一稳的是把行写进 Eden 自己的外部 files 目录
 * （它有权写，我们能用 adb 读）。路径可用 PANVK_M403_FILE 覆盖。
 * 只在 PANVK_KBASE_DIAG 构建里编译；每次 fopen/fclose，诊断量级下开销无所谓。 */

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

static void PRINTFLIKE(1, 2)
m403_file_log(const char *fmt, ...)
{
   static char path[400];
   va_list ap;
   FILE *f;

   if (!path[0]) {
      char ext[400];

      /* PANVK_M403_FILE is deleted. The diagnostic file channel is part
       * of PANVK_KBASE_DIAG and writes to the running Eden's files directory,
       * which is the only path the device side can read back. */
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
}

#define M403_LOGE(...)                                                         \
   do {                                                                        \
      mesa_loge(__VA_ARGS__);                                                  \
      m403_file_log(__VA_ARGS__);                                              \
   } while (0)

/* (p) step 2b: BO accounting is global on purpose (two kmod devs).
 * split by class so a growth can be attributed (see
 * pan_kmod_bo_diag_class). class_n/class_bytes are only maintained in
 * PANVK_KBASE_DIAG builds (the whole block is inside one). */
static struct {
   uint64_t n, bytes, peak_n, peak_bytes;
   uint64_t class_n[PAN_KMOD_BO_DIAG_CLASS_COUNT];
   uint64_t class_bytes[PAN_KMOD_BO_DIAG_CLASS_COUNT];
} g_m403_bo_stats;

static unsigned
kbase_m403_fd_count(void)
{
   DIR *d = opendir("/proc/self/fd");
   unsigned n = 0;
   struct dirent *e;

   if (!d)
      return 0;
   while ((e = readdir(d)) != NULL) {
      if (e->d_name[0] != '.')
         n++;
   }
   closedir(d);
   return n;
}

static void
kbase_m403_mem_kb(uint64_t *vm_kb, uint64_t *rss_kb)
{
   FILE *f = fopen("/proc/self/statm", "r");
   unsigned long size = 0, resident = 0;
   const long page_kb = sysconf(_SC_PAGESIZE) / 1024;

   *vm_kb = *rss_kb = 0;
   if (!f)
      return;
   if (fscanf(f, "%lu %lu", &size, &resident) == 2) {
      *vm_kb = (uint64_t)size * page_kb;
      *rss_kb = (uint64_t)resident * page_kb;
   }
   fclose(f);
}

/* step 1b: defined after kbase_kmod_bo_gpu_va() (the BO helpers it
 * needs live further down the file). */
static void kbase_m403_commit_stats(
   struct kbase_kmod_dev *kdev, uint64_t commit[PAN_KMOD_BO_DIAG_CLASS_COUNT],
   uint64_t *commit_total, uint64_t *va_total, uint64_t *queried,
   uint64_t *skipped); void kbase_m422c_hw_tick(int fd); void kbase_m422c_hw_append(char *buf, size_t len); void kbase_m422c_hw_now(void); uint32_t kbase_m422c_hw_n(void); const char *kbase_m422c_hw_state_name_at(uint32_t i, uint64_t *t_ns, uint32_t *mhz_x10);

static void *
kbase_m403_diag_thread(void *arg)
{
   struct timespec next;
   (void)arg;

   clock_gettime(CLOCK_MONOTONIC, &next);
   next.tv_sec += 5;

   pthread_mutex_lock(&g_m403_diag.lock);
   for (;;) {
      /* Absolute deadline, so a signal does not restart a full 5 s, and a
       * condition variable, so the stop path does not wait for the deadline. */
      int rc;

      /* The unregister side can run before this thread ever reaches its first
       * wait (the last device may be destroyed between pthread_create() and
       * this point, where the signal has no waiter yet), so the flag is checked
       * before every wait as well as after it.  Without that first check the
       * join pays for the remainder of a full 5 s sleep.  The condition
       * variable itself is created by kbase_m403_diag_spawn() *before*
       * pthread_create(), so cond_ready is always true here. */
      if (g_m403_diag.stop)
         break;

      do {
         rc = pthread_cond_timedwait(&g_m403_diag.cond, &g_m403_diag.lock,
                                     &next);
      } while (rc == 0 && !g_m403_diag.stop);
      if (g_m403_diag.stop)
         break;
      next.tv_sec += 5;

      for (unsigned i = 0; i < g_m403_diag.n; i++) {
         struct kbase_kmod_dev *kdev = g_m403_diag.devs[i];
         unsigned heaps = 0;
         uint64_t vm_kb, rss_kb;

         for (unsigned h = 0; h < KBASE_MAX_TILER_HEAPS; h++) {
            if (kdev->tiler_heaps[h].used)
               heaps++;
         }
         kbase_m403_mem_kb(&vm_kb, &rss_kb);
            M412_SAMPLE_CG(kdev->base.fd); kbase_m422c_hw_tick(kdev->base.fd);

         M403_LOGE("DIAG dev=%p t=%" PRIu64 "s fds=%u vm_kb=%" PRIu64
                   " rss_kb=%" PRIu64 " bo=%" PRIu64 "/%" PRIu64
                   " bo_peak=%" PRIu64 "/%" PRIu64
                   " heaps=%u syncs=%u ioctls=%" PRIu64 " submits=%" PRIu64
                   " doorbells=%" PRIu64 " kicks=%" PRIu64 " faults=%u"
                   " timeouts=%u notif_err=%u",
                   (void *)kdev,
                   (uint64_t)((os_time_get_nano() - g_m403_diag.t0) /
                              1000000000ull),
                   kbase_m403_fd_count(), vm_kb, rss_kb,
                   g_m403_bo_stats.n, g_m403_bo_stats.bytes,
                   g_m403_bo_stats.peak_n, g_m403_bo_stats.peak_bytes,
                   heaps, panvk_kbase_diag_sync_count(),
                   (uint64_t)g_m206.ioctls, (uint64_t)g_m206.submits,
                   (uint64_t)g_m206.doorbells, (uint64_t)g_session.kicks,
                   g_session.faults, g_session.timeouts,
                   g_session.notif_group_error);
         M403_LOGE("DIAG BO CLASS dev=%p user=%" PRIu64 "/%" PRIu64
                   " cs=%" PRIu64 "/%" PRIu64 " desc=%" PRIu64 "/%" PRIu64
                   " tls=%" PRIu64 "/%" PRIu64 " varying=%" PRIu64 "/%" PRIu64
                   " other=%" PRIu64 "/%" PRIu64,
                   (void *)kdev,
                   g_m403_bo_stats.class_n[PAN_KMOD_BO_DIAG_USER],
                   g_m403_bo_stats.class_bytes[PAN_KMOD_BO_DIAG_USER],
                   g_m403_bo_stats.class_n[PAN_KMOD_BO_DIAG_CS],
                   g_m403_bo_stats.class_bytes[PAN_KMOD_BO_DIAG_CS],
                   g_m403_bo_stats.class_n[PAN_KMOD_BO_DIAG_DESC],
                   g_m403_bo_stats.class_bytes[PAN_KMOD_BO_DIAG_DESC],
                   g_m403_bo_stats.class_n[PAN_KMOD_BO_DIAG_TLS],
                   g_m403_bo_stats.class_bytes[PAN_KMOD_BO_DIAG_TLS],
                   g_m403_bo_stats.class_n[PAN_KMOD_BO_DIAG_VARYING],
                   g_m403_bo_stats.class_bytes[PAN_KMOD_BO_DIAG_VARYING],
                   g_m403_bo_stats.class_n[PAN_KMOD_BO_DIAG_OTHER],
                   g_m403_bo_stats.class_bytes[PAN_KMOD_BO_DIAG_OTHER]);
         M403_LOGE("DIAG BO CLASS2 dev=%p"
                   " pushset_live=%u pushset_steal=%u pushset_max_slots=%u"
                   " push_overflow_layouts=%u tls_bo_max=%u tls_per_thread=%u",
                   (void *)kdev,
                   panvk_kbase_diag_pushset_count(),
                   panvk_kbase_diag_pushset_steal_count(),
                   panvk_kbase_diag_pushset_max_slots(),
                   panvk_kbase_diag_push_overflow_layouts(),
                   panvk_kbase_diag_tls_bo_max(),
                   panvk_kbase_diag_tls_per_thread());
         {
            uint64_t commit[PAN_KMOD_BO_DIAG_CLASS_COUNT], ctot = 0, vtot = 0;
            uint64_t queried = 0, skipped = 0;

            kbase_m403_commit_stats(kdev, commit, &ctot, &vtot, &queried, &skipped);
            M403_LOGE("DIAG COMMIT dev=%p t=%" PRIu64 "s tls_commit=%" PRIu64
                      " tls_va=%" PRIu64 " all_commit=%" PRIu64
                      " all_va=%" PRIu64 " user_commit=%" PRIu64
                      " cs_commit=%" PRIu64 " desc_commit=%" PRIu64
                      " varying_commit=%" PRIu64 " other_commit=%" PRIu64
                      " q=%" PRIu64 " skip=%" PRIu64,
                      (void *)kdev,
                      (uint64_t)((os_time_get_nano() - g_m403_diag.t0) /
                                 1000000000ull),
                      commit[PAN_KMOD_BO_DIAG_TLS],
                      g_m403_bo_stats.class_bytes[PAN_KMOD_BO_DIAG_TLS],
                      ctot, vtot,
                      commit[PAN_KMOD_BO_DIAG_USER],
                      commit[PAN_KMOD_BO_DIAG_CS],
                      commit[PAN_KMOD_BO_DIAG_DESC],
                      commit[PAN_KMOD_BO_DIAG_VARYING],
                      commit[PAN_KMOD_BO_DIAG_OTHER], queried, skipped);
         }
         M403_LOGE("DIAG QUEUES %s", panvk_kbase_diag_queues_line());
      }
      {
         char rates[512];

         /* These counters are process-global, so the rates line is printed
          * ONCE per tick -- outside the per-device loop. Printing it per
          * device made the second device consume the window after a few
          * milliseconds and report gpu_busy=267855%. */
         panvk_kbase_diag_rates_line(rates, sizeof(rates),
                                     (uint64_t)g_m206.submits); kbase_m422c_hw_append(rates, sizeof(rates));
         M403_LOGE("DIAG RATES t=%" PRIu64 "s %s",
                   (uint64_t)((os_time_get_nano() - g_m403_diag.t0) /
                              1000000000ull),
                   rates);
                      M412_CPU_LINE((uint64_t)((os_time_get_nano() - g_m403_diag.t0) / 1000000000ull));








                      M419_SUBMIT_LINE((uint64_t)((os_time_get_nano() - g_m403_diag.t0) / 1000000000ull));
      }
   }
   pthread_mutex_unlock(&g_m403_diag.lock);
   return NULL;
}

static void
kbase_m403_diag_spawn(void)
{
   pthread_t th;

   pthread_mutex_lock(&g_m403_diag.lock);
   kbase_m403_diag_cond_init();
   pthread_mutex_unlock(&g_m403_diag.lock);
   if (pthread_create(&th, NULL, kbase_m403_diag_thread, NULL) != 0) {
      M403_LOGE("DIAG: could not start the resource thread");
      pthread_mutex_lock(&g_m403_diag.lock);
      g_m403_diag.thread_joining = false;
      pthread_mutex_unlock(&g_m403_diag.lock);
      return;
   }
   pthread_mutex_lock(&g_m403_diag.lock);
   g_m403_diag.thread = th;
   g_m403_diag.thread_started = true;
   pthread_mutex_unlock(&g_m403_diag.lock);
   M403_LOGE("DIAG: resource logging ON (every 5 s, per live kmod dev)");
}

static void
kbase_m403_diag_register(struct kbase_kmod_dev *kdev)
{
   bool start = false;

   pthread_mutex_lock(&g_m403_diag.lock);
   for (unsigned i = 0; i < g_m403_diag.n; i++) {
      if (g_m403_diag.devs[i] == kdev) {
         pthread_mutex_unlock(&g_m403_diag.lock);
         return;
      }
   }
   if (g_m403_diag.n < M403_MAX_DEVS) {
      if (g_m403_diag.n == 0)
         g_m403_diag.t0 = os_time_get_nano();
      g_m403_diag.devs[g_m403_diag.n++] = kdev;
      if (!g_m403_diag.thread_started && !g_m403_diag.thread_joining) {
         g_m403_diag.stop = false;
         start = true;
      }
   } else {
      M403_LOGE("DIAG: device registry full (%u), %p not tracked",
                (unsigned)M403_MAX_DEVS, (void *)kdev);
   }
   pthread_mutex_unlock(&g_m403_diag.lock);

   if (start)
      kbase_m403_diag_spawn();
}

static void
kbase_m403_diag_unregister(struct kbase_kmod_dev *kdev)
{
   pthread_t th = (pthread_t)0;
   bool found = false, join_it = false, restart = false;

   pthread_mutex_lock(&g_m403_diag.lock);
   for (unsigned i = 0; i < g_m403_diag.n; i++) {
      if (g_m403_diag.devs[i] == kdev) {
         g_m403_diag.devs[i] = g_m403_diag.devs[--g_m403_diag.n];
         found = true;
         break;
      }
   }
   if (found && g_m403_diag.n == 0 && g_m403_diag.thread_started) {
      g_m403_diag.stop = true;
      if (g_m403_diag.cond_ready)
         pthread_cond_signal(&g_m403_diag.cond);
      g_m403_diag.thread_joining = true;
      th = g_m403_diag.thread;
      join_it = true;
   }
   pthread_mutex_unlock(&g_m403_diag.lock);

   if (join_it) {
      pthread_join(th, NULL);
      pthread_mutex_lock(&g_m403_diag.lock);
      g_m403_diag.thread_started = false;
      g_m403_diag.thread_joining = false;
      restart = g_m403_diag.n > 0;
      if (restart)
         g_m403_diag.stop = false;
      pthread_mutex_unlock(&g_m403_diag.lock);
      if (restart)
         kbase_m403_diag_spawn();
   }
}

#define KBASE_DIAG_BO_ADD(kdev, sz, cls)                                       \
   do {                                                                       \
      const unsigned _c = (cls) < PAN_KMOD_BO_DIAG_CLASS_COUNT                 \
                             ? (cls)                                          \
                             : (unsigned)PAN_KMOD_BO_DIAG_OTHER;              \
      (void)(kdev);                                                           \
      g_m403_bo_stats.n++;                                                    \
      g_m403_bo_stats.bytes += (sz);                                          \
      g_m403_bo_stats.class_n[_c]++;                                          \
      g_m403_bo_stats.class_bytes[_c] += (sz);                                \
      if (g_m403_bo_stats.n > g_m403_bo_stats.peak_n)                         \
         g_m403_bo_stats.peak_n = g_m403_bo_stats.n;                          \
      if (g_m403_bo_stats.bytes > g_m403_bo_stats.peak_bytes)                 \
         g_m403_bo_stats.peak_bytes = g_m403_bo_stats.bytes;                  \
   } while (0)

#define KBASE_DIAG_BO_DEL(kdev, sz, cls)                                       \
   do {                                                                       \
      const unsigned _c = (cls) < PAN_KMOD_BO_DIAG_CLASS_COUNT                 \
                             ? (cls)                                          \
                             : (unsigned)PAN_KMOD_BO_DIAG_OTHER;              \
      (void)(kdev);                                                           \
      if (g_m403_bo_stats.n)                                                  \
         g_m403_bo_stats.n--;                                                 \
      if (g_m403_bo_stats.bytes >= (sz))                                      \
         g_m403_bo_stats.bytes -= (sz);                                       \
      if (g_m403_bo_stats.class_n[_c])                                        \
         g_m403_bo_stats.class_n[_c]--;                                       \
      if (g_m403_bo_stats.class_bytes[_c] >= (sz))                            \
         g_m403_bo_stats.class_bytes[_c] -= (sz);                             \
   } while (0)

void
pan_kmod_bo_diag_set_class(struct pan_kmod_bo *bo, unsigned cls)
{
   if (!bo)
      return;

   if (cls >= PAN_KMOD_BO_DIAG_CLASS_COUNT)
      cls = PAN_KMOD_BO_DIAG_OTHER;

   const unsigned old = bo->diag_class;

   if (old == cls)
      return;

   if (g_m403_bo_stats.class_n[old])
      g_m403_bo_stats.class_n[old]--;
   if (g_m403_bo_stats.class_bytes[old] >= bo->size)
      g_m403_bo_stats.class_bytes[old] -= bo->size;

   g_m403_bo_stats.class_n[cls]++;
   g_m403_bo_stats.class_bytes[cls] += bo->size;

   bo->diag_class = (uint8_t)cls;
}
#else
#define KBASE_DIAG_BO_ADD(kdev, sz, cls) ((void)0)
#define KBASE_DIAG_BO_DEL(kdev, sz, cls) ((void)0)

void
pan_kmod_bo_diag_set_class(struct pan_kmod_bo *bo, unsigned cls)
{
   (void)bo;
   (void)cls;
}

/* make M403_LOGE usable outside #ifdef blocks in this file (the added
 * bring-up lines must vanish completely in non-DIAG builds). */
#define M403_LOGE(...) ((void)0)
#endif

static struct pan_kmod_dev *
kbase_kmod_dev_create(int fd, uint32_t flags,
                      const struct pan_kmod_driver *drv_info,
                      const struct pan_kmod_allocator *allocator)
{
   M403_LOGE("DIAG dev_create ENTER: fd=%d flags=0x%x", fd, flags);

   struct kbase_kmod_dev *dev =
      pan_kmod_alloc(allocator, sizeof(*dev));
   if (!dev) {
      M403_LOGE("DIAG dev_create FAIL: out of memory for %zu bytes",
                sizeof(*dev));
      return NULL;
   }

   /* The KCPU queue and stream are created lazily on first use. */
   kbase_export_init(dev, fd);

   /* the timeline cell pool's lock. The pool itself (one CSF_EVENT
    * page) is allocated on first use. */
   pthread_mutex_init(&dev->cell_pool.lock, NULL);

   /* A session-marked run reports its KICK/notification totals at exit even if
    * it never kicked anything, so the runner always gets a definitive END line
    * for the process it started.
    */
   /* KBASE_SESSION_MARKER is deleted. */

   /* kbase has no DRM identity: pan_kmod_dev_create() passes drv_info == NULL
    * and the backend reports the kbase UAPI version as the driver version
    * instead (below).
    */
   const struct pan_kmod_driver kbase_driver = {0};
   pan_kmod_dev_init(&dev->base, fd, flags, &kbase_driver, &kbase_kmod_ops,
                     allocator);

   /* --- 1. version handshake ------------------------------------------- */
   struct kbase_ioctl_version_check version = { 0 };

   /* panvk creates the logical device's kmod dev from
    * os_dupfd_cloexec(physical_device->kmod.dev->fd), so both share one kbase
    * "file" and one GPU context.  kbase refuses a second VERSION_CHECK on a
    * file that already negotiated a version (EPERM) - on a dup that is the
    * expected path, not a failure: the context and its properties are already
    * there, so reuse the cached version and skip SET_FLAGS below.
    */
   static uint16_t cached_uapi_major, cached_uapi_minor;
   bool already_initialised = false;

   if (pan_kmod_ioctl(fd, KBASE_IOCTL_VERSION_CHECK, &version)) {
      if (errno == EPERM && cached_uapi_major != 0) {
         already_initialised = true;
         version.major = cached_uapi_major;
         version.minor = cached_uapi_minor;
      } else {
         mesa_loge("kbase: KBASE_IOCTL_VERSION_CHECK failed: %s",
                   strerror(errno));
         M403_LOGE("DIAG dev_create FAIL: KBASE_IOCTL_VERSION_CHECK failed");
         goto err_free;
      }
   } else {
      cached_uapi_major = version.major;
      cached_uapi_minor = version.minor;
   }

   if (already_initialised) {
      mesa_logi("kbase: fd %d is a dup of an already initialised kbase file - "
                "reusing UAPI %u.%u and the existing context",
                fd, version.major, version.minor);
   }

   dev->uapi.major = version.major;
   dev->uapi.minor = version.minor;

   mesa_logi("kbase: kernel UAPI version %u.%u (headers are r52p0 / 1.33, "
             "minimum accepted %u.%u)",
             version.major, version.minor, KBASE_MIN_UAPI_MAJOR,
             KBASE_MIN_UAPI_MINOR);

   if (version.major != KBASE_MIN_UAPI_MAJOR ||
       version.minor < KBASE_MIN_UAPI_MINOR) {
      mesa_loge("kbase: unsupported kernel UAPI version %u.%u", version.major,
                version.minor);
      M403_LOGE("DIAG dev_create FAIL: unsupported kernel UAPI version");
      goto err_free;
   }

   /* The pan_kmod core takes the driver version from DRM, which does not
    * exist for kbase: report the kbase UAPI version instead so that
    * pan_kmod_driver_version_at_least() keeps working.
    */
   dev->base.driver.version.major = version.major;
   dev->base.driver.version.minor = version.minor;

   /* --- 2. create the kernel context ----------------------------------- */
   if (!already_initialised) {
      struct kbase_ioctl_set_flags set_flags = { 0 };

      if (pan_kmod_ioctl(fd, KBASE_IOCTL_SET_FLAGS, &set_flags)) {
         mesa_loge("kbase: KBASE_IOCTL_SET_FLAGS failed: %s", strerror(errno));
         M403_LOGE("DIAG dev_create FAIL: KBASE_IOCTL_SET_FLAGS failed");
         goto err_free;
      }

      /* Carve the JIT (== CUSTOM_VA) zone out of SAME_VA.  This has to happen
       * before the first MEM_ALLOC of this context, which is why it sits here
       * rather than next to the tiler heap.  A dup fd shares the context and
       * the zone, so it is skipped for already_initialised.
       */
      struct kbase_ioctl_mem_jit_init jit = {
         .va_pages = KBASE_JIT_VA_PAGES,
         .max_allocations = KBASE_JIT_MAX_ALLOCATIONS,
         .trim_level = KBASE_JIT_TRIM_LEVEL,
         .group_id = KBASE_JIT_GROUP_ID,
         .phys_pages = KBASE_JIT_VA_PAGES,
      };

      if (pan_kmod_ioctl(fd, KBASE_IOCTL_MEM_JIT_INIT, &jit)) {
         if (errno == EINVAL) {
            /* kctx->jit_va already set: someone initialised this context's JIT
             * zone before us.  Harmless, the zone is there.
             */
            mesa_logi("kbase: JIT zone already initialised on this context");
         } else {
            /* Not fatal: everything that does not need CUSTOM_VA still works.
             * The tiler heap will fail later with a clear ENOMEM.
             */
            mesa_loge("kbase: KBASE_IOCTL_MEM_JIT_INIT failed: %s; tiler heaps "
                      "will not be allocatable in this context",
                      strerror(errno));
         }
      } else {

      /* The EXEC_VA zone is lazily created as well, and it is the only place the
       * 32-bit shader PC can reach, so executable memory must live in it.  The
       * vendor calls this right after MEM_JIT_INIT, in the same context-setup
       * helper:
       * 0x2e436a4  mov w1, #0x8026; movk w1, #0x4008, lsl #16 -> 0x40088026
       * == _IOW(0x80, 38, 8) == KBASE_IOCTL_MEM_EXEC_INIT
       * 0x2e4218c  bl that wrapper (0x2e4214c above is MEM_JIT_INIT)
       * and derives 4 GiB for va_pages in that same function (0x13bc0b8).
       */
      struct kbase_ioctl_mem_exec_init exec_init = {
         .va_pages = KBASE_EXEC_VA_PAGES,
      };

      if (pan_kmod_ioctl(fd, KBASE_IOCTL_MEM_EXEC_INIT, &exec_init)) {
         if (errno == EINVAL) {
            mesa_logi("kbase: EXEC_VA zone already initialised on this context");
         } else {
            mesa_loge("kbase: KBASE_IOCTL_MEM_EXEC_INIT failed: %s; shader code "
                      "cannot be made executable", strerror(errno));
         }
      } else {
         mesa_logi("kbase: EXEC_VA zone initialised (%" PRIu64 " pages)",
                   (uint64_t)KBASE_EXEC_VA_PAGES);
      }
         mesa_logi("kbase: JIT zone initialised (%" PRIu64 " VA pages, "
                   "max_allocations %u, trim_level %u)",
                   (uint64_t)KBASE_JIT_VA_PAGES, KBASE_JIT_MAX_ALLOCATIONS,
                   KBASE_JIT_TRIM_LEVEL);
      }
   }

   /* --- 3. read the GPU properties ------------------------------------- */
   struct kbase_ioctl_get_gpuprops query = { 0 };
   int blob_size = pan_kmod_ioctl(fd, KBASE_IOCTL_GET_GPUPROPS, &query);

   if (blob_size <= 0) {
      mesa_loge("kbase: KBASE_IOCTL_GET_GPUPROPS(size=0) failed: %s",
                strerror(errno));
      M403_LOGE("DIAG dev_create FAIL: KBASE_IOCTL_GET_GPUPROPS(size=0) failed");
      goto err_free;
   }

   uint8_t *blob = pan_kmod_alloc(allocator, blob_size);
   if (!blob) {
      M403_LOGE("DIAG dev_create FAIL: out of memory for the %d-byte "
                "gpuprops blob", blob_size);
      goto err_free;
   }

   query.buffer = (uint64_t)(uintptr_t)blob;
   query.size = blob_size;
   query.flags = 0;

   if (pan_kmod_ioctl(fd, KBASE_IOCTL_GET_GPUPROPS, &query) <= 0) {
      mesa_loge("kbase: KBASE_IOCTL_GET_GPUPROPS(read) failed: %s",
                strerror(errno));
      M403_LOGE("DIAG dev_create FAIL: KBASE_IOCTL_GET_GPUPROPS(read) "
                "failed");
      pan_kmod_free(allocator, blob);
      goto err_free;
   }

   uint64_t v;

#define GET(prop, field)                                                        \
   do {                                                                         \
      if (gpuprops_lookup(blob, blob_size, KBASE_GPUPROP_##prop, &v))           \
         dev->gpu.field = (uint32_t)v;                                          \
      else                                                                      \
         mesa_logw("kbase: GPUPROP " #prop " missing from the blob");           \
   } while (0)

   if (gpuprops_lookup(blob, blob_size, KBASE_GPUPROP_RAW_GPU_ID, &v))
      dev->gpu.raw_gpu_id = v;
   else
      mesa_logw("kbase: GPUPROP RAW_GPU_ID missing from the blob");

   GET(RAW_CORE_FEATURES, raw_core_features);
   GET(RAW_TILER_FEATURES, raw_tiler_features);
   GET(RAW_MEM_FEATURES, raw_mem_features);
   GET(RAW_THREAD_FEATURES, raw_thread_features);
   GET(TEXTURE_FEATURES_0, texture_features[0]);
   GET(TEXTURE_FEATURES_1, texture_features[1]);
   GET(TEXTURE_FEATURES_2, texture_features[2]);
   GET(TEXTURE_FEATURES_3, texture_features[3]);
   GET(MAX_THREADS, max_threads);
   GET(MAX_WORKGROUP_SIZE, max_workgroup_size);
   GET(MAX_REGISTERS, max_registers);
   GET(MAX_TASK_QUEUE, max_task_queue);

   /* L2_NUM_L2_SLICES and RAW_L2_FEATURES are u8/u64 respectively. */
   if (gpuprops_lookup(blob, blob_size, KBASE_GPUPROP_L2_NUM_L2_SLICES, &v))
      dev->gpu.l2_num_slices = (uint32_t)v;
   if (gpuprops_lookup(blob, blob_size, KBASE_GPUPROP_RAW_L2_FEATURES, &v))
      dev->gpu.raw_l2_features = (uint32_t)v;

   if (gpuprops_lookup(blob, blob_size, KBASE_GPUPROP_TLS_ALLOC, &v))
      dev->gpu.tls_alloc = (uint32_t)v;

   /* v15 thread-activation granularity - the id this backend reads is
    * UNVERIFIED (see the top of the file); the environment override exists so
    * the assumption can be re-tested without a rebuild.
    */
   dev->gpu.granularity_source = "gpuprop 88 (VERIFIED against blob)";
   if (gpuprops_lookup(blob, blob_size,
                       KBASE_GPUPROP_THREAD_NUM_ACTIVE_GRANULARITY_UNVERIFIED,
                       &v)) {
      dev->gpu.num_threads_active_granularity = (uint32_t)v;
      dev->gpu.granularity_is_unverified_gpuprop = true;
   } else {
      dev->gpu.granularity_source = "absent from the GPUPROPS blob";
      mesa_logw("kbase: GPUPROP %u (thread granularity, UNVERIFIED) missing "
                "from the blob",
                KBASE_GPUPROP_THREAD_NUM_ACTIVE_GRANULARITY_UNVERIFIED);
   }

   uint64_t shader_present = 0;
   if (!gpuprops_lookup(blob, blob_size, KBASE_GPUPROP_RAW_SHADER_PRESENT,
                        &shader_present))
      mesa_logw("kbase: GPUPROP RAW_SHADER_PRESENT missing from the blob");

   uint64_t mmu_features = 0;
   if (!gpuprops_lookup(blob, blob_size, KBASE_GPUPROP_RAW_MMU_FEATURES,
                        &mmu_features))
      mesa_logw("kbase: GPUPROP RAW_MMU_FEATURES missing from the blob");

#undef GET

   pan_kmod_free(allocator, blob);

   /* --- 4. translate to pan_kmod_dev_props ----------------------------- */
   struct pan_kmod_dev_props *props = &dev->base.props;

   /* The v15 GPUs use the 64-bit "GPU wide id"; pan_arch()/pan_prod_id()
    * decode arch_major from bits [63:56], so the raw value is what Mesa
    * wants here.
    */
   props->gpu_id = dev->gpu.raw_gpu_id;
   props->gpu_variant = dev->gpu.raw_core_features & 0xff;

   props->shader_present = shader_present;
   dev->shader_core_count = util_bitcount64(shader_present);

   props->tiler_features = dev->gpu.raw_tiler_features;
   props->mem_features = dev->gpu.raw_mem_features;
   props->mmu_features = (uint32_t)mmu_features;

   props->l2_features = dev->gpu.raw_l2_features;

   memcpy(props->texture_features, dev->gpu.texture_features,
          sizeof(props->texture_features));

   props->max_threads_per_core = dev->gpu.max_threads;

   /* thread_features uses the same encoding as the panthor GPU info:
    * bits[21:0] = registers per core, bits[31:24] = max tasks per core.
    * Cross-checked against the dedicated GPUPROPS fields on the sample
    * device (81920 registers, 16 tasks).
    */
   props->num_registers_per_core = dev->gpu.raw_thread_features & 0x3fffff;
   props->max_tasks_per_core = dev->gpu.raw_thread_features >> 24;

   /* THREAD_MAX_WORKGROUP_SIZE is 0 on the sample device while the derived
    * MAX_WORKGROUP_SIZE is 256, so use the derived property.  panthor
    * asserts on a zero value, which is what would happen otherwise.
    */
   props->max_threads_per_wg = dev->gpu.max_workgroup_size;

   props->max_tls_instance_per_core =
      dev->gpu.tls_alloc ? dev->gpu.tls_alloc : props->max_threads_per_core;

   /* v15 derives the usable thread count from the granularity instead of from
    * MAX_WORKGROUP_SIZE.  UNVERIFIED source, see the top of the file.
    */
   props->num_threads_active_granularity =
      dev->gpu.num_threads_active_granularity;
   if (pan_arch(props->gpu_id) >= 15 &&
       !props->num_threads_active_granularity) {
      mesa_loge("kbase: arch %u requires a non-zero thread granularity",
                pan_arch(props->gpu_id));
   }

   /* No AFBC feature register on CSF parts (same reasoning as panthor). */
   props->afbc_features = 0;

   props->gpu_can_query_timestamp = true;

   /* ASSUMED: kbase does not report a page-size bitmap.  The sample device
    * runs a 4K-page kernel, and 2M is what panthor advertises by default.
    */
   props->pgsize_bitmap = PAN_PGSIZE_4K | PAN_PGSIZE_2M;

   /* kbase does not allocate queue ring buffers for us: the UMD allocates,
    * registers and binds them, and writes the CALL instruction itself (see
    * pan_kmod_group_create()).  panvk uses this to skip the panthor-shaped
    * per-subqueue CS initialization in init_subqueue().
    */
   props->kmd_owns_queue_ringbuf = false;

   /* Capability boundary of this backend: /dev/mali0 is not a DRM device (no
    * syncobj), and SAME_VA kbase assigns GPU VAs itself -- vm_bind(MAP) at a
    * caller-chosen VA fails on purpose.  panvk uses these two flags to decide
    * whether it may advertise sparse binding/residency and capture/replay.
    */
   props->kmd_has_drm_syncobj = false;
   props->kmd_has_explicit_va = false;

   /* Measured, not assumed: MEM_ALLOC clears BASE_MEM_COHERENT_SYSTEM on this
    * device and rejects COHERENT_SYSTEM_REQUIRED, so the GPU is not coherent
    * with the CPU (probe/stage6_coherency.c).  Kept explicit because
    * pan_kmod_flush_bo_map_syncs() reads it.  See kbase_mem_flags().
    */
   props->is_io_coherent = false;

   /* --- 5. CSIF information -------------------------------------------- */
   union kbase_ioctl_cs_get_glb_iface glb = {0};

   if (pan_kmod_ioctl(fd, KBASE_IOCTL_CS_GET_GLB_IFACE, &glb)) {
      mesa_loge("kbase: KBASE_IOCTL_CS_GET_GLB_IFACE failed: %s",
                strerror(errno));
   } else {
      dev->glb_version = glb.out.glb_version;
      dev->glb_instr_features = glb.out.instr_features;

      struct kbase_cs_group_control group = {0};
      struct kbase_cs_stream_control stream = {0};
      union kbase_ioctl_cs_get_glb_iface fill = {0};
      fill.in.max_group_num = 1;
      fill.in.max_total_stream_num = 1;
      fill.in.groups_ptr = (uint64_t)(uintptr_t)&group;
      fill.in.streams_ptr = (uint64_t)(uintptr_t)&stream;

      if (pan_kmod_ioctl(fd, KBASE_IOCTL_CS_GET_GLB_IFACE, &fill)) {
         mesa_loge("kbase: CS_GET_GLB_IFACE (fill) failed: %s", strerror(errno));
      } else {
         dev->csif.csg_slot_count = glb.out.group_num;
         dev->csif.cs_slot_count =
            glb.out.group_num ? glb.out.total_stream_num / glb.out.group_num : 0;
         /* Per-stream features: bits[7:0] = work registers - 1,
          * bits[15:8] = scoreboard slots.
          */
         dev->csif.cs_reg_count = (stream.features & 0xff) + 1;
         dev->csif.scoreboard_slot_count = (stream.features >> 8) & 0xff;
         /* Same window as panthor: our CALL's operands live in the top four
          * registers (d124/r126), so panvk must keep them free between
          * submissions.  See KBASE_FLUSH_KERNEL_REGS.
          */
         dev->csif.unpreserved_cs_reg_count = KBASE_FLUSH_KERNEL_REGS;
         dev->csif_valid = true;

         mesa_logi("kbase: csif glb=0x%08x (major=%u minor=%u) groups=%u "
                   "streams_per_group=%u cs_regs=%u scoreboards=%u "
                   "instr_features=0x%x unpreserved_cs_regs=%u (top window, as panthor)",
                   glb.out.glb_version, (glb.out.glb_version >> 24) & 0xff,
                   (glb.out.glb_version >> 16) & 0xff, dev->csif.csg_slot_count,
                   dev->csif.cs_slot_count, dev->csif.cs_reg_count,
                   dev->csif.scoreboard_slot_count, glb.out.instr_features,
                   dev->csif.unpreserved_cs_reg_count);
      }
   }

   /* Everything below is only needed once real GPU work happens. Left at 0
    * and logged rather than guessed.
    *
    * GPU_UNCACHED is supported and must be advertised. This backend
    * already allocates with it in two places that bypass the generic flag path
    * (kbase_mem_flags() is called directly): the per-queue ring buffers below
    * and the group sync object kbase_kmod_group_create() allocates. Anything
    * that goes through panvk's generic path instead has its flags filtered by
    * panvk_device_adjust_bo_flags() (panvk_device.h:176-190), which drops every
    * bit the backend does not advertise here -- so NOT listing GPU_UNCACHED
    * silently turned panvk's "Device RW uncached memory pool"
    * (device->mempools.rw_nc, panvk_vX_device.c:85-95, whose create_flags ask
    * for exactly this bit) into GPU-cacheable memory: measured the pool's
    * MEM_ALLOC going out with req=0x000000000000080f instead of 0x000000000020080f
    * (skills/census SKILL.md, tools/rwnc-census.c). That pool holds the query
    * availability words and the CSF event syncobjs, i.e. objects the GPU writes
    * and the CPU reads on the completion path -- the same class of object the
    * group sync BO already had to be fixed for in.
    *
    * History (git-hist, 92 versions of this file): this line was `= 0` in the
    * backend's first commit (be60769e5e0, 09-17) and was changed exactly once,
    * by fd64c2f0897 (09-19, W7 "allocate executable memory through
    * MEM_EXEC_INIT + GPU_EX"), to add EXECUTABLE for the very same reason -- a
    * new capability had to be advertised before adjust_bo_flags() would stop
    * clearing it. GPU_UNCACHED was simply never added, and nothing noticed
    * because the two users inside this file never consult supported_bo_flags.
    * panthor advertises EXECUTABLE | NO_MMAP | GPU_UNCACHED; kbase supports the
    * same flag (kbase_mem_flags() maps it to KBASE_BASE_MEM_UNCACHED_GPU).
    */
   props->supported_bo_flags = PAN_KMOD_BO_FLAG_EXECUTABLE |
                               PAN_KMOD_BO_FLAG_ALLOC_ON_FAULT |
                               PAN_KMOD_BO_FLAG_GPU_UNCACHED;
   props->supported_vm_op_flags = 0;

   /* There is no kbase UAPI in this stage's whitelist to query the allowed
    * group priorities, so use the same fallback panthor uses when its
    * GROUP_PRIORITIES_INFO query is unavailable: LOW and MEDIUM.  Without
    * this, panvk's check_global_priority() rejects the default (MEDIUM)
    * queue with VK_ERROR_NOT_PERMITTED_KHR and vkCreateDevice() fails with
    * no diagnostic.
    */
   props->allowed_group_priorities_mask =
      PAN_KMOD_GROUP_ALLOW_PRIORITY_LOW | PAN_KMOD_GROUP_ALLOW_PRIORITY_MEDIUM;
   /* W152: CSF parts count GPU timestamps in nanoseconds (the vendor blob on
    * this device reports VkPhysicalDeviceLimits::timestampPeriod = 1.0 ns), so
    * report the matching frequency.  Leaving this 0 made
    * panvk_get_gpu_system_timestamp_period() return 0, which made every
    * vkCmdWriteTimestamp result read as 0 in userspace (W151).
    */
   props->timestamp_frequency = 1000000000;
   props->timestamp_cycles_to_ns_factor = 1.0;

   mesa_logi("kbase: gpu_id=0x%016" PRIx64 " variant=%u arch=%u cores=%u "
             "tiler_features=0x%x mem_features=0x%x mmu_features=0x%x "
             "l2_features=0x%x threads=%u wg=%u regs_per_core=%u tasks=%u",
             props->gpu_id, props->gpu_variant, pan_arch(props->gpu_id),
             dev->shader_core_count, props->tiler_features,
             props->mem_features, props->mmu_features, props->l2_features,
             props->max_threads_per_core, props->max_threads_per_wg,
             props->num_registers_per_core, props->max_tasks_per_core);

   /* Log the granularity together with the workgroup size it implies, using
    * the exact arithmetic pan_props.c applies for arch >= 15
    * (maxComputeWorkGroupInvocations is then clamped to half the core thread
    * count by panvk_vX_physical_device.c).
    */
   uint32_t gran = props->num_threads_active_granularity;
   if (gran && pan_arch(props->gpu_id) >= 15) {
      unsigned usable = pan_compute_max_usable_threads(props, 32);
      mesa_logi("kbase: thread granularity=%u [source: %s] -> "
                "max_threads_per_wg=%u, maxComputeWorkGroupInvocations=%u",
                gran, dev->gpu.granularity_source, usable,
                MIN2(usable, props->max_threads_per_core / 2));
   } else {
      mesa_logi("kbase: thread granularity=%u [source: %s]",
                gran, dev->gpu.granularity_source);
   }

#ifdef PANVK_KBASE_DIAG
   kbase_m403_diag_register(dev);
#endif
   M403_LOGE("DIAG dev_create OK: dev=%p fd=%d gpu_id=%#" PRIx64
             " arch=%u cores=%u", (void *)dev, fd, dev->base.props.gpu_id,
             pan_arch(dev->base.props.gpu_id), dev->shader_core_count);
   return &dev->base;

err_free:
   M403_LOGE("DIAG dev_create EXIT(fail): fd=%d", fd);
   pan_kmod_free(allocator, dev);
   return NULL;
}

/* Defined next to kbase_kmod_bo_free(), where the BO type is complete. */

static void
kbase_kmod_dev_destroy(struct pan_kmod_dev *dev)
{
#ifdef PANVK_KBASE_DIAG
   /* (p) /: PITFALLS 46 -- the device must leave the registry
    * *before* anything it walks (BO table, export state, cell pool) is torn
    * down; the thread only stops once the last device is gone. */
   kbase_m403_diag_unregister(to_kbase_kmod_dev(dev));
#endif

   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);

   /* leave the registries *before* the memory goes
    * away: their atexit walks must never see a freed device. */
   kbase_m206_forget_dev(kdev);

   /* No-op when the export was never used. */
   kbase_export_teardown(kdev);

   /* release the CSF_EVENT cell pool (SAME_VA munmap tears the GPU
    * mapping down with it). No-op when no timeline semaphore was ever
    * created. */
   if (kdev->cell_pool.host) {
      munmap(kdev->cell_pool.host, kdev->cell_pool.size);
      kdev->cell_pool.host = NULL;
      kdev->cell_pool.va = 0;
      kdev->cell_pool.size = 0;
   }
   pthread_mutex_destroy(&kdev->cell_pool.lock);

   pan_kmod_dev_cleanup(dev);
   pan_kmod_free(dev->allocator, kdev);
}

static struct pan_kmod_va_range
kbase_kmod_dev_query_user_va_range(const struct pan_kmod_dev *dev)
{
   const unsigned va_bits = MMU_FEATURES_VA_BITS(dev->props.mmu_features);

   return (struct pan_kmod_va_range){
      .start = 0,
      .size = 1ull << va_bits,
   };
}

/* --------------------------------------------------------------------------
 * Buffer objects and the (implicit) GPU VM
 *
 * kbase is a SAME_VA-only KMD on this device: MEM_ALLOC/MEM_IMPORT return a
 * *cookie*, mmap()ing that cookie both creates the CPU mapping and fixes the
 * GPU VA - the two addresses are the same.  There is therefore no way to ask
 * for a particular GPU VA, and no VM object to create: the fd *is* the VM.
 *
 * The flag values below are the ones the public r52p0 headers define
 * (mali_kbase_mem_flags.h / mali_base_kernel.h); the vendored UAPI subset in
 * kbase-uapi/ only carries the ioctl structs.
 * ------------------------------------------------------------------------ */

#define KBASE_PAGE_SIZE 4096

#define KBASE_BASE_MEM_PROT_CPU_RD (1ull << 0)
#define KBASE_BASE_MEM_PROT_CPU_WR (1ull << 1)
#define KBASE_BASE_MEM_PROT_GPU_RD (1ull << 2)
#define KBASE_BASE_MEM_PROT_GPU_WR (1ull << 3)
#define KBASE_BASE_MEM_COHERENT_SYSTEM (1ull << 10)
#define KBASE_BASE_MEM_COHERENT_LOCAL (1ull << 11)
/* same bit as the kernel's BASE_MEM_PROT_GPU_EX */
#define KBASE_BASE_MEM_PROT_GPU_EX (1ull << 4)
#define KBASE_BASE_MEM_CACHED_CPU (1ull << 12)
#define KBASE_BASE_MEM_SAME_VA (1ull << 13)
/* What an imported dma-buf comes back with: the returned value is only the
 * mmap() offset, and the first mmap() of it fixes the GPU VA. */
#define KBASE_BASE_MEM_NEED_MMAP (1ull << 14)
/* Import into the shared (SAME_VA) zone without requiring CPU VA == GPU VA.
 * Not required for the ioctl to succeed on r56 (measured: with a correct
 * in.phandle every flag set tried is accepted, see probe/stage137_dmabuf.c),
 * but it is what the kernel echoes back in out.flags for a UMM import. */
#define KBASE_BASE_MEM_IMPORT_SHARED (1ull << 18)
#define KBASE_BASE_MEM_UNCACHED_GPU (1ull << 21)
/* Same bit as the kernel's BASE_MEM_GROW_ON_GPF (mali_kbase_mem_flags.h: 1 << 9).
 * With it, MEM_ALLOC's in.commit_pages is the *initial* commit and
 * in.extension is how many pages the kernel adds per GPU page fault. */
#define KBASE_BASE_MEM_GROW_ON_GPF (1ull << 9)
/* initial / per-fault pages for PAN_KMOD_BO_FLAG_ALLOC_ON_FAULT regions.
 * The closed driver reserves a TLS region per command buffer with VA 16 MB and
 * only 3 pages committed; we reserve the same VA but, before this, committed
 * all of it (113 MB for the same shader). */
#define KBASE_GROW_ON_GPF_INITIAL_PAGES 4ull
#define KBASE_GROW_ON_GPF_EXTENSION_PAGES 64ull

/* CSF event memory (BASE_MEM_CSF_EVENT, bit 19). This is the flag that
 * makes kbase give the region a *permanent kernel mapping*, which is exactly
 * what kbase_phy_alloc_mapping_get() -- the function the KCPU CQS commands use
 * to reach a sync object -- needs. Without it the kernel logs
 * "Sync memory %llx already freed" and the CQS command is dropped (
 * landing matrix 0/5;: 6/8 with this flag, all four chains working).
 */
#define KBASE_BASE_MEM_CSF_EVENT (1ull << 19)

/* BASE_MEM_FIXABLE (mali_kbase_mem_flags.h, CSF: 1 << 29). A FIXABLE
 * region is placed in the kernel's FIXED_VA zone and its GPU VA is known as soon
 * as MEM_ALLOC_EX returns -- it does not move on mmap() the way a SAME_VA
 * region does. That zone is a bump allocator whose base is 64 KiB aligned, so a
 * VA request rounded up to 64 KiB comes back 64 KiB aligned (measured, both
 * arms: probe/tools/m414/m414-va-align.c case R, 120/120 with mixed sizes;
 * without the rounding only 53% land aligned -- case Q).
 */
#define KBASE_BASE_MEM_FIXABLE (1ull << 29)

/* The alignment a DRM_FORMAT_MOD_ARM_INTERLEAVED_64K image needs on its plane
 * base, and the smallest BO that can carry one: the 64K layout is chosen by
 * pan_mod.c:757-759 only when the extent is at least half a 64K tile in both
 * dimensions, and a 64K tile is 65536 B, so data_size_B is a multiple of
 * 64 KiB and never smaller than one tile.  panvk only sets
 * PAN_KMOD_BO_FLAG_VA_64K for allocations >= 64 KiB.
 */
#define KBASE_FIXED_VA_ALIGN (64ull * 1024ull)
#define KBASE_INTERLEAVED_64K_MIN_SIZE (64ull * 1024ull)

/* enum base_mem_import_type: "Import type with value 1 is deprecated". */
#define KBASE_BASE_MEM_IMPORT_TYPE_UMM 2

/* Cache maintenance directions for KBASE_IOCTL_MEM_SYNC, from
 * uapi/gpu/arm/midgard/mali_base_mem_priv.h.
 */
#define KBASE_BASE_SYNCSET_OP_MSYNC (1u << 0)
#define KBASE_BASE_SYNCSET_OP_CSYNC (1u << 1)

/* Translate pan_kmod BO flags into kbase's base_mem_alloc_flags.
 *
 * This device is NOT CPU-coherent, measured two independent ways by
 * probe/stage6_coherency.c (see probe/docs/kbase-submit-sync-design.md section
 * 2.4):
 *
 * - MEM_ALLOC(PROT* | COHERENT_SYSTEM) comes back with the bit *cleared*
 * (applied 0x0000200f for a requested 0x0000040f), which is exactly
 * mali_kbase_mem_linux.c:kbase_mem_alloc():
 * if ((*flags & BASE_MEM_COHERENT_SYSTEM) != 0 &&
 * !kbase_device_is_cpu_coherent(kctx->kbdev))
 * *flags &= ~BASE_MEM_COHERENT_SYSTEM;
 * - MEM_ALLOC(PROT* | COHERENT_SYSTEM_REQUIRED) fails with ENOMEM from the
 * neighbouring branch ("call required coherent mem when unavailable").
 *
 * So BASE_MEM_COHERENT_SYSTEM is never requested here.  What we do request:
 *
 * COHERENT_LOCAL  keeps the GPU's own cores coherent with each other
 * (KBASE_REG_SHARE_IN); it is the only coherency flag that
 * does something on a non-coherent system.
 * UNCACHED_GPU    requested when the caller asked for a GPU-uncached BO, and
 * always for the queue ring buffers: they are written by the
 * CPU and read by the GPU with no cache maintenance in
 * between, so the GPU must not have a cached view of them.
 * Note the kernel forbids CACHED_CPU + UNCACHED_GPU (it
 * clears UNCACHED_GPU -- "MMA violation"), which is fine:
 * we never ask for a cached CPU mapping.
 * CACHED_CPU      deliberately NOT set.  Without it kbase maps the CPU side
 * write-combine (mali_kbase_mem_linux.c: "if (!(reg->flags &
 * KBASE_REG_CPU_CACHED)) vma->vm_page_prot =
 * pgprot_writecombine(...)"), so a CPU write is visible to
 * the GPU without a flush.  With it we would need
 * KBASE_IOCTL_MEM_SYNC on every hand-off, which is what
 * kbase_kmod_flush_bo_map_syncs() below implements but
 * nothing in this backend currently asks for.
 */
/* ---------------------------------------------------------------------------
 * the allocation-attribute census.
 *
 * The per-round census compares command-stream bytes, which is why the
 * 1aabf1b1129 leftover (the group sync BO flipped to GPU-cacheable) survived
 * from 2026-09-18 to without anyone noticing: no byte of any command
 * stream changed. This records the other half -- every MEM_ALLOC this
 * backend issues, with the requested and the *returned* flags, the size and a
 * purpose tag -- as one `M311 ALLOC` line per allocation, behind
 * PANVK_KBASE_ALLOC_CENSUS=1 (default off, so the default environment is
 * unchanged). tools: skills/alloc-census.sh + skills/alloc-census.py.
 *
 * The tag is the allocation *site* (the backend knows no more than that); the
 * audit table in the package maps sites to the objects panvk puts in
 * them.
 * ------------------------------------------------------------------------- */
static bool
kbase_alloc_census_on(void)
{
   static int on = -1;

   if (on < 0)
      on = debug_get_bool_option("PANVK_KBASE_ALLOC_CENSUS", false) ? 1 : 0;
   return on > 0;
}

static void
kbase_alloc_census(const char *op, const char *tag, uint64_t size,
                   uint64_t req, uint64_t ret, int rc)
{
   static unsigned idx;

   if (!kbase_alloc_census_on())
      return;
   mesa_logi("M311 ALLOC %u %s %s size=%" PRIu64 " req=0x%016" PRIx64
             " ret=0x%016" PRIx64 " rc=%d",
             idx++, op, tag, size, req, ret, rc);
}

static uint64_t
kbase_mem_flags(uint32_t kmod_flags)
{
   uint64_t flags = KBASE_BASE_MEM_PROT_CPU_RD | KBASE_BASE_MEM_PROT_CPU_WR |
                    KBASE_BASE_MEM_PROT_GPU_RD | KBASE_BASE_MEM_PROT_GPU_WR |
                    KBASE_BASE_MEM_COHERENT_LOCAL;

   if (kmod_flags & PAN_KMOD_BO_FLAG_GPU_UNCACHED)
      flags |= KBASE_BASE_MEM_UNCACHED_GPU;

   if (kmod_flags & PAN_KMOD_BO_FLAG_WB_MMAP)
      flags |= KBASE_BASE_MEM_CACHED_CPU;

   if (kmod_flags & PAN_KMOD_BO_FLAG_IO_COHERENT)
      flags |= KBASE_BASE_MEM_COHERENT_SYSTEM;

   if (kmod_flags & PAN_KMOD_BO_FLAG_EXECUTABLE) {
      /* kbase_check_alloc_flags() rejects GPU_EX together with GPU_WR (and with
       * UNCACHED_GPU): a code region is CPU-writable, GPU-read-only.  The
       * rejection makes kbase_mem_alloc() return NULL, which
       * kbase_api_mem_alloc_ex() reports as -ENOMEM rather than EINVAL.
       */
      flags &= ~(KBASE_BASE_MEM_PROT_GPU_WR | KBASE_BASE_MEM_UNCACHED_GPU);
      flags |= KBASE_BASE_MEM_PROT_GPU_EX;
   }

   return flags;
}

struct kbase_kmod_bo {
   struct pan_kmod_bo base;

   /* What MEM_ALLOC/MEM_IMPORT returned.  For a SAME_VA region this is a cookie
    * until the region is mmap()ed (then the GPU VA == CPU VA); for a
    * non-SAME_VA region (EXEC_VA) it is already the real GPU VA.
    */
   uint64_t cookie;

   /* Flags MEM_ALLOC returned; SAME_VA selects which VA model applies. */
   uint64_t alloc_flags;

   /* Backend-private CPU mapping of the region, NULL until vm_bind(MAP) made
    * it (only SAME_VA mmappable regions need one).  In SAME_VA the region
    * *moves* to this address on the first mmap(), so this mapping is what
    * fixes -- and reports -- the GPU VA; it stays alive for the BO's lifetime
    * and is released in bo_free().  It is NEVER handed to a caller: panvk owns
    * the mappings it gets from pan_kmod_bo_mmap() and releases them with
    * os_munmap(), which would otherwise tear this VA down (W29).
    */
   void *va_map;

   bool imported;

   /* Caller-supplied label (pan_kmod_bo_set_label), e.g. "Command buffer
    * descriptor pool".  Reported with faults.
    */
   char label[48];
};

static struct kbase_kmod_bo *
to_kbase_kmod_bo(struct pan_kmod_bo *bo)
{
   return container_of(bo, struct kbase_kmod_bo, base);
}

/* The GPU VA of a region.
 *
 * - SAME_VA, mmappable: the region moves to its mmap() address, so the VA is
 * only known once the backend-private mapping exists (kbo->va_map); before
 * that MEM_ALLOC's value is nothing but a placeholder.
 * - SAME_VA, NO_MMAP (GPU-only): same placement rule; the flag only stops the
 * backend from *lending* the mapping to the caller.
 * - EXEC_VA: MEM_ALLOC returned the real VA; an mmap() is only a CPU view.
 * - FIXABLE (, PAN_KMOD_BO_FLAG_VA_64K): MEM_ALLOC_EX returned the real VA
 * and it never moves, so a CPU view is mmap(offset = VA) and nothing has to be
 * placed.
 */
static uint64_t
kbase_kmod_bo_gpu_va(struct kbase_kmod_bo *kbo)
{
   /* Placed regions (SAME_VA and NEED_MMAP/imported alike) report the address
    * their placement mmap returned; only a region that was never placed still
    * has MEM_ALLOC/MEM_IMPORT's raw value. */
   if (kbo->va_map)
      return (uint64_t)(uintptr_t)kbo->va_map;

   return kbo->cookie;
}

#ifdef PANVK_KBASE_DIAG
/* step 1b: the CLASS line reports the TLS *VA* (class_bytes), which is
 * identical before and after grow-on-fault change -- the reservation is
 * still one BO per command buffer. The number the memory problem is about is
 * the *committed* (backed) page count, and only KBASE_IOCTL_MEM_QUERY can tell
 * us that. One query per live BO, bucketed by the BO's diagnostic class.
 * MEM_QUERY wants "a GPU address contained in the region", so a BO that has not
 * been placed yet (no VA) is skipped and counted separately.
 */
static void
kbase_m403_commit_stats(struct kbase_kmod_dev *kdev,
                        uint64_t commit[PAN_KMOD_BO_DIAG_CLASS_COUNT],
                        uint64_t *commit_total, uint64_t *va_total,
                        uint64_t *queried, uint64_t *skipped)
{
   struct pan_kmod_dev *dev = &kdev->base;

   memset(commit, 0, sizeof(uint64_t) * PAN_KMOD_BO_DIAG_CLASS_COUNT);
   *commit_total = 0;
   *va_total = 0;
   *queried = 0;
   *skipped = 0;

   for (uint32_t h = 1; h <= kdev->next_bo_handle; h++) {
      struct pan_kmod_bo **slot =
         util_sparse_array_get(&dev->handle_to_bo.array, h);

      if (!slot || !*slot)
         continue;

      struct pan_kmod_bo *bo = *slot;
      struct kbase_kmod_bo *kbo = to_kbase_kmod_bo(bo);
      const unsigned cls = bo->diag_class < PAN_KMOD_BO_DIAG_CLASS_COUNT
                              ? bo->diag_class
                              : (unsigned)PAN_KMOD_BO_DIAG_OTHER;

      *va_total += bo->size;

      if (!kbo->va_map) {
         (*skipped)++;
         continue;
      }

      union kbase_ioctl_mem_query q = {
         .in = {.gpu_addr = kbase_kmod_bo_gpu_va(kbo),
                .query = KBASE_MEM_QUERY_COMMIT_SIZE},
      };
      if (ioctl(dev->fd, KBASE_IOCTL_MEM_QUERY, &q) != 0) {
         (*skipped)++;
         continue;
      }

      const uint64_t bytes = (uint64_t)q.out.value * 4096ull;

      commit[cls] += bytes;
      *commit_total += bytes;
      (*queried)++;

      if (*queried >= 8192)
         break;
   }
}

#endif

/* Place a SAME_VA region, i.e. spend MEM_ALLOC's placeholder on a mapping the
 * backend owns.  This must happen before anybody else mmap()s the BO: the
 * placeholder works exactly once (a second mmap() by it fails with EINVAL), and
 * whichever mmap() arrives first is the one that decides the region's final VA.
 * Callers get their own views with mmap(offset = VA) instead, which does not
 * touch this mapping (measured: kbase_map_semantics.c).
 */
/* Two live BOs must never claim overlapping GPU VA ranges.  With SAME_VA kbase a
 * BO's VA is the address its placement mmap returned, so an overlap means a
 * placeholder leaked into the VA -- which is exactly the bug the NO_MMAP rule
 * above fixes, and which shows up in CTS as a fault whose address belongs to
 * several BOs at once.  Loud on purpose: this is a driver invariant, not a hint.
 */
static void
kbase_kmod_check_bo_intervals(struct kbase_kmod_dev *kdev, struct pan_kmod_bo *bo,
                              uint64_t va)
{
   struct pan_kmod_dev *dev = &kdev->base;

   for (uint32_t h = 1; h <= kdev->next_bo_handle; h++) {
      struct pan_kmod_bo **slot =
         util_sparse_array_get(&dev->handle_to_bo.array, h);

      if (!slot || !*slot || *slot == bo)
         continue;

      struct kbase_kmod_bo *other = to_kbase_kmod_bo(*slot);
      const uint64_t ova = kbase_kmod_bo_gpu_va(other);

      if (va < ova + (*slot)->size && ova < va + bo->size) {
         mesa_loge("kbase: BO handle=0x%x [0x%" PRIx64 ", +0x%" PRIx64
                   ") overlaps live BO handle=0x%x [0x%" PRIx64 ", +0x%" PRIx64
                   ")", bo->handle, va, bo->size, (*slot)->handle, ova,
                   (*slot)->size);
         assert(!"kbase: live BO VA ranges must not overlap");
      }
   }
}

static int
kbase_kmod_bo_place(struct kbase_kmod_bo *kbo)
{
   /* SAME_VA regions move to their mmap() address, and a NEED_MMAP region --
    * what an imported dma-buf comes back as -- gets its GPU VA from that same
    * first mmap(). Both need the private placement mapping; an EXEC_VA region
    * already has its VA, and so does a FIXABLE region (PAN_KMOD_BO_FLAG_
    * VA_64K): MEM_ALLOC_EX returns its real GPU VA and no mmap() moves it, which
    * is exactly what lets the backend align it.
    */
   if (kbo->va_map ||
       !(kbo->alloc_flags & (KBASE_BASE_MEM_SAME_VA | KBASE_BASE_MEM_NEED_MMAP)))
      return 0;   /* EXEC_VA and FIXABLE regions already have their VA */

   /* Every SAME_VA region needs the placement mmap, including the ones panvk
    * marks PAN_KMOD_BO_FLAG_NO_MMAP: that flag only means "do not hand a CPU
    * mapping to the caller" (the generic pan_kmod_bo_mmap() enforces it), it
    * does NOT mean the region has a VA.  MEM_ALLOC's value is a placeholder from
    * the 256 KiB cookie zone, so using it as a VA makes several large GPU-only
    * regions overlap -- CTS session 2 hit a fault inside five of them at once.
    */
   void *va_map = os_mmap(NULL, kbo->base.size, PROT_READ | PROT_WRITE,
                          MAP_SHARED, kbo->base.dev->fd, (off_t)kbo->cookie);
   if (va_map == MAP_FAILED) {
      mesa_loge("kbase: mmap(cookie=0x%" PRIx64 ", size=%" PRIu64
                ") to place/learn the SAME_VA address failed: %s",
                kbo->cookie, kbo->base.size, strerror(errno));
      return -1;
   }

   kbo->va_map = va_map;
   kbase_kmod_check_bo_intervals(to_kbase_kmod_dev(kbo->base.dev), &kbo->base,
                                 (uint64_t)(uintptr_t)va_map);
   KBASE_TRACE("kbase: bo 0x%" PRIx64 " placed at %p size=%" PRIu64
             " by a private mapping (SAME_VA: CPU == GPU, kept for the BO's life)",
             kbo->cookie, va_map, kbo->base.size);
   return 0;
}

static struct pan_kmod_bo *
kbase_kmod_bo_alloc(struct pan_kmod_dev *dev, struct pan_kmod_vm *exclusive_vm,
                    uint64_t size, uint32_t flags)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);

   const bool alloc_on_fault = (flags & PAN_KMOD_BO_FLAG_ALLOC_ON_FAULT) != 0;
   const uint64_t aligned_size = ALIGN_POT(size, KBASE_PAGE_SIZE);

   /* give BOs that can carry a 64K-interleaved image a 64 KiB-aligned
    * GPU VA. See PAN_KMOD_BO_FLAG_VA_64K and the KBASE_BASE_MEM_FIXABLE note
    * above. This path and grow-on-fault are mutually exclusive by
    * construction (panvk never sets both): a TLS BO is never image memory, and
    * an image BO is never allocated on fault.
    */
   const bool va_64k = (flags & PAN_KMOD_BO_FLAG_VA_64K) != 0 &&
                       aligned_size >= KBASE_INTERLEAVED_64K_MIN_SIZE;

   assert(!(va_64k && alloc_on_fault));

   uint64_t out_gpu_va = 0;
   uint64_t out_flags = 0;

   if (va_64k) {
      /* MEM_ALLOC_EX + BASE_MEM_FIXABLE: the kernel hands back the real GPU VA
       * immediately and it stays put, so the VA (not a first mmap()) is what we
       * can align.  va_pages is rounded up to a 64 KiB multiple to keep the
       * FIXED_VA zone's bump allocator 64 KiB aligned -- and only va_pages:
       * commit_pages stays the real size, so the padding costs VA, not memory.
       */
      const uint64_t va_size = ALIGN_POT(aligned_size, KBASE_FIXED_VA_ALIGN);
      union kbase_ioctl_mem_alloc_ex mx = {0};

      mx.in.va_pages = va_size / KBASE_PAGE_SIZE;
      mx.in.commit_pages = aligned_size / KBASE_PAGE_SIZE;
      mx.in.flags = kbase_mem_flags(flags) | KBASE_BASE_MEM_FIXABLE;

      KBASE_TRACE("kbase: MEM_ALLOC_EX(FIXABLE) in: va_pages=%" PRIu64
                " (size=%" PRIu64 " rounded to 64K) commit_pages=%" PRIu64
                " flags=0x%08" PRIx64,
                (uint64_t)mx.in.va_pages, aligned_size,
                (uint64_t)mx.in.commit_pages, (uint64_t)mx.in.flags);

      const int rc = ioctl(dev->fd, KBASE_IOCTL_MEM_ALLOC_EX, &mx);

      kbase_alloc_census("MEM_ALLOC_EX", "bo", size, mx.in.flags, mx.out.flags,
                         rc);
      if (rc) {
         mesa_loge("kbase: MEM_ALLOC_EX(FIXABLE, %" PRIu64 " bytes, va %" PRIu64
                   " bytes) failed: %s", size, va_size, strerror(errno));
         return NULL;
      }
      if (mx.out.gpu_va & (KBASE_FIXED_VA_ALIGN - 1)) {
         /* The zone should always hand out aligned VAs for an aligned request;
          * if that ever stops being true the whole 64K-image fix is void, so say
          * so loudly instead of handing panvk a base the hardware cannot use.
          */
         mesa_loge("kbase: MEM_ALLOC_EX(FIXABLE) returned an unaligned VA "
                   "0x%" PRIx64 " (want 64K alignment)",
                   (uint64_t)mx.out.gpu_va);
      }
      out_gpu_va = mx.out.gpu_va;
      out_flags = mx.out.flags;
   } else {
      union kbase_ioctl_mem_alloc ma = {0};
      ma.in.va_pages = aligned_size / KBASE_PAGE_SIZE;
      ma.in.commit_pages = ma.in.va_pages;
      ma.in.flags = kbase_mem_flags(flags);

      if (alloc_on_fault) {
         /* (closed-driver parity): reserve the VA, commit only an initial
          * slice, and let the kernel's GPU page-fault handler extend the region by
          * in.extension pages per fault. The physical footprint then tracks what
          * the GPU actually touches instead of the worst case.
          *
          * Measured against the closed driver with the same spilling shader and
          * the same workload (probe/tools/m407/eden-stress --spill, ioctl hook):
          * closed: one region per command buffer, VA 4096 pages / commit 3 pages
          * ours (before this): VA and commit equal, 113 MB per command buffer
          * so 8 command buffers cost 904 MB here and ~100 KB there. */
         ma.in.flags |= KBASE_BASE_MEM_GROW_ON_GPF;
         ma.in.commit_pages =
            MIN2(ma.in.va_pages, KBASE_GROW_ON_GPF_INITIAL_PAGES);
         ma.in.extension =
            MIN2(ma.in.va_pages - ma.in.commit_pages,
                 KBASE_GROW_ON_GPF_EXTENSION_PAGES);
         if (!ma.in.extension)
            ma.in.extension = ma.in.commit_pages;
      }

      /* The memory model matters for fault triage: this backend always commits as
       * many pages as it reserves, so a GPU fault on a page of a live BO is never
       * "uncommitted pages" -- that would point at the VA/layout instead.  Log the
       * request and the answer so a fault report can be checked against it.
       */
      KBASE_TRACE("kbase: MEM_ALLOC in: va_pages=%" PRIu64 " commit_pages=%" PRIu64
                " extension=%" PRIu64 " flags=0x%08" PRIx64,
                (uint64_t)ma.in.va_pages, (uint64_t)ma.in.commit_pages,
                (uint64_t)ma.in.extension, (uint64_t)ma.in.flags);

      {
         const int rc = ioctl(dev->fd, KBASE_IOCTL_MEM_ALLOC, &ma);

         kbase_alloc_census("MEM_ALLOC", "bo", size, ma.in.flags, ma.out.flags, rc);
         if (rc) {
            mesa_loge("kbase: MEM_ALLOC(%" PRIu64 " bytes) failed: %s", size,
                      strerror(errno));
            return NULL;
         }
      }
      out_gpu_va = ma.out.gpu_va;
      out_flags = ma.out.flags;

   } /* !va_64k */

   struct kbase_kmod_bo *bo = pan_kmod_dev_alloc(dev, sizeof(*bo));
   if (!bo) {
      ioctl(dev->fd, KBASE_IOCTL_MEM_FREE,
            &(struct kbase_ioctl_mem_free){.gpu_addr = out_gpu_va});
      return NULL;
   }

   bo->base.size = aligned_size;
   bo->base.handle = ++kdev->next_bo_handle;
   bo->base.flags = flags;
   bo->base.exclusive_vm = exclusive_vm;
   bo->base.dev = dev;
   p_atomic_set(&bo->base.refcnt, 1);
   bo->cookie = out_gpu_va;
   bo->alloc_flags = out_flags;

   if (aligned_size != size) {
      KBASE_TRACE_D("kbase: BO size %" PRIu64 " rounded up to %" PRIu64
                " (4K pages)", size, aligned_size);
   }
   /* BASE_MEM_CACHED_CPU (0x1000) must never be set on memory the GPU writes
    * and the CPU reads (sync objects) or vice versa (ring buffers): a cached
    * CPU mapping would hide the GPU's writes until an explicit MEM_SYNC, which
    * on this COHERENCY_NONE device would look exactly like "the fence never
    * signals".
    */
   KBASE_TRACE("kbase: bo_alloc size=%" PRIu64 " -> %s=0x%" PRIx64
             " handle=0x%x (fd %d) flags=0x%08" PRIx64 " (CACHED_CPU %s)",
             size, va_64k ? "fixed VA" : "cookie", bo->cookie, bo->base.handle,
             dev->fd, out_flags,
             (out_flags & KBASE_BASE_MEM_CACHED_CPU) ? "SET - BUG" : "clear");

   KBASE_DIAG_BO_ADD(to_kbase_kmod_dev(dev), bo->base.size,
                     bo->base.diag_class);
   return &bo->base;
}

static void
kbase_kmod_bo_release(struct kbase_kmod_bo *kbo)
{
   struct pan_kmod_dev *dev = kbo->base.dev;

   KBASE_DIAG_BO_DEL(to_kbase_kmod_dev(dev), kbo->base.size,
                     kbo->base.diag_class);

   if (kbo->va_map) {
      if (munmap(kbo->va_map, kbo->base.size))
         mesa_loge("kbase: munmap(%p, %" PRIu64 ") failed: %s", kbo->va_map,
                   kbo->base.size, strerror(errno));
   } else {
      struct kbase_ioctl_mem_free mf = {.gpu_addr = kbo->cookie};
      if (ioctl(dev->fd, KBASE_IOCTL_MEM_FREE, &mf))
         mesa_loge("kbase: MEM_FREE(0x%" PRIx64 ") failed: %s", kbo->cookie,
                   strerror(errno));
   }

   KBASE_TRACE("kbase: bo_free cookie=0x%" PRIx64 " size=%" PRIu64
             " va=%p (fd %d, %s)", kbo->cookie, kbo->base.size, kbo->va_map,
             dev->fd, kbo->va_map ? "privately mapped" : "unmapped");
}


static void
kbase_kmod_bo_free(struct pan_kmod_bo *bo)
{
   struct kbase_kmod_bo *kbo = to_kbase_kmod_bo(bo);
   struct pan_kmod_dev *dev = bo->dev;
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);

   kbase_kmod_bo_release(kbo);

   pan_kmod_dev_free(dev, kbo);
}

static struct pan_kmod_bo *
kbase_kmod_bo_import_fd(struct pan_kmod_dev *dev, int fd)
{
   union kbase_ioctl_mem_import mi = {0};
   /* in.phandle is a USER POINTER to the int fd, not the fd itself: the kernel
    * (kbase_mem_import) reads it with a uaccess load and passes the value to
    * dma_buf_get().  Handing it the bare fd makes that load fault, and every
    * failure in that ioctl comes back as the same -ENOMEM (r56: the single
    * error exit at kbase_mem_import+0xa78), so the symptom is an import that
    * "cannot allocate memory" for no visible reason.  Measured both ways with
    * probe/stage137_dmabuf.c: bare fd -> rc=-1/ENOMEM, &fd -> rc=0.
    */
   int import_fd = fd;

   mi.in.flags = kbase_mem_flags(0) | KBASE_BASE_MEM_IMPORT_SHARED;
   mi.in.phandle = (uint64_t)(uintptr_t)&import_fd;
   mi.in.type = KBASE_BASE_MEM_IMPORT_TYPE_UMM;

   if (ioctl(dev->fd, KBASE_IOCTL_MEM_IMPORT, &mi)) {
      mesa_loge("kbase: MEM_IMPORT(fd=%d, flags=0x%08llx) failed: %s", fd,
                (unsigned long long)mi.in.flags, strerror(errno));
      return NULL;
   }

   struct kbase_kmod_bo *bo = pan_kmod_dev_alloc(dev, sizeof(*bo));
   if (!bo) {
      ioctl(dev->fd, KBASE_IOCTL_MEM_FREE,
            &(struct kbase_ioctl_mem_free){.gpu_addr = mi.out.gpu_va});
      return NULL;
   }

   bo->base.size = mi.out.va_pages * KBASE_PAGE_SIZE;
   bo->base.handle = ++to_kbase_kmod_dev(dev)->next_bo_handle;
   /* WB_MMAP because the kernel forces BASE_MEM_CACHED_CPU on an imported
    * dma-buf (measured out.flags 0x580f for a requested 0x080f), so the CPU
    * side really is cached and a hand-off needs KBASE_IOCTL_MEM_SYNC; without
    * this flag pan_kmod_queue_bo_map_sync() would filter every request out. */
   bo->base.flags = PAN_KMOD_BO_FLAG_IMPORTED | PAN_KMOD_BO_FLAG_WB_MMAP;
   bo->base.dev = dev;
   p_atomic_set(&bo->base.refcnt, 1);
   bo->cookie = mi.out.gpu_va;
   bo->alloc_flags = mi.out.flags;
   bo->imported = true;

   /* Imported regions are NEED_MMAP: the value above is an mmap() offset and
    * the first mapping of it is what assigns the GPU VA, so take the
    * backend-private placement mapping now and let kbase_kmod_bo_gpu_va()
    * report the real address to every later caller (vm_bind, bo_mmap, faulter).
    */
   if (kbase_kmod_bo_place(bo)) {
      pan_kmod_dev_free(dev, bo);
      return NULL;
   }

   KBASE_TRACE("kbase: imported fd %d as cookie=0x%" PRIx64 " va=0x%" PRIx64
             " (%" PRIu64 " bytes, out.flags=0x%08llx)", fd, bo->cookie,
             kbase_kmod_bo_gpu_va(bo), bo->base.size,
             (unsigned long long)mi.out.flags);

   KBASE_DIAG_BO_ADD(to_kbase_kmod_dev(dev), bo->base.size,
                     bo->base.diag_class);
   return &bo->base;
}

static struct pan_kmod_bo *
kbase_kmod_bo_import(struct pan_kmod_dev *dev, uint32_t handle, uint64_t size)
{
   /* Only reached through the DRM prime path, which kbase cannot use; the
    * fd-based entry point above is what pan_kmod_bo_import() calls.
    */
   KBASE_STUB(dev, "bo_import(handle)");
   return NULL;
}

static int
kbase_kmod_bo_export(struct pan_kmod_bo *bo, int dmabuf_fd)
{
   /* kbase has MEM_EXPORT (nr=20) but it is not in this stage's ioctl
    * whitelist, and nothing yet exports buffers. */
   KBASE_STUB(bo ? bo->dev : NULL, "bo_export");
   return -1;
}

/* Map a BO for the caller: pan_kmod_bo_mmap()'s contract (as panthor implements
 * it) is one fresh mapping per call, released by the caller with os_munmap(),
 * and the BO's GPU VA must not depend on it.  kbase can honour that by asking
 * for a view of the region *by its GPU VA* -- the region is already placed (the
 * backend-private mapping in vm_bind(MAP) did that), so this mmap() only adds a
 * CPU view and munmap()ing it releases nothing else.  The private mapping is
 * deliberately not returned: a caller munmap() would destroy the VA with it.
 */
static void *
kbase_kmod_bo_mmap(struct pan_kmod_bo *bo, int prot, int flags, void *host_addr)
{
   struct kbase_kmod_bo *kbo = to_kbase_kmod_bo(bo);

   if (kbase_kmod_bo_place(kbo))
      return MAP_FAILED;

   const uint64_t va = kbase_kmod_bo_gpu_va(kbo);
   void *addr = os_mmap(host_addr, bo->size, prot, flags, bo->dev->fd,
                        (off_t)va);
   if (addr == MAP_FAILED) {
      mesa_loge("kbase: view mmap(va=0x%" PRIx64 ", cookie=0x%" PRIx64
                ", size=%" PRIu64 ") failed: %s",
                va, kbo->cookie, bo->size, strerror(errno));
      return MAP_FAILED;
   }

   KBASE_TRACE("kbase: bo_mmap cookie=0x%" PRIx64 " -> view at %p of the region "
             "placed at 0x%" PRIx64 " (fresh, caller-owned)",
             kbo->cookie, addr, va);

   return addr;
}

/* pan_kmod_bo_munmap() has no address argument, so there is nothing for the
 * backend to release: every mapping handed out by bo_mmap() belongs to the
 * caller, and the private one is owned by bo_free().  Nothing in the tree calls
 * this hook today; it is a no-op rather than a stub because a caller that
 * releases a mapping itself (os_munmap(), as panvk's host-copy path does) must
 * stay legal.
 */
static void
kbase_kmod_bo_munmap(struct pan_kmod_bo *bo)
{
   (void)bo;
}

static off_t
kbase_kmod_bo_get_mmap_offset(struct pan_kmod_bo *bo)
{
   /* Only reached if the generic path is used instead of ->bo_mmap(). */
   return (off_t)kbase_kmod_bo_gpu_va(to_kbase_kmod_bo(bo));
}

static int
kbase_kmod_flush_bo_map_syncs(struct pan_kmod_dev *dev)
{
   /* This device is not CPU-coherent, so pan_kmod_flush_bo_map_syncs() does
    * not short-circuit on dev->props.is_io_coherent and a non-empty queue here
    * is possible -- but only for BOs allocated with PAN_KMOD_BO_FLAG_WB_MMAP,
    * which is what pan_kmod_queue_bo_map_sync() filters on and what this
    * backend never asks for (kbase_mem_flags() leaves CACHED_CPU clear, so the
    * CPU mapping of every BO is write-combine and needs no maintenance).  In
    * practice the list is always empty; the loop below is the real MEM_SYNC
    * implementation for the day a WB_MMAP BO shows up.
    */
   util_dynarray_foreach(&dev->pending_bo_syncs.array,
                         struct pan_kmod_deferred_bo_sync, sync) {
      struct kbase_kmod_bo *kbo =
         container_of(sync->bo, struct kbase_kmod_bo, base);

      if (!kbo->va_map) {
         mesa_loge("kbase: MEM_SYNC on a BO without a mapping (cookie 0x%" PRIx64
                   ")", kbo->cookie);
         return -1;
      }

      struct kbase_ioctl_mem_sync ms = {
         /* The kernel resolves the region by GPU VA, which for a placed
          * SAME_VA or imported region is the mapping address, not the
          * MEM_ALLOC/MEM_IMPORT cookie. */
         .handle = kbase_kmod_bo_gpu_va(kbo),
         .user_addr = (uintptr_t)kbo->va_map + sync->start,
         .size = sync->size,
         .type = sync->type == PAN_KMOD_BO_SYNC_CPU_CACHE_FLUSH
                    ? KBASE_BASE_SYNCSET_OP_MSYNC
                    : KBASE_BASE_SYNCSET_OP_CSYNC,
      };

      if (pan_kmod_ioctl(dev->fd, KBASE_IOCTL_MEM_SYNC, &ms)) {
         mesa_loge("kbase: KBASE_IOCTL_MEM_SYNC(0x%" PRIx64 ", %" PRIu64
                   " bytes) failed: %s",
                   kbo->cookie, sync->size, strerror(errno));
         return -1;
      }
   }

   return 0;
}

static bool
kbase_kmod_bo_wait(struct pan_kmod_bo *bo, int64_t timeout_ns,
                   bool for_read_only_access)
{
   /* No GPU work is ever submitted by this backend, so a BO is always ready.
    * Once jobs are submitted this must map onto a kbase job/queue wait.
    */
   return true;
}

static void
kbase_kmod_bo_make_evictable(struct pan_kmod_bo *bo)
{
   /* Eviction needs MEM_FLAGS_CHANGE (nr=6), which is not in this stage's
    * whitelist.  kbase reclaims on its own; leaving this a no-op only costs
    * memory pressure behaviour, not correctness.
    */
}

static bool
kbase_kmod_bo_make_unevictable(struct pan_kmod_bo *bo)
{
   return true;
}

static struct pan_kmod_vm *
kbase_kmod_vm_create(struct pan_kmod_dev *dev, uint32_t flags,
                     uint64_t va_start, uint64_t va_range)
{
   struct pan_kmod_vm *vm = pan_kmod_dev_alloc(dev, sizeof(*vm));
   if (!vm)
      return NULL;

   /* There is no VM object in kbase: the fd is the VM and the kernel picks
    * every GPU VA (= the CPU VA of the mmap).  PAN_KMOD_VM_FLAG_AUTO_VA is
    * therefore mandatory, and callers that wanted to choose their own VAs
    * cannot be served.  Force the flag and say so.
    */
   if (!(flags & PAN_KMOD_VM_FLAG_AUTO_VA)) {
      mesa_logw("kbase: forcing PAN_KMOD_VM_FLAG_AUTO_VA - SAME_VA kbase "
                "assigns GPU VAs itself (caller asked for explicit VAs)");
   }

   pan_kmod_vm_init(vm, dev, 0 /* single implicit VM */,
                    flags | PAN_KMOD_VM_FLAG_AUTO_VA);
   vm->pgsize_bitmap = dev->props.pgsize_bitmap;

   (void)va_start;
   (void)va_range;

   return vm;
}

static void
kbase_kmod_vm_destroy(struct pan_kmod_vm *vm)
{
   /* Nothing to tell the kernel: the regions are released by munmap()/MEM_FREE
    * and the VM dies with the fd.  The BOs must already be gone.
    */
   pan_kmod_vm_cleanup(vm);
   pan_kmod_dev_free(vm->dev, vm);
}

static int
kbase_kmod_vm_bind(struct pan_kmod_vm *vm, enum pan_kmod_vm_op_mode mode,
                   struct pan_kmod_vm_op *ops, uint32_t op_count)
{
   for (uint32_t i = 0; i < op_count; i++) {
      struct pan_kmod_vm_op *op = &ops[i];

      switch (op->type) {
      case PAN_KMOD_VM_OP_TYPE_MAP: {
         struct kbase_kmod_bo *kbo = to_kbase_kmod_bo(op->map.bo);

         if (op->va.start != PAN_KMOD_VM_MAP_AUTO_VA) {
            /* SAME_VA kbase cannot place a BO at a caller-chosen VA.  Failing
             * loudly here is deliberate: silently mapping it somewhere else
             * would hand panvk a VA that does not match what it recorded.
             * This is the first thing submission has to solve (it needs a VA
             * allocator inside the backend, or panvk support for
             * backend-chosen VAs).
             */
            mesa_loge("kbase: vm_bind(MAP) at a caller-chosen VA 0x%" PRIx64
                      " is not supported by SAME_VA kbase (not implemented)",
                      op->va.start);
            return -1;
         }

         if (op->map.bo_offset != 0) {
            mesa_loge("kbase: vm_bind(MAP) with bo_offset=%" PRIi64
                      " is not supported (not implemented)",
                      (int64_t)op->map.bo_offset);
            return -1;
         }

         /* SAME_VA kbase reports a BO's GPU VA as its mmap() address, and the
          * MEM_ALLOC value until then.  For a NO_MMAP (GPU-only) BO that value
          * *is* the live GPU VA -- the region is mapped in the SAME_VA zone and
          * never moves, which is what the ring/submit path relies on.
          *
          * For a mmappable BO, however, the placeholder is only a handle: the
          * kernel moves the region to the user address on the first mmap, so a
          * VA reported before that mmap goes stale the moment the region is
          * (re)mapped.  The backend therefore takes its OWN mapping here -- once
          * per BO, for the BO's lifetime, never handed to a caller -- and
          * reports the address it got (kbase_kmod_bo_gpu_va()).
          */
         if (kbase_kmod_bo_place(kbo))
            return -1;

         /* Unified VA rule (A0 + exec): a SAME_VA region moves to its mmap
          * address, so MEM_ALLOC's value is only a placeholder until then --
          * and for a NO_MMAP region that is never mapped, the placeholder is
          * the live VA.  A non-SAME_VA region (EXEC_VA) keeps MEM_ALLOC's
          * address; its mmap is only a CPU view.
          */
         op->va.start = kbase_kmod_bo_gpu_va(kbo);
         op->va.size = kbo->base.size;
         break;
      }

      case PAN_KMOD_VM_OP_TYPE_UNMAP:
         /* munmap() is the unmap: panvk calls it (or bo_free() does) and
          * kbase tears the region down with the mapping itself.  A no-op
          * here is correct rather than a stub.
          */
         break;

      case PAN_KMOD_VM_OP_TYPE_SYNC_ONLY:
         break;
      }
   }

   (void)mode;
   return 0;
}

static enum pan_kmod_vm_state
kbase_kmod_vm_query_state(struct pan_kmod_vm *vm)
{
   /* kbase reports faults asynchronously (kernel log); there is no UAPI in
    * this stage's whitelist to ask.  Assume usable.
    */
   return PAN_KMOD_VM_USABLE;
}

static uint64_t
kbase_kmod_query_timestamp(const struct pan_kmod_dev *dev)
{
   KBASE_STUB(dev, "query_timestamp");
   return 0;
}

/* Keep the caller's label: it is what turns "handle=0x1f" into "the descriptor
 * pool slab" in a fault or quarantine report.
 */
static void
kbase_kmod_bo_set_label(struct pan_kmod_dev *dev, struct pan_kmod_bo *bo,
                        const char *label)
{
   struct kbase_kmod_bo *kbo = to_kbase_kmod_bo(bo);

   if (!label) {
      kbo->label[0] = '\0';
      return;
   }
   snprintf(kbo->label, sizeof(kbo->label), "%s", label);
   KBASE_TRACE_D("kbase: bo handle=0x%x label '%s'", bo->handle, kbo->label);
}

static const struct drm_panthor_csif_info *
kbase_kmod_dev_query_csif_info(const struct pan_kmod_dev *dev)
{
   struct kbase_kmod_dev *kdev =
      container_of((struct pan_kmod_dev *)dev, struct kbase_kmod_dev, base);

   /* Filled at dev_create from CS_GET_GLB_IFACE; panvk dereferences the
    * result unconditionally, so never return NULL once the query succeeded.
    */
   return kdev->csif_valid ? &kdev->csif : NULL;
}

/* The real latest-flush counter.
 *
 * panthor mmaps the LATEST_FLUSH_ID register page (panthor_kmod.c:288-305,
 * DRM_PANTHOR_USER_FLUSH_ID_MMIO_OFFSET).  kbase has no such mmap, but the
 * kernel exposes the very same register through KBASE_IOCTL_READ_USER_PAGE,
 * whose implementation accepts exactly one offset -- LATEST_FLUSH -- and
 * substitutes POWER_DOWN_LATEST_FLUSH_VALUE (= 1) while the GPU is powered
 * down (mali_kbase_core_linux.c:1776-1796).  LATEST_FLUSH is 0x0000 in the CSF
 * user-page regmap (mali_kbase_gpu_regmap_csf.h:30).
 *
 * This is the value that goes into the FLUSH_CACHE2 prologue's Latest Flush ID
 * operand, so the old stub's constant 0 made every submission claim it had
 * already seen flush 0.
 */
#define KBASE_LATEST_FLUSH_OFFSET 0x0000 /* LATEST_FLUSH, CSF user page */

static uint32_t
kbase_kmod_read_user_page_ioctl(const struct kbase_kmod_dev *kdev)
{
   union kbase_ioctl_read_user_page rup = {
      .in.offset = KBASE_LATEST_FLUSH_OFFSET,
   };

   if (ioctl(kdev->base.fd, KBASE_IOCTL_READ_USER_PAGE, &rup)) {
      mesa_logw("kbase: READ_USER_PAGE(LATEST_FLUSH) failed: %s",
                strerror(errno));
      return 0;
   }

   return rup.out.val_lo;
}

static uint32_t
kbase_kmod_dev_query_flush_id(const struct pan_kmod_dev *dev)
{
   const struct kbase_kmod_dev *kdev = (const struct kbase_kmod_dev *)dev;
   union kbase_ioctl_read_user_page rup = {
      .in.offset = KBASE_LATEST_FLUSH_OFFSET,
   };

   if (ioctl(kdev->base.fd, KBASE_IOCTL_READ_USER_PAGE, &rup)) {
      mesa_logw("kbase: READ_USER_PAGE(LATEST_FLUSH) failed: %s",
                strerror(errno));
      return 0;
   }
   /* the unconditional "LATEST_FLUSH =..." line that used to sit here
    * ran on the default path 7 times per submission and is gone. The value is
    * still taken from this ioctl: step 1a mapped the CSF USER register
    * page (BASEP_MEM_CSF_USER_REG_PAGE_HANDLE, one read-only page, offset 0 ==
    * LATEST_FLUSH) and measured that page and ioctl only agree while the GPU is
    * actively working; with the GPU idle the page returns a constant
    * 0x00009180 while this ioctl returns the documented 1
    * (POWER_DOWN_LATEST_FLUSH_VALUE), so the page read was NOT adopted.
    * Evidence: probe/m2-for-review/-package.tar.gz 04-dumps/step1a-*.
    */
   return rup.out.val_lo;
}


/* --------------------------------------------------------------------------
 * Queue groups and tiler heaps
 *
 * Ownership on kbase is the opposite of panthor: userspace allocates the ring
 * buffer, registers it, binds it to a group and maps the three user-io pages
 * itself.  Everything here is symmetric and released in reverse order.
 * ------------------------------------------------------------------------ */

static struct kbase_kmod_group *
kbase_group_find(struct kbase_kmod_dev *kdev, uint32_t handle)
{
   for (unsigned i = 0; i < KBASE_MAX_GROUPS; i++) {
      if (kdev->groups[i].used && kdev->groups[i].handle == handle)
         return &kdev->groups[i];
   }
   return NULL;
}

static int
kbase_kmod_group_create(struct pan_kmod_dev *dev,
                        const struct pan_kmod_group_create_info *info,
                        uint32_t *group_handle)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   struct kbase_kmod_group *g = NULL;

   /* remember every dev that owns a group -- the exit dump, the
    * wait-path probe and the rescue all walk this list (see its comment). */
   kbase_m206_note_dev(kdev);

   if (info->queue_count == 0 ||
       info->queue_count > PAN_KMOD_MAX_QUEUES_PER_GROUP) {
      mesa_loge("kbase: group_create: bad queue count %u", info->queue_count);
      return -1;
   }

   if (kdev->csif_valid && info->queue_count > kdev->csif.cs_slot_count) {
      mesa_loge("kbase: group_create: %u queues but the firmware exposes %u CS "
                "slots", info->queue_count, kdev->csif.cs_slot_count);
      return -1;
   }

   for (unsigned i = 0; i < KBASE_MAX_GROUPS; i++) {
      if (!kdev->groups[i].used) {
         g = &kdev->groups[i];
         break;
      }
   }

   if (!g) {
      mesa_loge("kbase: out of group slots (max %u)", KBASE_MAX_GROUPS);
      return -1;
   }

   memset(g, 0, sizeof(*g));
   g->used = true;
   g->queue_count = info->queue_count;

   /* 1. ring buffer per queue: MEM_ALLOC -> mmap (SAME_VA) -> REGISTER. */
   for (unsigned i = 0; i < info->queue_count; i++) {
      const uint64_t size = ALIGN_POT(info->queues[i].ringbuf_size,
                                      KBASE_PAGE_SIZE);
      const uint64_t pages = size / KBASE_PAGE_SIZE;

      if (info->queues[i].cs_reg_count &&
          kdev->csif_valid &&
          info->queues[i].cs_reg_count > kdev->csif.cs_reg_count) {
         mesa_loge("kbase: queue %u wants %u CS registers, firmware has %u",
                   i, info->queues[i].cs_reg_count, kdev->csif.cs_reg_count);
         goto err;
      }

      /* The ring buffer is written by the CPU (instruction stream, insert
       * pointer publication) and read by the GPU, on a device that is not
       * CPU-coherent: ask for a GPU-uncached mapping so the firmware never
       * reads a stale cached copy.  The CPU side is write-combine anyway
       * because CACHED_CPU is not set (see kbase_mem_flags()).
       */
      union kbase_ioctl_mem_alloc ma = {0};
      ma.in.va_pages = pages;
      ma.in.commit_pages = pages;
      ma.in.flags = kbase_mem_flags(PAN_KMOD_BO_FLAG_GPU_UNCACHED);

      {
         const int rc = ioctl(dev->fd, KBASE_IOCTL_MEM_ALLOC, &ma);

         kbase_alloc_census("MEM_ALLOC", "queue-ring", size, ma.in.flags,
                            ma.out.flags, rc);
         if (rc) {
            mesa_loge("kbase: group queue %u: MEM_ALLOC(%" PRIu64 ") failed: %s",
                      i, size, strerror(errno));
            goto err;
         }
      }

      /* Applied flags, for the record: BASE_MEM_CACHED_CPU (0x1000) must NOT
       * be set here -- a cached CPU mapping would hide the GPU's writes from
       * us without explicit MEM_SYNC.
       */
      mesa_logi("kbase: queue %u ring buffer MEM_ALLOC applied flags=0x%08" PRIx64
                " (CACHED_CPU %s)",
                i, (uint64_t)ma.out.flags,
                (ma.out.flags & KBASE_BASE_MEM_CACHED_CPU) ? "SET - BUG" : "clear");

      g->queues[i].cookie = ma.out.gpu_va;

      void *host = os_mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
                           dev->fd, (off_t)ma.out.gpu_va);
      if (host == MAP_FAILED) {
         mesa_loge("kbase: group queue %u: mmap(cookie 0x%" PRIx64 ") failed: %s",
                   i, (uint64_t)ma.out.gpu_va, strerror(errno));
         goto err;
      }

      g->queues[i].host = host;
      g->queues[i].va = (uint64_t)(uintptr_t)host;
      g->queues[i].size = size;

      struct kbase_ioctl_cs_queue_register qr = {
         .buffer_gpu_addr = g->queues[i].va,
         .buffer_size = (uint32_t)size,
         .priority = (uint8_t)info->queues[i].priority,
      };

      if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_REGISTER, &qr)) {
         mesa_loge("kbase: group queue %u: CS_QUEUE_REGISTER failed: %s", i,
                   strerror(errno));
         goto err;
      }

      mesa_logi("kbase: queue %u: CS_QUEUE_REGISTER ret=0 (ringbuf 0x%" PRIx64
                ", %" PRIu64 " B)",
                i, g->queues[i].va, size);
   }

   /* 2. the group itself, using the modern 112-byte layout the kernel
    * accepts (the vendor blob still uses the 1_6 one).
    */
   union kbase_ioctl_cs_queue_group_create gc = {0};
   gc.in.tiler_mask = info->tiler_core_mask;
   gc.in.fragment_mask = info->fragment_core_mask;
   gc.in.compute_mask = info->compute_core_mask;
   /* Minimum number of CSs needed to run the group: 1, the value the vendor
    * blob uses and the one probed to work on this kernel.
    */
   gc.in.cs_min = 1;
   gc.in.priority = (uint8_t)info->priority;
   gc.in.tiler_max = (uint8_t)info->max_tiler_cores;
   gc.in.fragment_max = (uint8_t)info->max_fragment_cores;
   gc.in.compute_max = (uint8_t)info->max_compute_cores;
   /* Ask the firmware to report recoverable CS faults.  The kernel then
    * packages them into a base_csf_notification that userspace reads off
    * /dev/mali0 (mali_kbase_csf.c:kbase_csf_queue_group_error is delivered
    * through the event channel, NOT through the queue's output page -- the
    * user output page only carries CS_EXTRACT and CS_ACTIVE).
    */
   gc.in.cs_fault_report_enable = 1;

   /* tell the firmware that this group carries a tiler-OOM exception
    * handler (panvk records one into every tiler job -- panvk_vX_cmd_draw.c
    * setup_tiler_oom_ctx()/calc_tiler_oom_handler_idx(), backed by
    * panvk_per_arch(init_tiler_oom)()). Without this bit the group was created
    * with csi_handlers=0, and then the kernel treats a tiler-heap OOM as
    * unrecoverable: kbase_csf_cs_prepare_pending_oom_tiler_heap_chunk() only
    * takes its "the group allows incremental rendering, trigger it" branch when
    * the flag is set, and otherwise handle_oom_event() fails ->
    * term_queue_group() + report_tiler_oom_error(). That is what killed
    * dEQP-VK.api.command_buffers.record_many_draws_{primary,secondary}_2: the
    * group was terminated while a command buffer was in flight, so the
    * completion cell was never written and panvk either reported
    * VK_ERROR_DEVICE_LOST or waited forever (without the
    * device-lost classification).
    */
   gc.in.csi_handlers = info->csi_handlers;

   /* Full field dump of the 112-byte structure we actually send.  A zero
    * compute_max passes the kernel's max <= popcount(mask) check but leaves the
    * CSG with no compute endpoint, in which case RUN_COMPUTE waits forever with
    * no fault and CS_ACTIVE reads 1 -- level 1 and 2.0 never issued one, so it
    * would have stayed hidden.
    */
   mesa_logi("kbase: GROUP_CREATE(%zu B): tiler_mask=0x%" PRIx64
             " fragment_mask=0x%" PRIx64 " compute_mask=0x%" PRIx64
             " cs_min=%u priority=%u tiler_max=%u fragment_max=%u"
             " compute_max=%u csi_handlers=%u neural_max=%u fault_rep=%u",
             sizeof(gc), (unsigned long)gc.in.tiler_mask,
             (unsigned long)gc.in.fragment_mask,
             (unsigned long)gc.in.compute_mask, gc.in.cs_min,
             gc.in.priority, gc.in.tiler_max,
             gc.in.fragment_max, gc.in.compute_max, gc.in.csi_handlers,
             gc.in.neural_max, gc.in.cs_fault_report_enable);
   mesa_logi("kbase: GROUP_CREATE popcounts: tiler=%u fragment=%u compute=%u",
             (unsigned)__builtin_popcountll(gc.in.tiler_mask),
             (unsigned)__builtin_popcountll(gc.in.fragment_mask),
             (unsigned)__builtin_popcountll(gc.in.compute_mask));

   if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &gc)) {
      mesa_loge("kbase: CS_QUEUE_GROUP_CREATE failed: %s", strerror(errno));
      goto err;
   }

   g->handle = gc.out.group_handle;
   mesa_logi("kbase: CS_QUEUE_GROUP_CREATE ret=0 (%zu-byte layout), handle=%u",
             sizeof(gc), g->handle);

   /* The group's own sync objects: UNCACHED_GPU so the CPU sees the GPU's
    * SYNC_ADD64, and without CACHED_CPU so it never reads a stale value.
    */
   {
      /* 16 bytes of sync object per queue, then a second 16-byte-per-queue
       * block for breadcrumb slots.  Slot i lives at
       * +2048 + i*16, so panvk derives it from the sync VA it already gets:
       * (base + i*16) + 2048 == sync_va + 2048.
       */
      const uint64_t so_size =
         ALIGN_POT((uint64_t)info->queue_count * 16, KBASE_PAGE_SIZE) +
         ALIGN_POT((uint64_t)info->queue_count * 16, KBASE_PAGE_SIZE);
      union kbase_ioctl_mem_alloc so = {0};

      so.in.va_pages = so_size / KBASE_PAGE_SIZE;
      so.in.commit_pages = so.in.va_pages;
      /* GPU-uncached, like the ring buffers above and like panthor's own
       * group->syncobjs (DRM_PANTHOR_VM_BIND_OP_MAP_UNCACHED,
       * panthor_sched.c:3724). The wrapper's tail SYNC_SET64 writes the
       * per-subqueue completion cell into this BO and the CPU polls that cell
       * until it reaches its target, so a cached GPU view of it delays the
       * completion by a whole flush interval.
       *
       * This was briefly NOT the case: commit 1aabf1b1129 (2026-09-18,
       * "B-window matrix -- four tail variants, none of them lands") flipped it
       * to kbase_mem_flags(0) (= GPU-cacheable) to test the hypothesis that the
       * completion object had to be cacheable because Mali atomics complete in
       * L2. It was a temporary experiment -- the commit message says the
       * reference is uncached and that every variant failed -- but the flag
       * change stayed behind, and nothing noticed because the per-round census
       * only compares command-stream bytes (B.31).
       *
       * measured the cost of that leftover: the completion cell
       * became CPU-visible only after some later L2 flush, i.e. 0.45-0.65 ms
       * after the GPU wrote it (Vis, E.34/E.36), and with it the wait loop
       * turned into 299/299 slice timeouts instead of the CSF event wakeups
       * (A arm,). Restoring UNCACHED_GPU drops Vis to the measurement
       * floor and T3->T4 from 1099 us to 109 us (E.36).
       */
      /* + BASE_MEM_CSF_EVENT. The completion cells in this BO are the
       * CQS objects the KCPU export (kbase_kmod_export_sync_file()) waits on,
       * and the kernel can only reach a CQS object through the *permanent
       * kernel mapping* that BASE_MEM_CSF_EVENT asks for -- an ordinary BO is
       * rejected by kbase_phy_alloc_mapping_get() and the CQS command is
       * dropped with a dev_warn (0/5 landed, 6/8 with this flag).
       * Requested flags go from 0x20080F to 0x28080F. measured
       * the consequence of the extra bit: the kernel keeps it but clears
       * UNCACHED_GPU in out.flags (0x20280F -> 0x08280F), and the V1 variant
       * (this flag alone) was 5/5 green in the container smoke set.
       */
      so.in.flags = kbase_mem_flags(PAN_KMOD_BO_FLAG_GPU_UNCACHED) |
                    KBASE_BASE_MEM_CSF_EVENT;

      {
         const int rc = ioctl(dev->fd, KBASE_IOCTL_MEM_ALLOC, &so);

         kbase_alloc_census("MEM_ALLOC", "group-sync", so_size, so.in.flags,
                            so.out.flags, rc);
         if (rc) {
            mesa_loge("kbase: group %u: sync object MEM_ALLOC(%" PRIu64
                      ") failed: %s", g->handle, so_size, strerror(errno));
            goto err;
         }
      }

      g->sync_obj.cookie = so.out.gpu_va;
      g->sync_obj.size = so_size;
      g->sync_obj.host = os_mmap(NULL, so_size, PROT_READ | PROT_WRITE,
                                 MAP_SHARED, dev->fd, (off_t)so.out.gpu_va);
      if (g->sync_obj.host == MAP_FAILED) {
         mesa_loge("kbase: group %u: sync object mmap failed: %s", g->handle,
                   strerror(errno));
         g->sync_obj.host = NULL;
         goto err;
      }
      g->sync_obj.va = (uint64_t)(uintptr_t)g->sync_obj.host;

      memset(g->sync_obj.host, 0, so_size);

      /* the two bits that decide whether the completion cell is visible
       * to the CPU without a flush -- the kernel's answer, not our request (a
       * MEM_ALLOC can clear bits). Default env prints the same line it always
       * did, with two more fields. */
      mesa_logi("kbase: group %u: %u sync objects at 0x%" PRIx64
                " (%" PRIu64 " B, flags=0x%08" PRIx64 " CACHED_CPU %s"
                " UNCACHED_GPU %s)",
                g->handle, info->queue_count, g->sync_obj.va, so_size,
                (uint64_t)so.out.flags,
                (so.out.flags & KBASE_BASE_MEM_CACHED_CPU) ? "SET - BUG" : "clear",
                (so.out.flags & KBASE_BASE_MEM_UNCACHED_GPU) ? "SET" : "clear");
   }

   /* 3. bind every queue and map its user-io pages. */
   for (unsigned i = 0; i < info->queue_count; i++) {
      union kbase_ioctl_cs_queue_bind qb = {0};
      qb.in.buffer_gpu_addr = g->queues[i].va;
      qb.in.group_handle = (uint8_t)g->handle;
      qb.in.csi_index = (uint8_t)i;

      if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_BIND, &qb)) {
         mesa_loge("kbase: group %u queue %u: CS_QUEUE_BIND failed: %s",
                   g->handle, i, strerror(errno));
         goto err;
      }

      mesa_logi("kbase: queue %u: CS_QUEUE_BIND ret=0 (group %u, csi %u, "
                "mmap_handle 0x%" PRIx64 ")",
                i, g->handle, i, (uint64_t)qb.out.mmap_handle);

      void *user_io =
         os_mmap(NULL, KBASE_QUEUE_USER_IO_PAGES * KBASE_PAGE_SIZE,
                 PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd,
                 (off_t)qb.out.mmap_handle);
      if (user_io == MAP_FAILED) {
         mesa_loge("kbase: group %u queue %u: mmap(user io, handle 0x%" PRIx64
                   ") failed: %s", g->handle, i, (uint64_t)qb.out.mmap_handle,
                   strerror(errno));
         goto err;
      }

      g->queues[i].user_io = user_io;
      g->queues[i].user_io_blk = (uint32_t)i * 16;

      /* The three pages are doorbell / input / output, in that order
       * (kbase_csf_user_io_pages_vm_fault()).
       */
      mesa_logi("kbase: queue %u: user-io mmap ret=%p (%u pages, "
                "doorbell/input/output)",
                i, user_io, KBASE_QUEUE_USER_IO_PAGES);

   }

   *group_handle = g->handle;

   mesa_logi("kbase: group %u created: %u queues, ringbuf %u B each, "
             "masks compute=0x%" PRIx64 " fragment=0x%" PRIx64 " tiler=0x%" PRIx64,
             g->handle, g->queue_count, info->queues[0].ringbuf_size,
             info->compute_core_mask, info->fragment_core_mask,
             info->tiler_core_mask);

   return 0;

err:
   /* Reverse order, everything created so far. */
   for (unsigned i = info->queue_count; i-- > 0;) {
      if (g->queues[i].user_io) {
         munmap(g->queues[i].user_io,
                KBASE_QUEUE_USER_IO_PAGES * KBASE_PAGE_SIZE);
         g->queues[i].user_io = NULL;
      }
      if (g->queues[i].va) {
         struct kbase_ioctl_cs_queue_terminate qt = {
            .buffer_gpu_addr = g->queues[i].va,
         };
         ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_TERMINATE, &qt);
      }
      if (g->queues[i].host) {
         munmap(g->queues[i].host,
                ALIGN_POT(info->queues[i].ringbuf_size, KBASE_PAGE_SIZE));
         g->queues[i].host = NULL;
      }
   }
   memset(g, 0, sizeof(*g));
   return -1;
}

static void
kbase_kmod_group_destroy(struct pan_kmod_dev *dev, uint32_t group_handle)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   struct kbase_kmod_group *g = kbase_group_find(kdev, group_handle);

   if (!g) {
      mesa_loge("kbase: group_destroy: unknown group handle %u", group_handle);
      return;
   }

   /* Reverse order: user-io pages, queues, then the group. */
   for (unsigned i = g->queue_count; i-- > 0;) {
      if (g->queues[i].user_io) {
         if (munmap(g->queues[i].user_io,
                    KBASE_QUEUE_USER_IO_PAGES * KBASE_PAGE_SIZE))
            mesa_loge("kbase: group %u queue %u: munmap(user io) failed: %s",
                      group_handle, i, strerror(errno));
         g->queues[i].user_io = NULL;
      }
   }

   for (unsigned i = g->queue_count; i-- > 0;) {
      struct kbase_ioctl_cs_queue_terminate qt = {
         .buffer_gpu_addr = g->queues[i].va,
      };

      if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_TERMINATE, &qt))
         mesa_loge("kbase: group %u queue %u: CS_QUEUE_TERMINATE failed: %s",
                   group_handle, i, strerror(errno));
   }

   struct kbase_ioctl_cs_queue_group_term gt = {
      .group_handle = (uint8_t)group_handle,
   };

   if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt))
      mesa_loge("kbase: CS_QUEUE_GROUP_TERMINATE(%u) failed: %s", group_handle,
                strerror(errno));

   /* The SAME_VA mapping owns each ring buffer region: munmap releases it. */
   for (unsigned i = g->queue_count; i-- > 0;) {
      if (g->queues[i].host) {
         munmap(g->queues[i].host, g->queues[i].size);
         g->queues[i].host = NULL;
      }
   }

   if (g->sync_obj.host) {
      if (munmap(g->sync_obj.host, g->sync_obj.size))
         mesa_loge("kbase: group %u: munmap(sync objects) failed: %s",
                   group_handle, strerror(errno));
      g->sync_obj.host = NULL;
   }

   mesa_logi("kbase: group %u destroyed (%u queues)", group_handle,
             g->queue_count);

   memset(g, 0, sizeof(*g));
}

/* W94: pad every published ring segment to a 64-byte boundary.
 *
 * The CS instruction prefetcher fetches whole 64-byte cachelines.  If a segment
 * does not end on a cacheline boundary, the prefetcher fetches the line that
 * contains its last bytes *and the bytes after it in the ring* -- which belong
 * to the next submission and have not been written yet.  Once that submission is
 * published the CS resumes from the already-prefetched line, so its first real
 * instructions are replaced by the stale bytes that were there before.
 *
 * panthor's kernel does exactly this padding: prepare_job_instrs() rounds every
 * job stream up to a cacheline ("NEED to be cacheline aligned to please the
 * prefetcher"), the ring space check in copy_instrs_to_ringbuf() counts the
 * padded size, and instruction addresses handed to the CS are cacheline
 * aligned.
 */
#define KBASE_W94_CACHELINE 64

/* Bytes to publish for a stream of `stream_size` bytes: the stream plus zero
 * padding up to the next 64-byte boundary.
 */
static uint32_t
kbase_w94_publish_size(uint32_t stream_size)
{
   return (stream_size + (KBASE_W94_CACHELINE - 1)) &
          ~(uint32_t)(KBASE_W94_CACHELINE - 1);
}

/* Place a queue's initialisation stream at the start of its ring buffer
 * without publishing CS_INSERT.  The stream is "written but not published",
 * exactly like a submission waiting at the KICK gate, so the first real
 * submission publishes init + CALL in one step.
 */
static int
kbase_kmod_group_queue_preload(struct pan_kmod_dev *dev, uint32_t group_handle,
                               uint32_t queue_index, uint64_t stream_addr,
                               uint32_t stream_size)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   struct kbase_kmod_group *g = kbase_group_find(kdev, group_handle);
   struct kbase_kmod_queue *q;

   if (!g) {
      mesa_loge("kbase: queue_preload: unknown group handle %u", group_handle);
      return -1;
   }

   if (queue_index >= g->queue_count) {
      mesa_loge("kbase: queue_preload: queue index %u out of range (%u)",
                queue_index, g->queue_count);
      return -1;
   }

   q = &g->queues[queue_index];

   if (!q->host) {
      mesa_loge("kbase: queue_preload: queue %u is not bound", queue_index);
      return -1;
   }

   if (q->insert != 0) {
      mesa_loge("kbase: queue_preload: queue %u already has %" PRIu64
                " bytes in its ring buffer", queue_index, q->insert);
      return -1;
   }

   if (stream_size > q->size) {
      mesa_loge("kbase: queue_preload: %u bytes do not fit the %" PRIu64
                " byte ring buffer of queue %u", stream_size, q->size,
                queue_index);
      return -1;
   }

   /* W94: the preloaded init stream is published exactly like a submission
    * (the first real submission publishes init + CALL in one step), so it has
    * to end on a cacheline boundary too.
    */
   const uint32_t publish_size = kbase_w94_publish_size(stream_size);

   if (publish_size > q->size) {
      mesa_loge("kbase: queue_preload: %u padded bytes do not fit the %" PRIu64
                " byte ring buffer of queue %u", publish_size, q->size,
                queue_index);
      return -1;
   }

   memset(q->host, 0, publish_size);
   memcpy(q->host, (const void *)(uintptr_t)stream_addr, stream_size);
   kbase_dsb_sy();

   /* Written, deliberately NOT published: CS_INSERT stays where it is until the
    * first submission passes the KICK gate.
    */
   q->insert = publish_size;

   mesa_logi("kbase: queue %u: init stream preloaded at ring offset 0..%u "
            "(%u B from 0x%" PRIx64 ", published %u B, %u B padding), "
            "CS_INSERT left at 0",
            queue_index, publish_size - 1, stream_size, stream_addr,
            publish_size, publish_size - stream_size);

   return 0;
}

static void kbase_kmod_drain_notifications(struct kbase_kmod_dev *kdev);

static int
kbase_kmod_group_queue_sync(struct pan_kmod_dev *dev, uint32_t group_handle,
                            uint32_t queue_index, uint64_t *gpu_va,
                            void **host_addr)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   struct kbase_kmod_group *g = kbase_group_find(kdev, group_handle);

   if (!g || !g->sync_obj.host || queue_index >= g->queue_count) {
      mesa_loge("kbase: group_queue_sync: bad group %u / queue %u", group_handle,
                queue_index);
      return -1;
   }

   *gpu_va = g->sync_obj.va + queue_index * 16;
   *host_addr = (uint8_t *)g->sync_obj.host + queue_index * 16;
   return 0;
}

/* W133: 一条队列的 CS_EXTRACT / CS_INSERT 宿主地址（给 panvk 的观察仪器采样用）。 */
int
pan_kmod_kbase_group_queue_user_io_regs(struct pan_kmod_dev *dev,
                                        uint32_t group_handle,
                                        uint32_t queue_index,
                                        const volatile uint64_t **extract,
                                        const volatile uint64_t **insert)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   struct kbase_kmod_group *g = kbase_group_find(kdev, group_handle);
   struct kbase_kmod_queue *q;

   if (!g || queue_index >= g->queue_count)
      return -1;

   q = &g->queues[queue_index];
   if (!q->user_io)
      return -1;

   if (extract)
      *extract = (const volatile uint64_t *)((const uint8_t *)q->user_io +
                  KBASE_USER_IO_OUTPUT_OFFSET + q->user_io_blk + CS_EXTRACT_LO);
   if (insert)
      *insert = (const volatile uint64_t *)((const uint8_t *)q->user_io +
                 KBASE_USER_IO_INPUT_OFFSET + q->user_io_blk + CS_INSERT_LO);
   return 0;
}

/* --- CS submission -------------------------------------------------------
 *
 * Layering: the *caller* (panvk) encodes the command stream -- including the
 * CALL that starts the real chunk, which panthor's kernel would have written
 * for it -- into a mapped BO and passes it as stream_addr/stream_size.  This
 * backend's job is the transport:
 *
 * memcpy the stream into the ring buffer at the current insert offset,
 * publish CS_INSERT in the queue's *input* page, and (only if both KICK
 * switches are on) ask the kernel to (re)start the stream with
 * KBASE_IOCTL_CS_QUEUE_KICK.
 *
 * The kernel then copies CS_INSERT out of the user page
 * (mali_kbase_csf_scheduler.c) and rings the doorbell -- the UMD never touches
 * the doorbell page.
 *
 * KICK is behind two switches, both off by default: the compile-time
 * KBASE_ALLOW_CS_QUEUE_KICK and the PANVK_KBASE_ALLOW_KICK environment
 * variable.  With either off the flush still runs to completion (ring buffer
 * written, insert published) and then returns without kicking, which is what
 * the job path verifies.
 */

/* How long to wait for the GPU to advance CS_EXTRACT before declaring the ring
 * buffer full (design: poll the output page, then fail).
 */
#define KBASE_RING_FULL_TIMEOUT_NS (2ull * 1000 * 1000 * 1000)


static uint64_t kbase_user_io_read64(const void *user_io, uint64_t page_offset,
                                    uint64_t reg_offset);
static uint32_t kbase_user_io_read32(const void *user_io, uint64_t page_offset,
                                    uint64_t reg_offset);

static bool
kbase_allow_kick(void)
{
   /* there is one behaviour and this is it -- the UMD asks the kernel to
    * (re)start the stream with KBASE_IOCTL_CS_QUEUE_KICK. The compile-time
    * KBASE_ALLOW_CS_QUEUE_KICK gate and the runtime PANVK_KBASE_ALLOW_KICK
    * environment variable that used to select this were deleted; the shipped
    * driver has always run with the kick enabled (facts B.89).
    */
   return true;
}

/* CPU->GPU direction of the event channel: tell the firmware to look at the
 * SYNC_WAIT64s again.  No arguments, no state.
 */
static int
kbase_kmod_cs_event_signal(struct pan_kmod_dev *dev)
{
   if (pan_kmod_ioctl(dev->fd, KBASE_IOCTL_CS_EVENT_SIGNAL, NULL)) {
      mesa_loge("kbase: KBASE_IOCTL_CS_EVENT_SIGNAL failed: %s", strerror(errno));
      return -1;
   }

   return 0;
}

static uint64_t
kbase_ring_extract(const void *user_io, uint32_t blk)
{
   return kbase_user_io_read64(user_io, KBASE_USER_IO_OUTPUT_OFFSET + blk,
                               CS_EXTRACT_LO);
}

static void
kbase_ring_publish_insert(struct kbase_kmod_queue *q, uint64_t insert)
{
   /* Aligned 64-bit store: a single-copy atomic write on aarch64 even for
    * write-combine memory, so the kernel never observes a torn CS_INSERT.
    * Splitting it into two 32-bit halves would be harmless while the group is
    * off-slot, but kbase reads CS_INSERT periodically to make scheduling
    * decisions once it is resident.
    */
   volatile uint64_t *p =
      (volatile uint64_t *)((uint8_t *)q->user_io + KBASE_USER_IO_INPUT_OFFSET +
                            q->user_io_blk + CS_INSERT_LO);

   assert(((uintptr_t)p & 7) == 0);

   kbase_dsb_sy();
   *p = insert;
   kbase_dsb_sy();
}


/* W165: fatal-error propagation.  The notification decode has always recorded
 * a group error in kdev->csf_event, but no wait loop ever looked at it: with an
 * infinite caller timeout the GPU could stop on a fault and the waiter would
 * poll its completion cell forever.  These accessors let the wait loops see it
 * (pure CPU reads) and let whoever propagates it report the delay.
 */
static uint64_t g_w165_fault_t;

bool
pan_kmod_kbase_csf_fault_seen(struct pan_kmod_dev *dev)
{
   return to_kbase_kmod_dev(dev)->csf_event.error;
}

uint64_t
pan_kmod_kbase_csf_fault_time(struct pan_kmod_dev *dev)
{
   (void)dev;
   return g_w165_fault_t;
}

uint32_t
pan_kmod_kbase_csf_fault_status(struct pan_kmod_dev *dev)
{
   return to_kbase_kmod_dev(dev)->csf_event.error_info.status;
}

void
pan_kmod_kbase_csf_fault_info(struct pan_kmod_dev *dev, uint32_t *type,
                              uint32_t *queue, uint32_t *status,
                              uint64_t *sideband)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);

   if (type) *type = kdev->csf_event.error_info.type;
   if (queue) *queue = kdev->csf_event.error_info.queue_index;
   if (status) *status = kdev->csf_event.error_info.status;
   if (sideband) *sideband = kdev->csf_event.error_info.sideband;
}

/* W165 step 3: does `va` fall inside a live BO, and is its content readable
 * from here?  Only a placed (SAME_VA) region has GPU VA == CPU address, so a
 * host pointer is returned only for those.  Pure CPU: walks the handle table
 * the backend already keeps; no ioctl, no mapping.
 */
bool
pan_kmod_kbase_w165_probe_va(struct pan_kmod_dev *dev, uint64_t va,
                             uint64_t *bo_base, uint64_t *bo_size,
                             const char **label, const void **host8)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);

   if (bo_base) *bo_base = 0;
   if (bo_size) *bo_size = 0;
   if (label) *label = "";
   if (host8) *host8 = NULL;

   for (uint32_t h = 1; h <= kdev->next_bo_handle; h++) {
      struct pan_kmod_bo **slot =
         util_sparse_array_get(&dev->handle_to_bo.array, h);

      if (!slot || !*slot)
         continue;

      struct pan_kmod_bo *bo = *slot;
      struct kbase_kmod_bo *kbo = to_kbase_kmod_bo(bo);
      const uint64_t base = kbase_kmod_bo_gpu_va(kbo);

      if (va < base || va >= base + bo->size)
         continue;

      if (bo_base) *bo_base = base;
      if (bo_size) *bo_size = bo->size;
      if (label) *label = kbo->label;
      /* The content is readable exactly when the placement made the GPU VA the
       * CPU address (SAME_VA). */
      if (host8 && kbo->va_map && base == (uint64_t)(uintptr_t)kbo->va_map)
         *host8 = (const uint8_t *)kbo->va_map + (va - base);
      return true;
   }
   return false;
}

int
pan_kmod_kbase_cqs_wait_operation(struct pan_kmod_dev *dev, uint64_t obj_addr,
                                  uint64_t target)
{
   if (!dev)
      return -1;

   (void)obj_addr;
   (void)target;
   return 0;
}

/* Wait (bounded) for CS_EXTRACT to reach `target`, i.e. for the ring to drain.
 */
static bool
kbase_ring_wait_drain(struct kbase_kmod_queue *q, uint64_t target)
{
   const uint64_t deadline = os_time_get_nano() + KBASE_RING_FULL_TIMEOUT_NS;

   while (kbase_ring_extract(q->user_io, q->user_io_blk) < target) {
      if (os_time_get_nano() >= deadline) {
         mesa_loge("kbase: ring buffer full: CS_EXTRACT=%" PRIu64
                   " has not reached %" PRIu64 " after %" PRIu64 " ns"
                   " (CS_EXTRACT_INIT=%" PRIu64 " CS_INSERT=%" PRIu64
                   " mirror=%" PRIu64 ")",
                   kbase_ring_extract(q->user_io, q->user_io_blk), target,
                   (uint64_t)KBASE_RING_FULL_TIMEOUT_NS,
                   kbase_user_io_read64(q->user_io,
                      KBASE_USER_IO_INPUT_OFFSET + q->user_io_blk,
                      CS_EXTRACT_INIT_LO),
                   kbase_user_io_read64(q->user_io,
                      KBASE_USER_IO_INPUT_OFFSET + q->user_io_blk, CS_INSERT_LO),
                   q->insert);
         return false;
      }
      sched_yield();
   }

   return true;
}

/* step 2: PANVK_KBASE_DOORBELL=1 selects the HYBRID policy. It is built
 * on the KICK_ONE default and replaces the steady-state decision:
 *
 * busy if ANY queue of the group still has work in flight -- CS_EXTRACT
 * behind the CS_INSERT published before this submission, or a
 * subqueue's published completion target above the completed cell --
 * then all CS_INSERTs are published, a release barrier is executed and
 * the group's user-space doorbell is written instead of issuing KICK.
 * idle otherwise the KICK_ONE steady state runs (one KICK for the first
 * stream-bearing queue).
 *
 * The warm-up phase is the KICK_ONE one (every stream-bearing queue is kicked
 * until each of them has been kicked once), so every CSI is programmed before
 * the hybrid decision can send it down the doorbell path.
 *
 * Because a doorbell ring is not a scheduling request the kernel must honour,
 * pan_kmod_kbase_doorbell_rescue() adds one KICK while someone waits, but only
 * for a GROUP-LEVEL stall: at least one queue behind and T (default 2 ms,
 * PANVK_KBASE_RESCUE_MS) since the group last made any progress at all. Default
 * off; independent of PANVK_KBASE_KICK_ONE and of the KICK_DOORBELL arm.
 *
 * mode 3 is the round's intended default (PANVK_KBASE_DOORBELL=3; the
 * default is flipped only after the step-1b re-check-insurance arm passes).
 * 
 * falsified the two unconditional-doorbell arms (mode 1: shading i3 -17.1%,
 * shading i1 +22.7%, heavy i1 +6.1%, heavy i3 +3.7%; mode 2 measured the same
 * way) and then showed that gating the ring on "group busy before the
 * publish" gives the two inflight=3 cells the doorbell's ioctl saving while the
 * two inflight=1 cells keep A's call sequence exactly (mode 3: 0.0816 and
 * 0.1436 ioctls/submission in the inflight=3 cells, 1.0115/1.0118 in the
 * inflight=1 cells, 1 doorbell write per 8160 submissions there). The env still
 * selects every arm explicitly: PANVK_KBASE_DOORBELL=0 restores the plain
 * KICK_ONE policy (no doorbell at all), 1 keeps the group-level hybrid
 * (+ rescue), 2 keeps the submit-path CS_ACTIVE protocol.
 */
static int
kbase_doorbell_mode(void)
{
   /* mode 3 is the only behaviour (it is the round's intended default
    * and the shipped one); PANVK_KBASE_DOORBELL is deleted. Modes 0/1/2 were
    * the falsification arms.
    */
   return 3;
}

/* mode 2 = the closed driver's shape: decide inside the submission from
 * the first stream-bearing queue's output-page CS_ACTIVE. Publish everything
 * first (release semantics), then
 * CS_ACTIVE bit0 == 1 -> dmb, write u32 1 to the group doorbell page, dmb,
 * re-read CS_ACTIVE: still 1 -> the submission ends
 * with ZERO ioctl; 0 -> KICK_ONE;
 * CS_ACTIVE bit0 == 0 -> KICK_ONE directly.
 * There is no wait-path rescue in this mode (the closed driver has none either:
 * its only KICK call site is inside the submit path).
 */

/* mode 3 = mode 2 plus the "is the GPU actually executing?" gate from
 * numbers. showed that the user doorbell is only immediate while
 * the GPU is running:
 *
 * - the doorbell write goes to DOORBELL_MIRROR; while the group is off-slot
 * (GPU idle) that raises gpu_no_longer_idle in the kernel and the work is
 * picked up at the next scheduler tick (CSF_SCHEDULER_TIME_TICK_MS, 100 ms)
 * instead of by the KICK's kernel-thread path -- hence the wall-clock
 * regressions at inflight=1 and on heavy i3, i.e. whenever a submission
 * arrives with nothing left in flight;
 * - CS_ACTIVE only says "this group is on a CSG slot", not "the GPU is
 * executing" (the firmware keeps it set in the window between the job
 * finishing and the group being swapped out), so mode 2 rang the doorbell
 * into an idle GPU far too often.
 *
 * Mode 3 therefore tests the group's busyness BEFORE the CS_INSERT publish
 * (kbase_group_busy(), the same read the hybrid used: CS_EXTRACT<CS_INSERT
 * against the pre-submission q->insert, or published_target>completed) and only
 * then decides:
 *
 * busy -> read the first stream-bearing queue's CS_ACTIVE:
 * bit0 == 1 -> dmb, doorbell, dmb, re-read: still 1 -> zero ioctl;
 * now 0 -> KICK_ONE;
 * bit0 == 0 -> KICK_ONE;
 * idle -> KICK_ONE directly (the KICK is the faster path when the GPU has
 * nothing to do: the user doorbell would just poke the idle
 * hysteresis / scheduler tick).
 *
 * Warm-up is still "kick every stream-bearing queue once", there is no
 * wait-path rescue, and the command stream is untouched.
 */

/* the per-queue completion cell of a group. kbase_kmod_group_queue_sync()
 * hands panvk one 16-byte slot per queue (8 bytes used by the u64 cell), and the
 * wrapper's tail SETs it to the absolute per-subqueue seqno.
 */
#define KBASE_GROUP_SYNC_STRIDE 16

static uint64_t
kbase_group_sync_read(const struct kbase_kmod_group *g, unsigned q)
{
   uint64_t v = 0;

   if (!g->sync_obj.host)
      return 0;

   memcpy(&v, (const uint8_t *)g->sync_obj.host + q * KBASE_GROUP_SYNC_STRIDE,
          sizeof(v));
   return v;
}

/* ---------------------------------------------------------------------------
 * KCPU sync_file export -- implementation.
 * ------------------------------------------------------------------------- */

/* One command per ioctl: r56 rejects nr_commands > 1 with EINVAL. */
static int
kbase_export_enqueue(struct kbase_kmod_dev *kdev,
                     const struct base_kcpu_command *cmd, const char *what)
{
   struct kbase_ioctl_kcpu_queue_enqueue eq = { 0 };

   eq.addr = (uint64_t)(uintptr_t)cmd;
   eq.nr_commands = 1;
   eq.id = kdev->export_st.kcpu_id;

   if (pan_kmod_ioctl(kdev->base.fd, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &eq)) {
      const int err = errno;

      /* A full KCPU ring (depth 256) comes back as EBUSY: report it, do not
       * spin. */
      mesa_loge("kbase: export: KCPU enqueue (%s) failed: %s", what,
                strerror(err));
      return -err;
   }
   return 0;
}

/* Create this device's KCPU queue and fence stream on first use.
 * Called with export_st.lock held. */
static int
kbase_export_ensure(struct kbase_kmod_dev *kdev)
{
   struct kbase_export_state *st = &kdev->export_st;
   struct kbase_ioctl_kcpu_queue_new nq = { 0 };
   struct kbase_ioctl_stream_create sc = { 0 };
   int stream_fd;

   if (st->created)
      return 0;

   if (pan_kmod_ioctl(kdev->base.fd, KBASE_IOCTL_KCPU_QUEUE_CREATE, &nq)) {
      const int err = errno;

      mesa_loge("kbase: export: KCPU_QUEUE_CREATE failed: %s", strerror(err));
      return -err;
   }

   snprintf(sc.name, sizeof(sc.name), "panvk-kbase-export");
   stream_fd = pan_kmod_ioctl(kdev->base.fd, KBASE_IOCTL_STREAM_CREATE, &sc);
   if (stream_fd < 0) {
      const int err = errno;
      struct kbase_ioctl_kcpu_queue_delete dq = { 0 };

      dq.id = nq.id;
      pan_kmod_ioctl(kdev->base.fd, KBASE_IOCTL_KCPU_QUEUE_DELETE, &dq);
      mesa_loge("kbase: export: STREAM_CREATE failed: %s", strerror(err));
      return -err;
   }

   st->kcpu_id = nq.id;
   st->stream_fd = stream_fd;
   st->created = true;
   mesa_logi("kbase: export: KCPU queue %u + stream fd %d ready ()",
             (unsigned)nq.id, stream_fd);
   return 0;
}

/* export a sync_file fd that becomes readable when the u64 at `gpu_va`
 * reaches `value`. Returns 0 and the fd on success, a negative errno
 * otherwise; every error path (including EBUSY) is reported, none is retried
 * here. The caller owns the fd. */
int
kbase_kmod_export_sync_file(struct pan_kmod_dev *dev, uint64_t gpu_va,
                            uint64_t value, int *out_fd)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   struct kbase_export_state *st = &kdev->export_st;
   struct base_cqs_wait_operation_info wop = { 0 };
   struct base_kcpu_command cmd = { 0 };
   struct kbase_export_fence_cmd fsig = { 0 };
   int ret;

   if (!out_fd)
      return -EINVAL;
   *out_fd = -1;

   pthread_mutex_lock(&st->lock);

   ret = kbase_export_ensure(kdev);
   if (ret)
      goto out;

   /* "cell >= value": the r56 UAPI carries LE and GT only, so GE is
    * GT(value - 1) on the u64 cell (a submission completion counter is >= 1,
    * but keep value == 0 well defined as "always true"). */
   wop.addr = gpu_va;
   wop.val = value ? value - 1 : UINT64_MAX;
   wop.operation = value ? BASEP_CQS_WAIT_OPERATION_GT
                         : BASEP_CQS_WAIT_OPERATION_LE;
   wop.data_type = BASEP_CQS_DATA_TYPE_U64;
   cmd.type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT_OPERATION;
   cmd.info.cqs_wait_operation.objs = (uint64_t)(uintptr_t)&wop;
   cmd.info.cqs_wait_operation.nr_objs = 1;
   ret = kbase_export_enqueue(kdev, &cmd, "cqs_wait_operation");
   if (ret)
      goto out;

   /* Second command on the same queue: ordered, so it can only run once the
    * wait above is satisfied. */
   fsig.fd = (uint32_t)st->stream_fd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.type = BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL;
   cmd.info.fence.fence = (uint64_t)(uintptr_t)&fsig;
   ret = kbase_export_enqueue(kdev, &cmd, "fence_signal");
   if (ret)
      goto out;

   if ((int)fsig.fd <= 0) {
      mesa_loge("kbase: export: FENCE_SIGNAL wrote no fd back (%d)",
                (int)fsig.fd);
      ret = -EIO;
      goto out;
   }

   *out_fd = (int)fsig.fd;
   ret = 0;
out:
   pthread_mutex_unlock(&st->lock);
   return ret;
}

/* ---------------------------------------------------------------------------
 * the CSF_EVENT cell pool for native timeline semaphores.
 *
 * A native timeline semaphore is one 64-bit cell: the GPU signals it with
 * SYNC_SET64 and waits on it with SYNC_WAIT64, the CPU signals it by writing
 * the cell and calling CS_EVENT_SIGNAL, and the CPU waits on it by reading it.
 * The cell must live in BASE_MEM_CSF_EVENT memory for the KCPU sync_file
 * export (kbase_kmod_export_sync_file()) to be able to wait on it — an ordinary BO is rejected by kbase_phy_alloc_mapping_get() and the CQS
 * command is dropped with a dev_warn).
 *
 * Cells are handed out from one page-sized BO with a 16 B stride, so creating
 * a timeline semaphore costs no ioctl after the first one and the allocation
 * census sees exactly one extra "timeline-cell" line per device.
 * ------------------------------------------------------------------------- */
int
kbase_kmod_cell_alloc(struct pan_kmod_dev *dev, uint64_t *out_va,
                      const volatile uint64_t **out_host, unsigned *out_slot)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   unsigned slot = KBASE_CELL_POOL_CELLS;

   if (out_va)
      *out_va = 0;
   if (out_host)
      *out_host = NULL;
   if (out_slot)
      *out_slot = 0;

   pthread_mutex_lock(&kdev->cell_pool.lock);

   if (!kdev->cell_pool.host) {
      const uint64_t size = (uint64_t)KBASE_CELL_POOL_CELLS * KBASE_CELL_BYTES;
      union kbase_ioctl_mem_alloc ma = { 0 };
      void *host;

      ma.in.va_pages = size / KBASE_PAGE_SIZE;
      ma.in.commit_pages = ma.in.va_pages;
      /* CSF_EVENT is REQUIRED, and the "GPU-cacheable cell" theory
       * was wrong. The CSF scheduler does not poll a SYNC_WAIT64 by itself once
       * the group is off-slot: `evaluate_sync_update()` (r56 disassembly,
       * vdlkm/lib/modules/mali_kbase.ko @0x5530c) reads the sync object through
       * `kbase_phy_alloc_mapping_get()` -- the *permanent kernel mapping* that
       * only BASE_MEM_CSF_EVENT provides -- and returns "condition not
       * satisfied" when that mapping is NULL (0x55368 `bl
       * kbase_phy_alloc_mapping_get`, 0x5536c `cbz x0, 0x5544c` = return 0).
       * Without it a descheduled group is never resumed: short sequences pass,
       * long ones lose the wakeup and hang or report DEVICE_LOST.
       *
       * UNCACHED_GPU is still requested; the kernel clears it again (
       * req 0x28080f -> ret 0x08280f) and that is harmless, because the cell's
       * CPU mapping is not cached to begin with -- kbases's kbase_mem_flags()
       * never sets CACHED_CPU, so a CPU write needs no cache maintenance, and
       * the KBASE_IOCTL_MEM_SYNC that tried (and that always answered
       * EINVAL) was a false lead. See report ①.
       */
      ma.in.flags = kbase_mem_flags(PAN_KMOD_BO_FLAG_GPU_UNCACHED) |
                    KBASE_BASE_MEM_CSF_EVENT;

      if (pan_kmod_ioctl(dev->fd, KBASE_IOCTL_MEM_ALLOC, &ma)) {
         mesa_loge("kbase: timeline cell pool: MEM_ALLOC(%" PRIu64
                   ") failed: %s", size, strerror(errno));
         kbase_alloc_census("MEM_ALLOC", "timeline-cell", size, ma.in.flags,
                            ma.out.flags, errno);
         goto out;
      }
      kbase_alloc_census("MEM_ALLOC", "timeline-cell", size, ma.in.flags,
                         ma.out.flags, 0);

      host = os_mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd,
                     (off_t)ma.out.gpu_va);
      if (host == MAP_FAILED) {
         mesa_loge("kbase: timeline cell pool: mmap failed: %s",
                   strerror(errno));
         goto out;
      }

      memset(host, 0, size);
      kdev->cell_pool.va = ma.out.gpu_va;
      kdev->cell_pool.host = host;
      kdev->cell_pool.size = size;
   }

   for (unsigned i = 0; i < KBASE_CELL_POOL_CELLS; i++) {
      if (!(kdev->cell_pool.used_bitmap[i / 64] & (1ull << (i % 64)))) {
         slot = i;
         break;
      }
   }

   if (slot == KBASE_CELL_POOL_CELLS) {
      mesa_loge("kbase: timeline cell pool is full (%u cells)",
                (unsigned)KBASE_CELL_POOL_CELLS);
      goto out;
   }

   kdev->cell_pool.used_bitmap[slot / 64] |= 1ull << (slot % 64);
   kdev->cell_pool.used++;

   volatile uint64_t *cell =
      (volatile uint64_t *)((uint8_t *)kdev->cell_pool.host +
                            (uint64_t)slot * KBASE_CELL_BYTES);
   *cell = 0;

   /* SAME_VA: the mmap'ed address IS the GPU address (all earlier paths relied
 * on this), so the caller can hand either one to the command stream. */
   if (out_va)
      *out_va = (uint64_t)(uintptr_t)cell;
   if (out_host)
      *out_host = cell;
   if (out_slot)
      *out_slot = slot;

out:
   pthread_mutex_unlock(&kdev->cell_pool.lock);
   return slot == KBASE_CELL_POOL_CELLS ? -1 : 0;
}

void
kbase_kmod_cell_free(struct pan_kmod_dev *dev, unsigned slot)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);

   if (slot >= KBASE_CELL_POOL_CELLS)
      return;

   pthread_mutex_lock(&kdev->cell_pool.lock);
   if (kdev->cell_pool.used_bitmap[slot / 64] & (1ull << (slot % 64))) {
      kdev->cell_pool.used_bitmap[slot / 64] &= ~(1ull << (slot % 64));
      kdev->cell_pool.used--;
      if (kdev->cell_pool.host)
         *(volatile uint64_t *)((uint8_t *)kdev->cell_pool.host +
                                (uint64_t)slot * KBASE_CELL_BYTES) = 0;
   }
   pthread_mutex_unlock(&kdev->cell_pool.lock);
}

static void
kbase_export_init(struct kbase_kmod_dev *kdev, int fd)
{
   struct kbase_export_state *st = &kdev->export_st;

   memset(st, 0, sizeof(*st));
   pthread_mutex_init(&st->lock, NULL);
   st->dev_fd = fd;
}

static void
kbase_export_teardown(struct kbase_kmod_dev *kdev)
{
   struct kbase_export_state *st = &kdev->export_st;

   pthread_mutex_lock(&st->lock);
   if (st->created) {
      struct kbase_ioctl_kcpu_queue_delete dq = { 0 };

      dq.id = st->kcpu_id;
      if (pan_kmod_ioctl(kdev->base.fd, KBASE_IOCTL_KCPU_QUEUE_DELETE, &dq))
         mesa_loge("kbase: export: KCPU_QUEUE_DELETE failed: %s",
                   strerror(errno));
      close(st->stream_fd);
      st->created = false;
   }
   pthread_mutex_unlock(&st->lock);

   pthread_mutex_destroy(&st->lock);
}

/* "is the group still busy?" Read-only: user-io output pages plus the
 * completion cells. Must be called BEFORE the publish loop, because condition
 * (1) is defined against the CS_INSERT published before this submission
 * (q->insert is still that value there).
 */
static bool
kbase_group_busy(struct kbase_kmod_group *g, const char **why, uint32_t *why_q)
{
   for (unsigned i = 0; i < g->queue_count; i++) {
      struct kbase_kmod_queue *q = &g->queues[i];
      uint64_t extract;

      if (!q->user_io)
         continue;

      extract = kbase_ring_extract(q->user_io, q->user_io_blk);
      if (extract < q->insert) {
         *why = "CS_EXTRACT<CS_INSERT";
         *why_q = i;
         return true;
      }

      if (q->published_target > kbase_group_sync_read(g, i)) {
         *why = "published_target>completed";
         *why_q = i;
         return true;
      }
   }

   return false;
}

/* the 3->1 KICK policy (the only policy; the
 * PANVK_KBASE_KICK_ONE switch is gone, it was always on). Semantics
 * (, the version is withdrawn):
 *
 * warm-up a queue counts as "fully kicked" (-> kick_seen) once one
 * KBASE_IOCTL_CS_QUEUE_KICK has been accepted for it. Until EVERY
 * queue that carries a stream in the current submission has been
 * kicked at least once, the submission kicks all of them exactly
 * as the pre- default arm did. This is what got wrong:
 * it switched to "one KICK" from the very first submission, so
 * queues 1 and 2 were never kicked at all from process start and
 * the arm measured never-programmed CSIs, not a steady state.
 *
 * steady once every stream-bearing queue of the submission has been
 * kicked, the submission keeps publishing every CS_INSERT but
 * issues KBASE_IOCTL_CS_QUEUE_KICK for the first stream-bearing
 * queue only; the others are published and left un-kicked. 
 * verified that the firmware consumes them anyway (40/40 runs
 * rc=0, every queue behind=0 at exit, 3.006 -> 1.012 KICKs per
 * submission).
 *
 * The command stream is untouched by either phase (publish order, padding and
 * ring layout are the pre- default's), so the census chunks stay
 * identical.
 *
 * this is now the DEFAULT -- the env only has to be able to
 * turn it off. PANVK_KBASE_KICK_ONE=0 restores one KICK per stream-bearing
 * queue (the pre- policy), which the A/B windows of used.
 */
static bool
kbase_kick_one(void)
{
   return true;
}

/* E4 sub-arm: PANVK_KBASE_KICK_DOORBELL=1 keeps the same warm-up, then
 * issues ZERO kicks in the steady state: every CS_INSERT is published, a
 * release barrier is executed, and u32 1 is written to offset 0 of the first
 * stream-bearing queue's user-io mapping (page 0 is the hardware doorbell page,
 * DB_BLK_DOORBELL at 0x00). It asks whether a user-space doorbell can replace
 * the per-submission KICK ioctl. Default off; independent of KICK_ONE.
 */
static bool
kbase_kick_doorbell(void)
{
   /* the E4 "doorbell instead of KICK" sub-arm measured worse and
    * was never the default; the switch is gone and the arm is off. */
   return false;
}

/* the 5 ms stall probe is a diagnostic and has its own switch now.
 * Default OFF. Until it armed itself unconditionally in the mode 2/3
 * steady path ("queue left un-kicked"), so the default environment emitted one
 * STALL line per un-kicked queue per submission -- and because the t0 it stored
 * was 0, the 5 ms window was satisfied by the first wait slice. The arming, the
 * check and the log are all behind this switch. It changes no kick, no publish
 * and no stream byte.
 */
static bool
kbase_stall_probe(void)
{
   /* PANVK_KBASE_STALL_PROBE is deleted; the probe is off. */
   return false;
}

/* probe control: PANVK_KBASE_STALL_PROBE_ALL=1 arms the 5 ms stall probe
 * on EVERY stream-bearing queue of a submission, kicked or not, and on the
 * default arm too. It changes no kick, no publish and no stream byte -- it is
 * the load baseline that says whether a 5 ms no-progress window is caused by
 * the KICK_ONE policy or by the GPU simply being busy.: it is a
 * sub-option of PANVK_KBASE_STALL_PROBE (default off), which has to be on for
 * this one to do anything.
 */
static bool
kbase_stall_probe_all(void)
{
   /* PANVK_KBASE_STALL_PROBE_ALL is deleted; the probe is off. */
   return false;
}

/* how long a published-but-un-kicked queue's CS_EXTRACT may make no
 * progress before the probe reports it. 5 ms is the window in the task book.
 */
#define KBASE_KICK_ONE_STALL_NS ((uint64_t)5 * 1000 * 1000)

/* stall probe -- DIAGNOSTIC ONLY, deliberately without any remedy (the
 * falsification arm must not rescue itself: no kick, no CS_EVENT_SIGNAL, no
 * write to the ring or to the user-io pages).
 *
 * Definition used here: a queue armed by the kick loop (its CS_INSERT was
 * published in a submission that did NOT kick it) has stalled when its
 * CS_EXTRACT makes NO progress at all for KBASE_KICK_ONE_STALL_NS while still
 * being behind the CS_INSERT published for it. A queue that is advancing but
 * has not caught up yet is re-armed with a fresh 5 ms window (slow is not
 * stalled), and a queue that catches up is disarmed silently. At most one
 * STALL line per stall episode.
 */
static void
kbase_kick_one_probe_group(struct kbase_kmod_group *g, const char *site)
{
   const uint64_t now = os_time_get_nano();

   for (unsigned i = 0; i < g->queue_count; i++) {
      struct kbase_kmod_queue *q = &g->queues[i];
      uint64_t extract;

      if (!q->probe_armed || q->probe_reported || !q->user_io)
         continue;

      extract = kbase_ring_extract(q->user_io, q->user_io_blk);

      if (extract >= q->probe_insert) {
         /* The firmware consumed what was published: nothing to report. */
         q->probe_armed = false;
         continue;
      }

      if (now - q->probe_t0 < KBASE_KICK_ONE_STALL_NS)
         continue;

      if (extract != q->probe_extract) {
         /* It moved: slow, not stalled.  Start a fresh window. */
         q->probe_extract = extract;
         q->probe_t0 = now;
         q->probe_from = "the previous check (the queue was advancing but behind)";
         continue;
      }

      q->probe_reported = true;
      /* the value is `now - probe_t0`, not "since the last kick" -- the
       * field name and the "timed from" text both say where t0 came from. */
      mesa_loge("kbase: STALL{queue=%u, INSERT=%" PRIu64 ", EXTRACT=%" PRIu64
                ", since_t0_ns=%" PRIu64 "} -- no CS_EXTRACT progress "
                "in %" PRIu64 " ns (site=%s, timed from %s)",
                i, q->probe_insert, extract, now - q->probe_t0,
                KBASE_KICK_ONE_STALL_NS, site,
                q->probe_from ? q->probe_from : "<unset>");
   }
}

static void
kbase_kick_one_probe_all(struct kbase_kmod_dev *kdev, const char *site)
{
   for (unsigned gi = 0; gi < KBASE_MAX_GROUPS; gi++) {
      if (kdev->groups[gi].used)
         kbase_kick_one_probe_group(&kdev->groups[gi], site);
   }
}

/* the wait-path entry point (panvk's fence wait calls this every slice,
 * which is where a stall actually shows up). A no-op unless the arm is on, and
 * even then it only reads user-io pages.
 */
static void
kbase_m206_probe_all_devs(const char *site)
{
   /* this runs on the fence-wait path, i.e. on any thread -- walk under
    * the registry lock so a concurrent dev_destroy() cannot free an entry. */
   pthread_mutex_lock(&g_m2_reg_lock);

   for (unsigned d = 0; d < g_m206_dev_count; d++)
      kbase_kick_one_probe_all(g_m206_devs[d], site);

   pthread_mutex_unlock(&g_m2_reg_lock);
}

void
pan_kmod_kbase_kick_one_probe(struct pan_kmod_dev *dev)
{
   /* @dev is the fence-wait caller's kmod dev, which does not own the
    * groups; the registry recorded by group_create() is what has to be walked.
    */
   (void)dev;

   if (!kbase_m206_arm_on() || !kbase_stall_probe())
      return;

   kbase_m206_probe_all_devs("wait");
}

/* rescue -- the safety net the hybrid policy needs. Called from panvk's
 * fence wait loop (the only place that knows someone is waiting). For every
 * queue that is behind (CS_EXTRACT < CS_INSERT) and whose CS_EXTRACT has not
 * moved for T (PANVK_KBASE_RESCUE_MS), issue exactly ONE
 * KBASE_IOCTL_CS_QUEUE_KICK for the first lagging queue and log
 * RESCUE{group_stall_ns, kicked_queue, lagging=[qN:INSERT=/EXTRACT=...]}.
 * the decision is group level (see struct kbase_kmod_group); 
 * per-queue 1 ms rule could not tell a stall from a subqueue waiting on another
 * one's fence.
 */
/* T, the group-level stall threshold, is a dial now: the data
 * (RESCUE stalled_ns p50 ~1.4 ms, max 7.6 ms, same order as one frame's GPU
 * time) says 1 ms could not separate a stall from a subqueue waiting on another
 * one. PANVK_KBASE_RESCUE_MS selects 2 ms (default) or 5 ms; anything else is
 * clamped into [1, 1000].
 */
static uint64_t
kbase_rescue_stall_ns(void)
{
   /* 2 ms is the only value; PANVK_KBASE_RESCUE_MS is deleted. */
   return (uint64_t)2 * 1000 * 1000;
}

void
pan_kmod_kbase_doorbell_rescue(struct pan_kmod_dev *dev)
{
   const uint64_t now = os_time_get_nano();

   /* @dev does not own the groups (see kbase_m206_probe_all_devs()); the
    * KICK has to go to the owning dev's fd, which is a dup of the same kbase
    * file, so the queue VA is valid there.
    */
   (void)dev;

   if (kbase_doorbell_mode() != 1)
      return;

   const uint64_t T = kbase_rescue_stall_ns();

   /* same as kbase_m206_probe_all_devs() -- the fence-wait path. */
   pthread_mutex_lock(&g_m2_reg_lock);

   for (unsigned d = 0; d < g_m206_dev_count; d++) {
    struct kbase_kmod_dev *kdev = g_m206_devs[d];

    for (unsigned gi = 0; gi < KBASE_MAX_GROUPS; gi++) {
      struct kbase_kmod_group *g = &kdev->groups[gi];

      if (!g->used)
         continue;

      /* --- 1. progress scan: any CS_EXTRACT advance or completion-cell change
       * is firmware progress and ends the current stall event.
       */
      for (unsigned i = 0; i < g->queue_count; i++) {
         struct kbase_kmod_queue *q = &g->queues[i];
         uint64_t extract, completed;

         if (!q->user_io)
            continue;

         extract = kbase_ring_extract(q->user_io, q->user_io_blk);
         completed = kbase_group_sync_read(g, i);

         if (extract != q->rescue_last_extract ||
             completed != q->rescue_last_completed) {
            g->rescue_progress_t = now;
            g->rescue_kicked = false;
         }

         q->rescue_last_extract = extract;
         q->rescue_last_completed = completed;
      }

      /* --- 2. the stall test, group level ------------------------------- */
      {
         unsigned first_lag = g->queue_count;   /* none */
         unsigned n_lag = 0;

         for (unsigned i = 0; i < g->queue_count; i++) {
            struct kbase_kmod_queue *q = &g->queues[i];

            if (!q->user_io)
               continue;

            if (q->rescue_last_extract < q->insert) {
               if (first_lag == g->queue_count)
                  first_lag = i;
               n_lag++;
            }
         }

         if (!n_lag) {
            /* Nothing is behind: the group is not stalled, and the next stall
             * will be timed from the last progress seen above. */
            continue;
         }

         if (g->rescue_progress_t == 0) {
            /* First observation with work behind: start the timer here rather
             * than treating group_create() as the last progress. */
            g->rescue_progress_t = now;
            continue;
         }

         if (g->rescue_kicked || now - g->rescue_progress_t < T)
            continue;

         /* --- 3. one KICK per group-level stall event, first lagging queue
          * (KICK_ONE semantics: one kick makes the group runnable and
          * the firmware consumes the rest --).
          */
         {
            struct kbase_kmod_queue *fq = &g->queues[first_lag];
            struct kbase_ioctl_cs_queue_kick kick = {
               .buffer_gpu_addr = fq->va,
            };
            char lag[192];
            unsigned off = 0;

            for (unsigned i = 0; i < g->queue_count && off < sizeof(lag); i++) {
               struct kbase_kmod_queue *q = &g->queues[i];

               if (!q->user_io || q->rescue_last_extract >= q->insert)
                  continue;

               const int n = snprintf(lag + off, sizeof(lag) - off,
                                      "%sq%u:INSERT=%" PRIu64 "/EXTRACT=%" PRIu64,
                                      off ? " " : "", i, q->insert,
                                      q->rescue_last_extract);
               if (n < 0 || (unsigned)n >= sizeof(lag) - off)
                  break;
               off += n;
            }

            if (ioctl(kdev->base.fd, KBASE_IOCTL_CS_QUEUE_KICK, &kick)) {
               mesa_loge("kbase: RESCUE KICK(queue %u) failed: %s", first_lag,
                         strerror(errno));
               continue;
            }

            g->rescue_kicked = true;
            fq->kick_seen = true;
            g_m206.kick_rescue++;
            g_m206.ioctls++;
            g_session.kicks++;
            if (!g_session.exit_registered) {
               g_session.exit_registered = true;
               atexit(kbase_session_exit);
            }

            mesa_loge("kbase: RESCUE{group_stall_ns=%" PRIu64
                      ", kicked_queue=%u, lagging=[%s]} -- one rescue KICK "
                      "issued ( DOORBELL, T=%" PRIu64 " ns, %u queue(s) "
                      "behind)", now - g->rescue_progress_t, first_lag, lag, T,
                      n_lag);
         }
      }
    }
   }

   pthread_mutex_unlock(&g_m2_reg_lock);
}

/* the end-of-run state of every queue of every live group. INSERT comes
 * from the driver's own cursor, EXTRACT is read back from the user-io output
 * page, so "behind" is how much published work the firmware had not consumed
 * when the run ended. Diagnostic only.
 */
static void
kbase_m206_dump_group(const struct kbase_kmod_group *g, const char *site)
{
   for (unsigned qi = 0; qi < g->queue_count; qi++) {
      const struct kbase_kmod_queue *q = &g->queues[qi];
      uint64_t extract;

      if (!q->user_io)
         continue;

      extract = kbase_ring_extract(q->user_io, q->user_io_blk);
      mesa_logi("kbase:  FINAL[%s] queue %u INSERT=%" PRIu64
                " EXTRACT=%" PRIu64 " behind=%" PRIu64 " kick_seen=%d"
                " probe_armed=%d probe_reported=%d",
                site, qi, q->insert, extract,
                q->insert > extract ? q->insert - extract : 0,
                (int)q->kick_seen, (int)q->probe_armed, (int)q->probe_reported);
   }
}

static void
kbase_m206_dump_all(const char *site)
{
   /* the atexit walk takes the same lock. */
   pthread_mutex_lock(&g_m2_reg_lock);

   for (unsigned d = 0; d < g_m206_dev_count; d++) {
      struct kbase_kmod_dev *kdev = g_m206_devs[d];

      for (unsigned gi = 0; gi < KBASE_MAX_GROUPS; gi++) {
         if (kdev->groups[gi].used)
            kbase_m206_dump_group(&kdev->groups[gi], site);
      }

   }

   pthread_mutex_unlock(&g_m2_reg_lock);
}

static int
kbase_kmod_group_submit_nolock(struct pan_kmod_dev *dev,
                               const struct pan_kmod_group_submit *submit);

static int
kbase_kmod_group_submit(struct pan_kmod_dev *dev,
                        const struct pan_kmod_group_submit *submit)
{
   return kbase_kmod_group_submit_nolock(dev, submit);
}

static int
kbase_kmod_group_submit_nolock(struct pan_kmod_dev *dev,
                               const struct pan_kmod_group_submit *submit)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   struct kbase_kmod_group *g = kbase_group_find(kdev, submit->group_handle);

   if (!g) {
      mesa_loge("kbase: group_submit: unknown group handle %u",
                submit->group_handle);
      return -1;
   }

   /* Nothing is published unless it will be kicked.  The stream is still
    * written into the ring buffer (that is what the job path verifies), but CS_INSERT is
    * only advanced after the gate, so a disabled switch can never leave an
    * "insert moved, extract did not" half-state behind for someone to
    * misinterpret later.
    */
   /* first thing in the submission, report any queue that a previous
    * submission published without kicking and whose CS_EXTRACT has been stuck
    * for 5 ms (diagnostic only, see kbase_kick_one_probe_group()).: a
    * no-op unless PANVK_KBASE_STALL_PROBE is on.
    */
   if (kbase_m206_arm_on()) {
      /* the probe check is switch-gated, the submission counter is not --
       * it feeds the ARM summary lines and their ioctls_per_submit,
       * so it has to keep counting in the default environment too. */
      if (kbase_stall_probe())
         kbase_kick_one_probe_group(g, "submit");
      g_m206.submits++;
   }

   const bool allow_kick = kbase_allow_kick();
      M413_SUB_RESET();

   /* hybrid: the busy/idle decision is taken before ANYTHING of this
    * submission is published, because both halves are defined against the state
    * the submission starts from: condition (1) is "CS_EXTRACT < the CS_INSERT
    * published before this submission", and condition (2) is "published_target >
    * completed" for the target published BEFORE it.
    *
    * fix: this first sat between the ring write and the publish loop, but
    * the ring-write loop already stores this submission's completion value into
    * q->published_target (the W66 decode), so condition (2) compared the NEW
    * target against the OLD cell and was true for every submission -- the idle
    * path never ran (kicks_idle=0, busy_submits=every submission) even at
    * inflight=1, where the group is provably idle. The command stream and the
    * publish/kick order are unchanged by the move: it only reads.
    */
   const bool hybrid = kbase_doorbell_mode() == 1;
   const bool active = kbase_doorbell_mode() == 2;
   /* mode 3: doorbell only when the group was already busy before this
    * submission published, else KICK_ONE (see the mode-3 comment above).
    */
   const bool m3 = kbase_doorbell_mode() == 3;
   bool group_busy = false;
   const char *busy_why = "idle";
   uint32_t busy_q = 0;

   if ((hybrid || m3) && allow_kick)
      group_busy = kbase_group_busy(g, &busy_why, &busy_q);
         M413_SUB_BUSY(group_busy);

   /* One write cursor per queue, valid for THIS submit only.  A single submit
    * may carry several streams for the same queue -- panvk submits the 8-byte
    * REQ_RESOURCE chunk and then the ring sequence for the same subqueue --
    * and q->insert must not advance until the publish step at the end of the
    * submit.  Without a local cursor the second stream is written at the same
    * ring offset as the first and silently overwrites it (this dropped
    * REQ_RESOURCE.compute from the ring entirely).
    */
   bool insert_seen[PAN_KMOD_MAX_QUEUES_PER_GROUP] = { false };
   uint64_t local_insert[PAN_KMOD_MAX_QUEUES_PER_GROUP] = { 0 };

   for (uint32_t i = 0; i < submit->queue_count; i++) {
      const struct pan_kmod_group_submit_queue *qs = &submit->queues[i];
      struct kbase_kmod_queue *q;

      if (qs->index >= g->queue_count) {
         mesa_loge("kbase: group_submit: queue index %u out of range (%u)",
                   qs->index, g->queue_count);
         return -1;
      }

      q = &g->queues[qs->index];

      if (!q->host || !q->user_io) {
         mesa_loge("kbase: group_submit: queue %u is not bound", qs->index);
         return -1;
      }

      if (!qs->stream_size)
         continue;

      /* The stream must be a GPU BO that this process has mapped: SAME_VA
       * makes its GPU VA the CPU address, so the copy below can read it
       * directly.  panvk guarantees this by handing over a panvk_priv_mem.
       */
      const uint32_t stream_size = qs->stream_size;

      if (stream_size & 7) {
         mesa_loge("kbase: group_submit: stream size %u is not 8-byte aligned",
                   stream_size);
         return -1;
      }

      if (stream_size > q->size) {
         mesa_loge("kbase: group_submit: stream size %u exceeds the %" PRIu64
                   " byte ring buffer of queue %u",
                   stream_size, q->size, qs->index);
         return -1;
      }

      /* W94: pad the published segment up to a 64-byte boundary (panthor's
       * prepare_job_instrs() does the same for every job stream).
       */
      const uint32_t publish_size = kbase_w94_publish_size(stream_size);

      if (publish_size > q->size) {
         mesa_loge("kbase: group_submit: padded stream size %u exceeds the %"
                   PRIu64 " byte ring buffer of queue %u",
                   publish_size, q->size, qs->index);
         return -1;
      }

      if (!insert_seen[qs->index]) {
         insert_seen[qs->index] = true;
         local_insert[qs->index] = q->insert;
      }
      uint64_t *insert = &local_insert[qs->index];

      uint64_t extract = kbase_ring_extract(q->user_io, q->user_io_blk);
      /* W94: the space check and the layout count the *padded* size, like
       * panthor's copy_instrs_to_ringbuf().
       */
      /* W163 3c: a stopped queue must not be misread as a full ring.  Once the
       * CS is gone the kernel's user-io page stops describing our queue (W162:
       * it turns into a 16 B periodic pattern whose CS_EXTRACT is far ahead of
       * our own CS_INSERT), and the ordinary space check then computes a bogus
       * "drain target" and waits the full 2 s before reporting device lost.
       * Fail fast instead: the firmware never consumes past CS_INSERT, so an
       * extract ahead of it -- or an inactive CS with a fault already recorded
       * -- means the queue is gone, not that the ring is full.
       */
      {
         const uint32_t cs_active = kbase_user_io_read32(
            q->user_io, KBASE_USER_IO_OUTPUT_OFFSET + q->user_io_blk, CS_ACTIVE);

         if (extract > *insert ||
             (cs_active == 0 && kdev->csf_event.error)) {
            mesa_loge("kbase: queue %u is stopped (CS_EXTRACT=%" PRIu64
                      " > CS_INSERT=%" PRIu64 " / CS_ACTIVE=0x%08x, fault=%d); "
                      "reporting device lost instead of waiting for the ring",
                      qs->index, extract, *insert, cs_active,
                      (int)kdev->csf_event.error);
            return -1;
         }
      }

      const struct kbase_ring_layout lay =
         kbase_ring_layout(*insert, extract, q->size, publish_size);

      /* W65: the old code required the CALL to fit before the end of the ring:
       * on a crossing it waited for the whole ring to drain and then set
       * insert = 0, which breaks CS_INSERT monotonicity (the kernel and the
       * firmware track insert - extract, and both are absolute counters) and
       * left `extract` stale in the free-space check below.  A stream may cross
       * the end -- the firmware wraps instruction fetches around the circular
       * ring, and panthor's kernel does the same two-part copy in
       * copy_instrs_to_ringbuf() -- so all that is needed is the ordinary
       * circular-buffer space check on absolute counters.
       */
      if (lay.wait_first) {
         if (!kbase_ring_wait_drain(q, lay.drain_target))
            return -1;
      }

      /* Zero the published region first and copy the stream over its first
       * stream_size bytes, so the padding is all zero whether or not the
       * segment wraps.
       */
      const uint64_t real_head = MIN2((uint64_t)stream_size, lay.head);

      memset((uint8_t *)q->host + lay.in_ring, 0, lay.head);
      if (real_head) {
         memcpy((uint8_t *)q->host + lay.in_ring,
                (const void *)(uintptr_t)qs->stream_addr, real_head);
      }
      if (lay.tail) {
         memset((uint8_t *)q->host, 0, lay.tail);
         if (stream_size > real_head) {
            memcpy((uint8_t *)q->host,
                   (const uint8_t *)(uintptr_t)qs->stream_addr + real_head,
                   (uint64_t)stream_size - real_head);
         }
      }
      __sync_synchronize();
      /* Advance this queue's cursor, not q->insert: q->insert is published
       * once per submit, after every stream of every queue has been placed.
       */
      *insert += publish_size;
      q->pending_insert = *insert;
      q->last_stream_off = lay.in_ring;
      q->last_stream_size = stream_size;
      q->last_stream_publish_size = publish_size;

      /* W66 cross-check: read the same three fields back out of the bytes that
       * are now in the ring and log them next to panvk's "wrapper generated"
       * line.  A mismatch means the copy or the ring offset is wrong; a match
       * means the wrapper was intact when the firmware got its chance.
       */
      /* W68: compare "what panvk generated" against "what the backend copied
       * into the ring".
       *
       * -- why the peek/decode below is NOT behind kbase_trace(), against
       * the task book's request to move it there:
       *
       * The same decode also computes `completion`, and `have_call` guards
       * `q->published_target = completion` a few lines down. That field is NOT
       * diagnostic: kbase_group_busy() (this file, the
       * "published_target>completed" test) reads it as one of the three
       * busy/idle inputs of the mode-2/mode-3 doorbell decision, and
       * kbase_group_busy() is called at the top of this function -- i.e. it
       * reads the value written by the PREVIOUS submission. Gating this block
       * would leave `published_target` at its initial 0 forever, making that
       * term of the busy test always false, which changes the doorbell/KICK
       * decision (and is exactly the bug documented at the group_busy call
       * site: "condition (2) compared the NEW target against the OLD cell and
       * was true for every submission -- the idle path never ran").
       *
       * So the fix here cannot be "move it behind TRACE" alone; it needs
       * `published_target` to be produced on the hot path by something cheaper
       * (panvk knows the completion value it wrote into the wrapper tail, so it
       * could hand it to the backend) -- that is a semantics-bearing change and
       * is registered for the next round, not done here.
       *
       * What IS gated: the log line itself (KBASE_TRACE) has always been.
       */
      {
         uint8_t peek[256];
         const uint32_t n = stream_size < sizeof(peek) ? stream_size
                                                       : (uint32_t)sizeof(peek);
         uint64_t call_target, completion, sync_address;
         uint32_t call_len;
         bool have_call;

         /* the ring is a write-combining CPU mapping, so read the window
          * as (at most) two contiguous pieces instead of one byte at a time --
          * same bytes, without n non-cacheable loads (and a modulo each). The
          * fix did exactly this for the TIMING snapshot below.
          */
         const uint32_t first = n < (uint32_t)(q->size - lay.in_ring)
                                   ? n
                                   : (uint32_t)(q->size - lay.in_ring);
         memcpy(peek, (const uint8_t *)q->host + lay.in_ring, first);
         if (first < n)
            memcpy(peek + first, q->host, n - first);

         kbase_w66_decode_wrapper(peek, n, &call_target, &call_len,
                                  &completion, &have_call, &sync_address);

         /* the wrapper's completion value is the published target of this
          * subqueue (the 8-byte REQ_RESOURCE preload has no CALL, so it must not
          * overwrite it).
          */
         if (have_call) {
            q->published_target = completion;
         }
         KBASE_TRACE("kbase: W66 copy subq=%u submit_id=%u src=0x%" PRIx64
                   " ring_off=%" PRIu64 " len=%u call_target=0x%" PRIx64
                   " call_len=%u completion_value=%" PRIu64
                   " sync_addr=0x%" PRIx64 " call_seen=%s%s",
                   qs->index, q->submit_step, qs->stream_addr, lay.in_ring,
                   stream_size, call_target, call_len, completion,
                   sync_address, have_call ? "yes" : "no",
                   lay.tail ? " [wrapped]" : "");
      }
      q->submit_step++;

      /* keep the bytes that are now in the ring (TIMING only), so the
       * decoder can show the wrapper tail that is really there instead of the
       * one the generator intended. Same read-back the W66 check does, just for
       * the whole stream and without the 256-byte window.
       *
       * this used to read the ring byte by byte with a modulo per byte
       * (`snap[k] = host[(in_ring + k) % size]`). The ring is a
       * write-combining CPU mapping, so every one of those ~1536 reads per frame
       * (3 queues x 512 B) is a non-cacheable access, which is what made this
       * snapshot the prime suspect for the residual TIMING cost. The bytes are
       * the same either way: copy the (at most) two contiguous pieces.
       */
      KBASE_TRACE("kbase: queue %u: CS written into the ring at offset %" PRIu64
                "..%" PRIu64 " (%u B from 0x%" PRIx64 ", published %u B)%s",
                qs->index, lay.in_ring, lay.in_ring + publish_size - 1,
                stream_size, qs->stream_addr, publish_size,
                lay.tail ? " [wrapped]" : "");
   }

   /* there is no closed gate any more -- kbase_allow_kick() is a
    * constant. The "would publish but NOT kicking" arm that used to live here
    * was the census fixture's behaviour and is gone with the switch. Publish
    * every insert first, then kick.
    */
   for (uint32_t i = 0; i < submit->queue_count; i++) {
      const struct pan_kmod_group_submit_queue *qs = &submit->queues[i];
      struct kbase_kmod_queue *q = &g->queues[qs->index];

      if (!qs->stream_size)
         continue;

      q->insert = q->pending_insert;
      kbase_ring_publish_insert(q, q->insert);
         M413_SUB_PUB(qs->index, (const char *)g->sync_obj.host + (uint64_t)qs->index * 16, q->published_target);

      KBASE_TRACE("kbase: queue %u: CS_INSERT published as %" PRIu64, qs->index,
                q->insert);
   }

   if (kbase_stall_probe_all() && allow_kick) {
      /* probe control: arm every stream-bearing queue of this submission
       * (the default arm kicks them all, so this measures the load baseline of
       * the 5 ms window on queues that were explicitly kicked). Kicks and
       * publishes are untouched.
       */
      for (uint32_t i = 0; i < submit->queue_count; i++) {
         const struct pan_kmod_group_submit_queue *qs = &submit->queues[i];

         if (!qs->stream_size)
            continue;

         struct kbase_kmod_queue *q = &g->queues[qs->index];

         q->probe_armed = true;
         q->probe_reported = false;
         q->probe_insert = q->insert;
         q->probe_extract = kbase_ring_extract(q->user_io, q->user_io_blk);
         q->probe_from = "the publish (probe control: PANVK_KBASE_STALL_PROBE_ALL)";
      }
   }

   /* two phases, see the kbase_kick_one() comment.
    *
    * warm-up at least one stream-bearing queue of THIS submission has never
    * been kicked -> kick every stream-bearing queue, exactly like
    * the default arm, and remember each one as kick-initialised.
    * steady every stream-bearing queue of this submission is already
    * kick-initialised -> kick the first one only, publish the rest
    * (KICK_ONE), or publish all and ring the doorbell page once
    * (KICK_DOORBELL).
    */
   const bool kick_one =
      kbase_kick_one() || kbase_kick_doorbell() || hybrid || active || m3;
   const bool doorbell = kbase_kick_doorbell();
   bool warmup = false;
   bool kicked_one = false;
   uint32_t first_q = 0;
   bool have_first = false;


   if (kick_one) {
      for (uint32_t i = 0; i < submit->queue_count; i++) {
         const struct pan_kmod_group_submit_queue *qs = &submit->queues[i];

         if (!qs->stream_size)
            continue;

         if (!have_first) {
            first_q = qs->index;
            have_first = true;
         }

         if (!g->queues[qs->index].kick_seen) {
            warmup = true;
            break;
         }
      }

      if (warmup) {
         g_m206.warmup++;
      } else if (active) {
         g_m206.active_submits++;
      } else if (m3) {
         /* busy/idle is counted where the decision is taken (below), so
          * that the split matches the kbase_group_busy() read that was used.
          */
      } else if (hybrid) {
         if (group_busy)
            g_m206.busy_submits++;
         else
            g_m206.idle_submits++;
      } else {
         g_m206.steady++;
      }
   }

   /* the `kbase-kick-always` behaviour variant used to force
    * warmup=true here. B.300 refuted its hypothesis and it was deleted
    * together with its meson option; the steady-state decision below is the
    * only behaviour.
    */

   /* mode 2 / mode 3: every CS_INSERT of this submission is now
    * published (the publish loop above ran kbase_ring_publish_insert(), which is
    * a release barrier), so decide from the FIRST stream-bearing queue's output
    * page and ring the group doorbell here -- before the kick loop -- so that
    * "doorbell accepted" can end the submission with zero ioctl.
    *
    * Mode 2 always rings (and re-checks). Mode 3 rings only if the group was
    * busy before the publish; an idle group goes straight to KICK_ONE, because
    * the user doorbell of an off-slot group only reaches the kernel's idle
    * hysteresis and waits for a scheduler tick while the KICK is handled by the
    * kernel thread right away.
    */
   bool m210_kick = false;
   /* step 1b: this submission's doorbell write was delayed, so its
    * consumption has to be timed at the end of the submit.
    */
   bool race_slept = false;
   uint8_t race_recheck = 2;   /* 2 = not read, 1/0 = what the re-check saw */

   if (kick_one && !warmup && (active || m3) && have_first) {
      struct kbase_kmod_queue *fq = &g->queues[first_q];
      const uint64_t out_off = KBASE_USER_IO_OUTPUT_OFFSET + fq->user_io_blk;
      const char *mtag = m3 ? "" : "";
      bool want_doorbell = active;
      uint32_t act0 = 0;
      bool have_act0 = false;

      if (m3) {
         /* Busy and idle are counted here, once per submission that reaches the
          * decision, so busy_submits + idle_submits == decisions.
          */
         if (group_busy)
            g_m206.busy_submits++;
         else
            g_m206.idle_submits++;
         want_doorbell = group_busy;
      }

      /* (1b): S2 -- an idle group may still hold its CSG slot. The
       * closed driver's post-doorbell helper (0x2e3e9a8) tests CS_ACTIVE bit0
       * and skips the KICK while it is set, so the same read + confirm can be
       * used here instead of going straight to KICK_ONE: bit0 == 0 still means
       * KICK_ONE, and a failed re-check still adds the KICK.
       */
      if (m3 && !want_doorbell && kbase_s2_doorbell()) {
         act0 = kbase_user_io_read32(fq->user_io, out_off, CS_ACTIVE);
            M413_SUB_SLOT(act0);
         have_act0 = true;
         g_m206.s2_idle_reads++;

         if (act0 & 1) {
            want_doorbell = true;
            g_m206.s2_idle_doorbell++;
            KBASE_TRACE("kbase:  queue %u group idle (%s on subqueue %u) but "
                      "CS_ACTIVE=0x%08x -> doorbell (S2)", first_q, busy_why,
                      busy_q, act0);
         } else {
            m210_kick = true;
            g_m206.kick_act0++;
            g_m206.s2_idle_kick0++;
            KBASE_TRACE("kbase:  queue %u group idle (%s on subqueue %u) and "
                      "CS_ACTIVE=0x%08x -> KICK_ONE (S2)", first_q, busy_why,
                      busy_q, act0);
         }
      }

      if (m210_kick) {
         /* already decided above (S2 idle path with CS_ACTIVE bit0 == 0) */
      } else if (!want_doorbell) {
         m210_kick = true;
         g_m206.kick_idle++;
         KBASE_TRACE("kbase: %s queue %u group idle (%s on subqueue %u) -> "
                   "KICK_ONE (CS_INSERT=%" PRIu64 ")",
                   mtag, first_q, busy_why, busy_q, fq->insert);
      } else {
         if (!have_act0)
            act0 = kbase_user_io_read32(fq->user_io, out_off, CS_ACTIVE);
               M413_SUB_SLOT(act0);

         if (act0 & 1) {
            /* step 1b: delay the doorbell write on every N-th steady
             * submission of this mode, so that the re-check insurance is
             * exercised with a GPU that has had time to drain.
             */
            if (m3) {
               const int every = kbase_m3_race_every();

               g_m206.race_calls++;
               if (every > 0 && (g_m206.race_calls % (uint64_t)every) == 0) {
                  race_slept = true;
                  g_m206.race_sleeps++;
                  if (kbase_m3_race_us() > 0)
                     os_time_sleep((int64_t)kbase_m3_race_us());
               }
            }

            /* Write the group doorbell: release barrier, u32 1 at the doorbell
             * page's offset 0, then a full barrier before the re-check. */
            kbase_dsb_sy();
            *(volatile uint32_t *)fq->user_io = 1;
               M413_SUB_DB();
            kbase_dsb_sy();
            g_m206.doorbells++;
            const uint32_t act1 =
               kbase_user_io_read32(fq->user_io, out_off, CS_ACTIVE);

            if (act1 & 1) {
               g_m206.act_ring_ok++;
               if (m3 && !group_busy)
                  g_m206.s2_idle_ring_ok++;
               if (race_slept) {
                  race_recheck = 1;
                  g_m206.race_recheck1++;
               }
               KBASE_TRACE("kbase: %s queue %u CS_ACTIVE=0x%08x -> doorbell, "
                         "re-check CS_ACTIVE=0x%08x -> no ioctl (CS_INSERT=%" PRIu64
                         ")", mtag, first_q, act0, act1, fq->insert);
            } else {
               m210_kick = true;
               g_m206.kick_recheck++;
               if (m3 && !group_busy)
                  g_m206.s2_idle_recheck++;
               if (race_slept) {
                  race_recheck = 0;
                  g_m206.race_recheck0++;
                  g_m206.race_kick_from_0++;
               }
               KBASE_TRACE("kbase: %s queue %u CS_ACTIVE=0x%08x -> doorbell, "
                         "re-check CS_ACTIVE=0x%08x -> KICK_ONE (CS_INSERT=%" PRIu64
                         ")", mtag, first_q, act0, act1, fq->insert);
            }
         } else {
            m210_kick = true;
            g_m206.kick_act0++;
            KBASE_TRACE("kbase: %s queue %u CS_ACTIVE=0x%08x -> KICK_ONE "
                      "(CS_INSERT=%" PRIu64 ")", mtag, first_q, act0, fq->insert);
         }
      }

      if (m210_kick)
         g_m206.kick_decisions++;
   }

   for (uint32_t i = 0; i < submit->queue_count; i++) {
      const struct pan_kmod_group_submit_queue *qs = &submit->queues[i];
      struct kbase_kmod_queue *q = &g->queues[qs->index];
      struct kbase_ioctl_cs_queue_kick kick = {
         .buffer_gpu_addr = q->va,
      };

      if (!qs->stream_size)
         continue;

      if (kick_one && !warmup) {
         if (active || m3) {
            /* the KICK decided above belongs to the FIRST
             * stream-bearing queue and must really be issued. set
             * kicked_one here and then fell through into the legacy
             * `if (kicked_one)` skip below, so mode 2 never kicked in the steady
             * state while its decisions still said KICK_ONE. Handle the whole
             * steady state here: either fall straight through to the ioctl (no
             * legacy checks) or publish only and continue.
             */
            if ((int)qs->index == (int)first_q && m210_kick && !kicked_one) {
               kicked_one = true;
            } else {
               /* arming the probe is behind the probe's own switch. */
               if (kbase_stall_probe()) {
                  q->probe_armed = true;
                  q->probe_reported = false;
                  q->probe_insert = q->insert;
                  q->probe_extract =
                     kbase_ring_extract(q->user_io, q->user_io_blk);
                  /* t_last_kick is only written by this submission's
                   * kick loop, which runs after this arming point, so storing
                   * it here left probe_t0 == 0 and every 5 ms window was
                   * satisfied by the first wait slice. "Published and waiting"
                   * is timed from the publish in both sub-cases; probe_from
                   * says which one it was.
                   */
                  q->probe_from =
                     m210_kick
                        ? "the publish (the first queue was KICKed instead)"
                        : "the publish (doorbell accepted: no KICK in this submission)";
               }
               KBASE_TRACE("kbase: queue %u left un-kicked (%s mode%d%s); "
                         "CS_INSERT stays published as %" PRIu64,
                         qs->index, m3 ? "" : "",
                         kbase_doorbell_mode(),
                         m210_kick ? ", first queue kicked" : ", doorbell accepted",
                         q->insert);
               continue;
            }
         } else {
         if (hybrid && group_busy) {
            /* busy: no KICK for this submission; the group doorbell is
             * rung after this loop.
             */
            KBASE_TRACE("kbase: queue %u left un-kicked ( DOORBELL busy: "
                      "%s on subqueue %u); CS_INSERT stays published as %" PRIu64,
                      qs->index, busy_why, busy_q, q->insert);
            continue;
         }
         if (doorbell) {
            /* E4: nothing is kicked, the doorbell is rung after this loop.  The
             * probe is armed there, with the doorbell write as its t0.
             */
            KBASE_TRACE("kbase: queue %u left un-kicked ( KICK_DOORBELL "
                      "steady state); CS_INSERT stays published as %" PRIu64,
                      qs->index, q->insert);
            continue;
         }
         if (kicked_one) {
            /* Published, not kicked: arm the 5 ms stall probe with the
             * CS_INSERT this submission published for the queue and the
             * CS_EXTRACT it had at that moment.: timed from the publish
             * (t_last_kick is only written by the kick loop later in this
             * submission, so it was still 0 here).
             */
            if (kbase_stall_probe()) {   /* probe arming is switch-gated */
               q->probe_armed = true;
               q->probe_reported = false;
               q->probe_insert = q->insert;
               q->probe_extract =
                  kbase_ring_extract(q->user_io, q->user_io_blk);
               q->probe_from =
                  "the publish (KICK_ONE: only the first queue was kicked)";
            }

            KBASE_TRACE("kbase: queue %u left un-kicked ( KICK_ONE steady "
                      "state); CS_INSERT stays published as %" PRIu64,
                      qs->index, q->insert);
            continue;
         }
         kicked_one = true;
         }
      }

      if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_KICK, &kick)) {
         mesa_loge("kbase: CS_QUEUE_KICK(queue %u) failed: %s", qs->index,
                   strerror(errno));
         return -1;
      }
      if (kick_one) {
         q->kick_seen = true;
         /* the probe no longer times from this KICK (it times from the
          * publish of the arming submission, see probe_from); the timestamp
          * that used to be recorded here is gone with it. */
         g_m206.ioctls++;
         g_m206.kick_ioctls++;
         if (warmup)
            g_m206.kick_warmup++;
         else if (!active && !m3)
            g_m206.kick_idle++;
         /* mode 2/3's steady kicks are counted by the split counters
          * (kick_idle / kick_recheck / kick_act0) where the decision was taken;
          * outside them kick_idle belongs to the hybrid. */
      }
      g_session.kicks++;
         M413_SUB_KICK();
      if (!g_session.exit_registered) {
         g_session.exit_registered = true;
         atexit(kbase_session_exit);
      }

      KBASE_TRACE("kbase: queue %u kicked (CS_INSERT=%" PRIu64 ")", qs->index,
                q->insert);

      /* the post-KICK forensics that used to run here by default -- a
       * watch loop over the sync object / CS_EXTRACT / CS_ACTIVE that could
       * sleep 40x50 ms, plus an unconditional dump of the user output page
       * (about a dozen mesa_logi lines per kicked queue) -- is gone. It existed
       * for level-1 bring-up; measured post_kick p50 = 55 us of which
       * roughly a fifth was the dump's logging.
       *
       * Fault reporting is untouched: faults arrive through the event channel
       * and are drained by group_get_state().
       */
   }

   /* E4: every stream-bearing queue of the submission has had its
    * CS_INSERT published and NO kick was issued (steady state of the doorbell
    * arm). Execute a release barrier and ring the user-space doorbell: u32 1 at
    * offset 0 of the first stream-bearing queue's user-io mapping, which is the
    * hardware doorbell page (DB_BLK_DOORBELL at 0x00, page order
    * doorbell/input/output).
    */
   if ((doorbell || (hybrid && group_busy)) && !warmup && have_first) {
      /* (mode 2 rings the doorbell in its own decision block above) */
      struct kbase_kmod_queue *fq = &g->queues[first_q];
      volatile uint32_t *db = (volatile uint32_t *)fq->user_io;

      kbase_dsb_sy();
      *db = 1;
      kbase_dsb_sy();
      g_m206.doorbells++;
      KBASE_TRACE("kbase: %s rung for queue %u (u32 1 at user-io +0); no KICK "
                "issued for this submission%s",
                hybrid ? "DOORBELL" : "doorbell", first_q,
                hybrid ? (group_busy ? " (group busy: CS_EXTRACT<CS_INSERT or "
                                       "published_target>completed)"
                                     : "( KICK_DOORBELL)")
                       : "( KICK_DOORBELL)");

      /* Arm the 5 ms stall probe on every queue this submission published --
       * nothing was kicked, so all of them are "published and waiting".  t0 is
       * the doorbell write, which is this arm's equivalent of the KICK in the
       * KICK_ONE arm (there is no kick to time from).
       */
      const uint64_t t_db = os_time_get_nano();

      for (uint32_t i = 0; i < submit->queue_count; i++) {
         const struct pan_kmod_group_submit_queue *qs = &submit->queues[i];
         struct kbase_kmod_queue *q = &g->queues[qs->index];

         if (!qs->stream_size)
            continue;

         if (kbase_stall_probe()) {   /* probe arming is switch-gated */
            q->probe_armed = true;
            q->probe_reported = false;
            q->probe_insert = q->insert;
            q->probe_extract = kbase_ring_extract(q->user_io, q->user_io_blk);
            q->probe_t0 = t_db;
            q->probe_from =
               "the doorbell write ( KICK_DOORBELL /  hybrid)";
         }
      }
   }

   /* step 1b: the delayed submission's consumption has to be timed here,
    * after the KICK / doorbell of this submission has actually been issued.
    * "Consumed" = every queue this submission published has CS_EXTRACT >= the
    * CS_INSERT that was published for it, i.e. the firmware has picked the work
    * up. The 50 ms budget is the task book's; a timeout is reported, not
    * rescued.
    */
   if (race_slept) {
      const uint64_t t0 = os_time_get_nano();
      bool consumed = false;

      while (os_time_get_nano() - t0 < KBASE_M3_RACE_WATCH_NS) {
         consumed = true;
         for (uint32_t i = 0; i < submit->queue_count; i++) {
            const struct pan_kmod_group_submit_queue *qs = &submit->queues[i];
            struct kbase_kmod_queue *q = &g->queues[qs->index];

            if (!qs->stream_size)
               continue;
            if (kbase_ring_extract(q->user_io, q->user_io_blk) < q->insert) {
               consumed = false;
               break;
            }
         }
         if (consumed)
            break;
         os_time_sleep(100);
      }

      g_m206.race_watched++;
      if (consumed) {
         g_m206.race_consumed++;
         if (race_recheck == 1)
            g_m206.race_consumed_r1++;
      } else {
         g_m206.race_timeout++;
         if (race_recheck == 1)
            g_m206.race_timeout_r1++;
         mesa_loge("kbase:  RACE TIMEOUT recheck=%u first_q=%u "
                   "insert=%" PRIu64 " extract=%" PRIu64 " waited_ns=%" PRIu64,
                   race_recheck, first_q, (uint64_t)g->queues[first_q].insert,
                   kbase_ring_extract(g->queues[first_q].user_io,
                                      g->queues[first_q].user_io_blk),
                   os_time_get_nano() - t0);
      }
   }

      M413_SUB_COMMIT();

   return 0;
}

/* The vendored UAPI header stops the error-type enum at TILER_HEAP_OOM and
 * calls 4 BASE_GPU_QUEUE_GROUP_ERROR_FATAL_COUNT, but the r56 kernel on this
 * device uses 4 for a *recoverable* queue fault.  Name it here so the decode
 * below is readable and the stale header cannot silently hide it again.
 */
#define KBASE_GROUP_ERROR_QUEUE_FAULT 4

/* r56 tail of the queue-fault payload.  The vendored struct stops after
 * csi_index (16 bytes) and inherits the old 3-byte padding, while the kernel's
 * payload is 32 bytes: sideband, status, csi_index, padding[6], has_extra,
 * trace_id0, trace_id1, trace_task.  Mirror it here rather than trusting the
 * stale header; the enclosing union is 56 bytes, so reading 32 is in bounds.
 */
struct kbase_group_fault_payload {
   uint64_t sideband;
   uint32_t status;
   uint8_t csi_index;
   uint8_t padding[6];
   uint8_t has_extra;
   uint32_t trace_id0;
   uint32_t trace_id1;
   uint32_t trace_task;
};

/* Consume pending CSF notifications without blocking.
 *
 * poll()+read() on /dev/mali0 is the whole event channel: the ioctl whitelist
 * needs nothing else (KBASE_IOCTL_CS_EVENT_SIGNAL is the CPU->GPU direction).
 *
 * The fd is blocking, so every read is preceded by a zero-timeout poll (never
 * a read-to-EAGAIN).  This still has to loop: kbase_read() gives a pending
 * *event* priority over a pending *error* (mali_kbase_core_linux.c), so a
 * single read can consume an event and leave the group error queued.  With one
 * read per call the error would only surface on the next slice -- and not at
 * all if it arrived on the last one.
 */
/* Fault reports carry a raw GPU address (sideband) and nothing else, so walk the
 * live-BO registry and say what the GPU was touching.  "The first page of a
 * 64 KiB allocation" and "64 bytes past a 4 KiB buffer" are very different bugs,
 * and with a SAME_VA region the address alone does not tell them apart.
 */
static void
kbase_kmod_log_fault_va(struct kbase_kmod_dev *kdev, uint64_t va)
{
   struct pan_kmod_dev *dev = &kdev->base;
   bool found = false;

   for (uint32_t h = 1; h <= kdev->next_bo_handle; h++) {
      struct pan_kmod_bo **slot =
         util_sparse_array_get(&dev->handle_to_bo.array, h);

      if (!slot || !*slot)
         continue;

      struct pan_kmod_bo *bo = *slot;
      struct kbase_kmod_bo *kbo = to_kbase_kmod_bo(bo);
      const uint64_t base = kbase_kmod_bo_gpu_va(kbo);

      if (va >= base && va < base + bo->size) {
         mesa_loge("kbase:   fault VA 0x%" PRIx64 " -> BO handle=0x%x "
                   "offset=0x%" PRIx64 " size=%" PRIu64 " cookie=0x%" PRIx64
                   " alloc_flags=0x%" PRIx64 " flags=0x%x%s",
                   va, bo->handle, va - base, bo->size, kbo->cookie,
                   kbo->alloc_flags, bo->flags,
                   kbo->va_map ? "" : " (placed? no private mapping)");
         if (kbo->label[0])
            mesa_loge("kbase:     label '%s'", kbo->label);
         found = true;

         /* Ask the kernel what it thinks this region is: a fault on a page the
          * kernel reports as *committed* is a mapping problem (page-table
          * population), a fault on a page outside the committed range is a
          * commit problem.  Read-only query, safe from a fault path.
          */
         const uint64_t queries[] = {KBASE_MEM_QUERY_COMMIT_SIZE,
                                     KBASE_MEM_QUERY_VA_SIZE,
                                     KBASE_MEM_QUERY_FLAGS};
         const char *names[] = {"commit_pages", "va_pages", "flags"};
         for (unsigned qi = 0; qi < ARRAY_SIZE(queries); qi++) {
            union kbase_ioctl_mem_query q = {
               .in = {.gpu_addr = base, .query = queries[qi]},
            };
            if (ioctl(dev->fd, KBASE_IOCTL_MEM_QUERY, &q) == 0)
               mesa_loge("kbase:     MEM_QUERY(%s, base 0x%" PRIx64 ") = 0x%" PRIx64,
                         names[qi], base, (uint64_t)q.out.value);
            else
               mesa_loge("kbase:     MEM_QUERY(%s, base 0x%" PRIx64 ") failed: %s",
                         names[qi], base, strerror(errno));
         }
      }
   }

   if (!found)
      mesa_loge("kbase:   fault VA 0x%" PRIx64 " is not inside any live BO "
                "(already freed, or never allocated)", va);
}

/* record a decoded group error as the device fault, and stamp the W165
 * decode time for the first one.
 *
 * TILER_HEAP_OOM deliberately goes through here too, but see the group-create
 * code: with csi_handlers carrying PAN_KMOD_GROUP_CSI_HANDLER_TILER_OOM (the
 * fix this round makes) the kernel handles a tiler-heap OOM by growing the heap
 * or by asking the group's own in-stream handler to spill, and no notification
 * is sent at all. A notification therefore means the kernel gave up and
 * called term_queue_group() -- the group is gone and every completion cell it
 * owned will stay unwritten, so treating it as a fatal device state is the
 * only answer that cannot silently hang a wait.
 */
static void
kbase_kmod_csf_mark_fault(struct kbase_kmod_dev *kdev, uint8_t error_type)
{
   if (!kdev->csf_event.error) {
      /* W165: remember when the first fatal was decoded, so a waiter that
       * propagates it can report how long the fault sat unnoticed.  The
       * per-type status is filled in by the caller. */
      g_w165_fault_t = os_time_get_nano();
   }

   kdev->csf_event.error = true;
   kdev->csf_event.error_info.type = (uint32_t)error_type;
}

static void
kbase_kmod_drain_notifications(struct kbase_kmod_dev *kdev)
{
   struct pollfd pfd = {
      .fd = kdev->base.fd,
      .events = POLLIN,
   };

   /* the wait path drains notifications on every poll() wakeup, so check
    * the stall probe here as well (no-op unless an arm is on).
    */
   if (kbase_m206_arm_on() && kbase_stall_probe())
      kbase_kick_one_probe_all(kdev, "drain");

   for (unsigned i = 0; i < 8; i++) {
      int ret = poll(&pfd, 1, 0);
      if (ret <= 0 || !(pfd.revents & (POLLIN | POLLERR | POLLHUP)))
         return;

      struct base_csf_notification event;
      ssize_t rd;

      do {
         rd = read(kdev->base.fd, &event, sizeof(event));
      } while (rd < 0 && errno == EINTR);

      if (rd != (ssize_t)sizeof(event)) {
         mesa_logw("kbase: poll() said a CSF notification was ready but read() "
                   "returned %zd (%s)", rd, rd < 0 ? strerror(errno) : "short");
         return;
      }

      /* record every successfully decoded notification. */
      if (event.type != BASE_CSF_NOTIFICATION_GPU_QUEUE_GROUP_ERROR) {
         /* W149 (W147 follow-up): count only.  The non-error EVENT notification
          * arrives once per completion at a few kHz under load, and this
          * mesa_logi() was the largest single source of stdio traffic inside
          * the wait path.  The count is still reported in the session summary
          * line (`notif_other`); the command stream does not change.
          */
         if (event.type == BASE_CSF_NOTIFICATION_EVENT) {
            g_session.notif_other++;
            continue;
         }

         /* W160 (W159 step 3b): every OTHER notification type is printed field
          * by field.  The vendored header only models the group-error payload
          * (handled below), so for the remaining types the 56-byte payload is
          * printed as raw words with the unmodelled bytes named as such -- no
          * field is guessed.
          */
         const uint64_t *w = (const uint64_t *)&event;
         mesa_loge("kbase: CSF notification type=%u (EVENT=0 GROUP_ERROR=1 "
                   "CPU_QUEUE_DUMP=2 COUNT=%u) -- payload words: "
                   "%016" PRIx64 " %016" PRIx64 " %016" PRIx64 " %016" PRIx64
                   " %016" PRIx64 " %016" PRIx64 " %016" PRIx64,
                   event.type, (unsigned)BASE_CSF_NOTIFICATION_COUNT,
                   w[0], w[1], w[2], w[3], w[4], w[5], w[6]);
         if (event.type == BASE_CSF_NOTIFICATION_CPU_QUEUE_DUMP) {
            g_session.notif_cpu_dump++;
            /* Payload layout not modelled by the vendored header: the first
             * word carries the CSI index and error word for the CPU-queue
             * dump on r56, but that is *unverified* here, so it is printed as
             * a raw word rather than decoded into named fields. */
            mesa_loge("kbase: CSF CPU queue dump: word0=0x%016" PRIx64
                      " (csi/status layout unverified in this header)",
                      w[1]);
         } else {
            g_session.notif_other++;
         }
         continue;
      }

      g_session.notif_group_error++;

      const struct base_gpu_queue_group_error *error =
         &event.payload.csg_error.error;

   /* the device only becomes "faulted" for the group-error kinds that
    * really are faults. Until now `csf_event.error` was set here, before the
    * switch, so a TILER_HEAP_OOM notification -- an advisory "the heap could not
    * grow any further", carried with status 0 and no sideband address, and the
    * one kind `cs_fault_report_enable` does not gate -- marked the kbase device
    * lost. panvk then turned the next wait into VK_ERROR_DEVICE_LOST, which is
    * exactly how dEQP-VK.api.command_buffers.record_many_draws_{primary,secondary}_2
    * died ("CSF group 0 tiler heap OOM notification" immediately followed by
    * "CSF fault propagated (after drain)"). The counters below already treated
    * it as a non-fault (no g_session.faults++, no publish("FAULT")); this makes
    * the device state agree with them. The GPU-side tiler OOM handler panvk
    * records into the stream (panvk_vX_cmd_draw.c setup_tiler_oom_ctx) is the
    * designed response: the frame spills instead of the device dying.
    */
   switch (error->error_type) {
   case BASE_GPU_QUEUE_GROUP_ERROR_FATAL: {
      kbase_kmod_csf_mark_fault(kdev, error->error_type);
      g_session.faults++;
      kbase_session_publish("FAULT");
      const struct base_gpu_queue_group_error_fatal_payload *p =
         &error->payload.fatal_group;
      kdev->csf_event.error_info.status = p->status;
      kdev->csf_event.error_info.sideband = p->sideband;
      mesa_loge("kbase: CSF group %u fatal error: status 0x%08x "
                "(exception 0x%02x), sideband 0x%016" PRIx64,
                event.payload.csg_error.handle, p->status, p->status & 0xff,
                (uint64_t)p->sideband);
      if (p->sideband)
         kbase_kmod_log_fault_va(kdev, p->sideband);
      break;
   }

   case BASE_GPU_QUEUE_GROUP_QUEUE_ERROR_FATAL: {
      kbase_kmod_csf_mark_fault(kdev, error->error_type);
      g_session.faults++;
      kbase_session_publish("FAULT");
      const struct base_gpu_queue_error_fatal_payload *p =
         &error->payload.fatal_queue;
      kdev->csf_event.error_info.queue_index = p->csi_index;
      kdev->csf_event.error_info.status = p->status;
      kdev->csf_event.error_info.sideband = p->sideband;
      mesa_loge("kbase: CSF group %u CSI %u fatal error: status 0x%08x "
                "(exception 0x%02x), sideband 0x%016" PRIx64,
                event.payload.csg_error.handle, p->csi_index, p->status,
                p->status & 0xff, (uint64_t)p->sideband);
      if (p->sideband)
         kbase_kmod_log_fault_va(kdev, p->sideband);
      break;
   }

   case BASE_GPU_QUEUE_GROUP_ERROR_TIMEOUT:
      kbase_kmod_csf_mark_fault(kdev, error->error_type);
      g_session.timeouts++;
      kbase_session_publish("TIMEOUT");
      kdev->csf_event.error_info.status = 0;
      kdev->csf_event.error_info.sideband = 0;
      mesa_loge("kbase: CSF group %u progress timeout notification",
                event.payload.csg_error.handle);
      break;

   case BASE_GPU_QUEUE_GROUP_ERROR_TILER_HEAP_OOM:
      /* fatal only because the kernel has already terminated the group
       * (see kbase_kmod_csf_mark_fault()). With the group created carrying
       * PAN_KMOD_GROUP_CSI_HANDLER_TILER_OOM this notification should not be
       * reachable at all -- the heap is grown or the in-stream handler spills. */
      kbase_kmod_csf_mark_fault(kdev, error->error_type);
      kdev->csf_event.error_info.status = 0;
      kdev->csf_event.error_info.sideband = 0;
      g_session.tiler_oom++;
      mesa_logw("kbase: CSF group %u tiler heap OOM notification "
                "(the kernel terminated this group; #%u this session)",
                event.payload.csg_error.handle, g_session.tiler_oom);
      break;

   /* A *recoverable* CS_FAULT.  The vendored header predates this report: it
    * stops the enum at TILER_HEAP_OOM and calls 4 the FATAL_COUNT sentinel,
    * while the r56 kernel on this device defines 4 as
    * BASE_GPU_QUEUE_GROUP_QUEUE_ERROR_FAULT and sends exactly that (vendor
    * mali_base_csf_kernel.h).  It is also the only error kind
    * cs_fault_report_enable gates -- the one that turns an otherwise invisible
    * recoverable fault into a userspace notification, which matters here
    * because this ROM gives us no dmesg.  Its payload layout is byte-for-byte
    * the fatal_queue one (sideband, status, csi_index, has_extra,
    * trace_id0/1/task), so it decodes through the same struct.
    */
   case KBASE_GROUP_ERROR_QUEUE_FAULT: {
      kbase_kmod_csf_mark_fault(kdev, error->error_type);
      g_session.faults++;
      kbase_session_publish("FAULT");
      struct kbase_group_fault_payload p;
      memcpy(&p, &error->payload, sizeof(p));
      kdev->csf_event.error_info.queue_index = p.csi_index;
      kdev->csf_event.error_info.status = p.status;
      kdev->csf_event.error_info.sideband = p.sideband;
      mesa_loge("kbase: CSF group %u CSI %u recoverable fault: status "
                "0x%08x (exception 0x%02x, data 0x%06x), sideband "
                "0x%016" PRIx64,
                event.payload.csg_error.handle, p.csi_index, p.status,
                p.status & 0xff, p.status >> 8, (uint64_t)p.sideband);
      if (p.sideband)
         kbase_kmod_log_fault_va(kdev, p.sideband);
      if (p.has_extra) {
         mesa_loge("kbase:   exception trace: id0 0x%08x id1 0x%08x "
                   "task 0x%08x", p.trace_id0, p.trace_id1, p.trace_task);
      }
      break;
   }

   default:
      mesa_logw("kbase: CSF group %u unknown error type %u",
                event.payload.csg_error.handle, error->error_type);
      break;
   }
   }
}

static uint64_t
kbase_user_io_read64(const void *user_io, uint64_t page_offset,
                     uint64_t reg_offset)
{
   const uint8_t *p = (const uint8_t *)user_io + page_offset + reg_offset;
   uint32_t lo, hi;

   /* The registers are 64-bit but documented as safe to touch 32 bits at a
    * time at init time; on the read path a torn value would only ever make us
    * report a slightly stale extract offset, so read low then high.
    */
   memcpy(&lo, p, sizeof(lo));
   memcpy(&hi, p + sizeof(lo), sizeof(hi));
   return ((uint64_t)hi << 32) | lo;
}

static uint32_t
kbase_user_io_read32(const void *user_io, uint64_t page_offset,
                     uint64_t reg_offset)
{
   uint32_t v;
   memcpy(&v, (const uint8_t *)user_io + page_offset + reg_offset, sizeof(v));
   return v;
}

static int
kbase_kmod_group_get_state(struct pan_kmod_dev *dev, uint32_t group_handle,
                           uint32_t *state, struct pan_kmod_group_error *error)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   struct kbase_kmod_group *g = kbase_group_find(kdev, group_handle);

   if (!g) {
      mesa_loge("kbase: group_get_state: unknown group handle %u", group_handle);
      return -1;
   }

   if (error)
      error->type = PAN_KMOD_GROUP_ERROR_NONE;

   /* this is the other place a stall becomes visible -- panvk polls the
    * group state while it waits for a fence, so the 5 ms stall probe runs here
    * too (no-op unless PANVK_KBASE_STALL_PROBE is on).
    */
   if (kbase_m206_arm_on() && kbase_stall_probe())
      kbase_kick_one_probe_group(g, "get_state");

   /* 1. Drain any pending CSF notification.  This is the only place faults
    * reach userspace: the user output page has no fault registers.
    */
   kbase_kmod_drain_notifications(kdev);

   *state = 0;

   if (kdev->csf_event.error) {
      *state |= PAN_KMOD_GROUP_STATE_FATAL_FAULT;
      if (error)
         *error = kdev->csf_event.error_info;
   }

   /* 2. Progress from the queue's user output page: CS_EXTRACT at 0x00 and
    * CS_ACTIVE at 0x08.  These are diagnostics, not error states -- folding
    * "the CS is running" into the bitmask would make panvk report
    * VK_ERROR_DEVICE_LOST on a healthy queue.
    */
   /* (1c): this dump ran on every submission (3 queues x 1 per submit) and
    * its four user-io reads exist only to be printed, so both the reads and the
    * line are behind PANVK_KBASE_TRACE now.
    */
   if (kbase_trace()) {
      for (unsigned i = 0; i < g->queue_count; i++) {
         if (!g->queues[i].user_io)
            continue;

         const uint64_t extract =
            kbase_user_io_read64(g->queues[i].user_io,
                                 KBASE_USER_IO_OUTPUT_OFFSET +
                                    g->queues[i].user_io_blk,
                                 CS_EXTRACT_LO);
         const uint32_t active =
            kbase_user_io_read32(g->queues[i].user_io,
                                 KBASE_USER_IO_OUTPUT_OFFSET +
                                    g->queues[i].user_io_blk,
                                 CS_ACTIVE);
         const uint64_t insert =
            kbase_user_io_read64(g->queues[i].user_io,
                                 KBASE_USER_IO_INPUT_OFFSET +
                                    g->queues[i].user_io_blk,
                                 CS_INSERT_LO);
         const uint64_t extract_init =
            kbase_user_io_read64(g->queues[i].user_io, KBASE_USER_IO_INPUT_OFFSET,
                                 CS_EXTRACT_INIT_LO);

         mesa_logd("kbase: group %u queue %u: CS_EXTRACT=%" PRIu64
                   " CS_ACTIVE=0x%08x (hw_active=%u) CS_INSERT=%" PRIu64
                   " CS_EXTRACT_INIT=%" PRIu64,
                   group_handle, i, extract, active, active & 1, insert,
                   extract_init);
      }
   }

   return 0;
}

static int
kbase_kmod_tiler_heap_create(struct pan_kmod_dev *dev,
                             const struct pan_kmod_tiler_heap_create_info *info,
                             struct pan_kmod_tiler_heap_out *out)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   unsigned slot;

   for (slot = 0; slot < KBASE_MAX_TILER_HEAPS; slot++) {
      if (!kdev->tiler_heaps[slot].used)
         break;
   }

   if (slot == KBASE_MAX_TILER_HEAPS) {
      mesa_loge("kbase: out of tiler heap slots (max %u)", KBASE_MAX_TILER_HEAPS);
      return -1;
   }

   /* W56: use the modern (24 B) layout FIRST, because it is the only one that
    * carries buf_desc_va -- the buffer descriptor GPU VA kbase needs to enable
    * hardware tiler-heap reclaim.  The 16 B _1_13 layout is accepted by this
    * kernel (it always was, which is why we used it) but with buf_desc_va == 0
    * kbase's own source says:
    *
    * "Skip HW reclaim scan, (disabled: buffer descriptor 0x0)"
    *
    * i.e. chunks are never reclaimed, the heap walks up to max_chunks and the
    * firmware then has to stall the tiler waiting for fragments to release
    * chunks -- which is the wait cycle W55/W56 measured.  The closed vendor blob
    * uses the 24 B layout (probe/for-review/W11-report.md), so the kernel
    * supports it.
    */
   union kbase_ioctl_cs_tiler_heap_init modern = {0};
   modern.in.chunk_size = info->chunk_size;
   modern.in.initial_chunks = info->initial_chunk_count;
   modern.in.max_chunks = info->max_chunks;
   modern.in.target_in_flight = (uint16_t)info->target_in_flight;
   modern.in.group_id = 0;
   modern.in.buf_desc_va = info->buf_desc_va;

   if (!ioctl(dev->fd, KBASE_IOCTL_CS_TILER_HEAP_INIT, &modern)) {
      mesa_logi("kbase: CS_TILER_HEAP_INIT (24 B, buf_desc_va=0x%" PRIx64 ") ok",
                (uint64_t)info->buf_desc_va);
      out->heap_ctx_va = modern.out.gpu_heap_va;
      out->first_chunk_va = modern.out.first_chunk_va;
   } else {
      const int saved_errno = errno;

      union kbase_ioctl_cs_tiler_heap_init_1_13 thc = {0};
      thc.in.chunk_size = info->chunk_size;
      thc.in.initial_chunks = info->initial_chunk_count;
      thc.in.max_chunks = info->max_chunks;
      thc.in.target_in_flight = (uint16_t)info->target_in_flight;
      thc.in.group_id = 0;

      int ret = ioctl(dev->fd, KBASE_IOCTL_CS_TILER_HEAP_INIT_1_13, &thc);

      mesa_logw("kbase: CS_TILER_HEAP_INIT (24 B) -> %s; 16 B fallback -> %s",
                strerror(saved_errno), ret ? strerror(errno) : "ok");

      if (ret)
         return -1;

      out->heap_ctx_va = thc.out.gpu_heap_va;
      out->first_chunk_va = thc.out.first_chunk_va;
   }

   kdev->tiler_heaps[slot].used = true;
   kdev->tiler_heaps[slot].heap_va = out->heap_ctx_va;
   out->handle = slot + 1; /* 0 means "no handle" */

   mesa_logi("kbase: tiler heap %u: ctx @0x%" PRIx64 ", first chunk @0x%" PRIx64,
             out->handle, (uint64_t)out->heap_ctx_va, (uint64_t)out->first_chunk_va);

   return 0;
}

static void
kbase_kmod_tiler_heap_destroy(struct pan_kmod_dev *dev, uint32_t handle)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);

   if (handle == 0 || handle > KBASE_MAX_TILER_HEAPS ||
       !kdev->tiler_heaps[handle - 1].used) {
      mesa_loge("kbase: tiler_heap_destroy: bad handle %u", handle);
      return;
   }

   struct kbase_ioctl_cs_tiler_heap_term term = {
      .gpu_heap_va = kdev->tiler_heaps[handle - 1].heap_va,
   };

   if (ioctl(dev->fd, KBASE_IOCTL_CS_TILER_HEAP_TERM, &term))
      mesa_loge("kbase: CS_TILER_HEAP_TERM(0x%" PRIx64 ") failed: %s",
                (uint64_t)term.gpu_heap_va, strerror(errno));
   else
      mesa_logi("kbase: tiler heap %u terminated (ctx @0x%" PRIx64 ")", handle,
                (uint64_t)term.gpu_heap_va);

   kdev->tiler_heaps[handle - 1].used = false;
}

#ifdef PANVK_KBASE_DIAG
/* the live-BO lookup the frame capture needs... */
static bool
kbase_kmod_bo_va_is_live(struct pan_kmod_dev *dev, uint64_t va)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);

   for (uint32_t h = 1; h <= kdev->next_bo_handle; h++) {
      struct pan_kmod_bo **slot = util_sparse_array_get(&dev->handle_to_bo.array, h);

      if (!slot || !*slot)
         continue;

      const uint64_t base = kbase_kmod_bo_gpu_va(to_kbase_kmod_bo(*slot));

      if (va >= base && va < base + (*slot)->size)
         return true;
   }
   return false;
}

/* The frame capture reads descriptors the GPU fetches -- a texture
 * descriptor's `Surfaces` pointer and the plane descriptor it points at --
 * and it only knows them by device VA.  This is the translation back to a
 * CPU address, plus the mapping the caller has to release (bo_mmap hands out
 * a fresh, caller-owned mapping).
 *
 * Note the mapping is not necessarily at the VA: a FIXABLE BO's VA comes from
 * the kernel's FIXED_VA region, so `*off` is what turns the returned base into
 * the address of `va`.  Read-only, and only compiled into the diagnostic
 * build. */
void *
kbase_kmod_bo_map_va(struct pan_kmod_dev *dev, uint64_t va, uint64_t size,
                     uint64_t *off, uint64_t *map_size)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);

   if (size == 0)
      size = 1;

   for (uint32_t h = 1; h <= kdev->next_bo_handle; h++) {
      struct pan_kmod_bo **slot = util_sparse_array_get(&dev->handle_to_bo.array, h);
      struct pan_kmod_bo *bo;
      uint64_t base;
      void *cpu;

      if (!slot || !*slot)
         continue;

      bo = *slot;
      base = kbase_kmod_bo_gpu_va(to_kbase_kmod_bo(bo));
      if (va < base || va + size > base + bo->size)
         continue;

      cpu = kbase_kmod_bo_mmap(bo, PROT_READ, MAP_SHARED, NULL);
      if (cpu == MAP_FAILED)
         return MAP_FAILED;

      *off = va - base;
      *map_size = bo->size;
      return cpu;
   }
   return NULL;
}
#endif /* PANVK_KBASE_DIAG */

const struct pan_kmod_ops kbase_kmod_ops = {
   .dev_create = kbase_kmod_dev_create,
   .dev_destroy = kbase_kmod_dev_destroy,
   .dev_query_user_va_range = kbase_kmod_dev_query_user_va_range,
   .bo_alloc = kbase_kmod_bo_alloc,
   .bo_free = kbase_kmod_bo_free,
   .bo_import = kbase_kmod_bo_import,
   .bo_import_fd = kbase_kmod_bo_import_fd,
   .bo_export = kbase_kmod_bo_export,
   .bo_get_mmap_offset = kbase_kmod_bo_get_mmap_offset,
   .bo_mmap = kbase_kmod_bo_mmap,
   .bo_munmap = kbase_kmod_bo_munmap,
   .flush_bo_map_syncs = kbase_kmod_flush_bo_map_syncs,
   .bo_wait = kbase_kmod_bo_wait,
   .bo_make_evictable = kbase_kmod_bo_make_evictable,
   .bo_make_unevictable = kbase_kmod_bo_make_unevictable,
   .vm_create = kbase_kmod_vm_create,
   .vm_destroy = kbase_kmod_vm_destroy,
   .vm_bind = kbase_kmod_vm_bind,
   .vm_query_state = kbase_kmod_vm_query_state,
   .query_timestamp = kbase_kmod_query_timestamp,
   .bo_set_label = kbase_kmod_bo_set_label,
   .dev_query_csif_info = kbase_kmod_dev_query_csif_info,
   .dev_query_flush_id = kbase_kmod_dev_query_flush_id,
   .cs_event_signal = kbase_kmod_cs_event_signal,
   .group_queue_preload = kbase_kmod_group_queue_preload,
   .group_queue_sync = kbase_kmod_group_queue_sync,
   .group_create = kbase_kmod_group_create,
   .group_destroy = kbase_kmod_group_destroy,
   .group_submit = kbase_kmod_group_submit,
   .group_get_state = kbase_kmod_group_get_state,
   .tiler_heap_create = kbase_kmod_tiler_heap_create,
   .tiler_heap_destroy = kbase_kmod_tiler_heap_destroy,
   .alias_create = kbase_kmod_alias_create,
   .alias_destroy = kbase_kmod_alias_destroy,
#ifdef PANVK_KBASE_DIAG
   .bo_va_is_live = kbase_kmod_bo_va_is_live,
#endif
};

/* W66: decode the three fields of a wrapper stream -- the CALL's target and
 * length, and the completion value the tail writes -- straight out of the bytes.
 * Used to compare "what panvk generated" against "what the backend copied into
 * the ring" for the same submission, which is the cheapest way to tell a
 * generation bug from a copy/overwrite bug.  Host-side only.
 */
static void
kbase_w66_decode_wrapper(const uint8_t *buf, uint32_t len,
                         uint64_t *call_target, uint32_t *call_len,
                         uint64_t *completion, bool *have_call,
                         uint64_t *sync_address)
{
   /* W67: track the immediate written into every register (the wrapper loads its
    * CALL operands and its sync operands with MOVE48/MOVE32 right before use) and
    * do NOT stop at the CALL -- the tail's SYNC_SET64 lives *after* it, and that
    * is where the completion value comes from.  Field layout from
    * src/panfrost/genxml/v10.xml: CALL{Length[32:40],Address[40:48]},
    * SYNC_*{Data[32:40],Address[40:48]}.
    */
   uint64_t regs[128] = { 0 };

   *call_target = 0;
   *call_len = 0;
   *completion = 0;
   *have_call = false;
   *sync_address = 0;

   for (uint32_t off = 0; off + 8 <= len; off += 8) {
      uint64_t word;
      unsigned op;

      memcpy(&word, buf + off, sizeof(word));
      op = (unsigned)((word >> 56) & 0xff);

      switch (op) {
      case 1: /* MOVE48 */
         regs[(word >> 48) & 0xff] = word & 0xffffffffffffull;
         break;
      case 2: /* MOVE32 */
         regs[(word >> 48) & 0xff] = word & 0xffffffffu;
         break;
      case 32: /* CALL */
         *have_call = true;
         *call_target = regs[(word >> 40) & 0xff];
         *call_len = (uint32_t)regs[(word >> 32) & 0xff];
         break;
      case 51: /* SYNC_ADD64 */
      case 52: /* SYNC_SET64 */
         *completion = regs[(word >> 32) & 0xff];
         *sync_address = regs[(word >> 40) & 0xff];
         break;
      default:
         break;
      }
   }
}

/* --- W66: stall forensics and the two cheap wakeups ------------------------
 *
 * The W65A signature: at a completion stall every started queue sits at
 * CS_EXTRACT = CS_INSERT - one whole stream, the completion object is one signal
 * short, and the final CS_INSERT value *was* kicked.  The firmware never started
 * consuming the last published stream.  That is not a deadlock inside the stream
 * (the fetch pointer would be inside it), it is "the publication was not seen".
 *
 * kbase r5x handles KBASE_IOCTL_CS_QUEUE_KICK asynchronously: the ioctl only
 * queues the kick on pending_gpuq_kick_queues[] and signals the scheduler
 * kthread; the kthread calls kbase_csf_process_queue_kick() ->
 * kbase_csf_scheduler_queue_start(), which rings the *user doorbell* only when
 * the group is already on a slot and the queue was already enabled.  Otherwise
 * the group has to be slotted in first.  Both an ordering problem on our side
 * (CS_INSERT not yet visible to the firmware) and a lost doorbell in that window
 * are consistent with the signature, so the probe below discriminates them from
 * "the firmware is stuck" without touching the stream:
 *
 * step 1  KBASE_IOCTL_CS_EVENT_SIGNAL, observe CS_EXTRACT for 1 s
 * step 2  one more KBASE_IOCTL_CS_QUEUE_KICK per queue with unextracted bytes,
 * observe CS_EXTRACT for 1 s
 *
 * Returns 1 (event signal moved it), 2 (re-kick moved it), 0 (neither).
 */

static uint64_t
kbase_queue_extract(const struct kbase_kmod_queue *q)
{
   return kbase_ring_extract(q->user_io, q->user_io_blk);
}

static uint32_t
kbase_queue_active(const struct kbase_kmod_queue *q)
{
   return kbase_user_io_read32(q->user_io,
                               KBASE_USER_IO_OUTPUT_OFFSET + q->user_io_blk,
                               CS_ACTIVE);
}

static uint64_t
kbase_queue_sync_value(const struct kbase_kmod_group *g, unsigned index)
{
   const volatile uint64_t *p =
      (const volatile uint64_t *)((const uint8_t *)g->sync_obj.host +
                                  (uint64_t)index * 16);

   return *p;
}

/* Dump the bytes the firmware has not consumed yet, in ring order, and say
 * whether CS_EXTRACT sits before the start of the last stream or inside it.
 */
static bool
kbase_dump_unconsumed_stream(const struct kbase_kmod_queue *q, unsigned index)
{
   const uint64_t pending = q->insert - kbase_queue_extract(q);
   const uint64_t off = kbase_queue_extract(q) % q->size;
   char hex[3 * 64 + 1];
   char ops[8 * 20 + 1];
   uint64_t copied = 0, i;
   unsigned hx = 0, ox = 0;
   bool inside = false;

   if (pending == 0)
      return false;

   const uint64_t n = pending < 64 ? pending : 64;

   for (i = 0; i < n; i++) {
      const uint8_t b =
         ((const uint8_t *)q->host)[(off + i) % q->size];

      hx += snprintf(hex + hx, sizeof(hex) - hx, "%02x", b);
      copied++;
   }
   hex[hx] = '\0';

   /* One opcode per 8-byte word (the CS ISA is little-endian; the opcode is the
    * top byte), which is enough to see the tail's SYNC_ADD64 (0x33) and any
    * SYNC_WAIT64 (0x35) / WAIT (0x03) the stream starts with.
    */
   for (i = 0; i + 8 <= n && ox + 8 < sizeof(ops); i += 8) {
      uint64_t w = 0;
      unsigned k;

      for (k = 0; k < 8; k++)
         w |= (uint64_t)((const uint8_t *)q->host)[(off + i + k) % q->size] << (8 * k);
      ox += snprintf(ops + ox, sizeof(ops) - ox, "%02x ",
                     (unsigned)((w >> 56) & 0xff));
   }
   ops[ox] = '\0';

   if (q->last_stream_size) {
      const uint64_t in_stream =
         (kbase_queue_extract(q) + q->size - q->last_stream_off) % q->size;

      /* W94: "inside" is measured against the *published* extent, which
       * includes the zero padding.
       */
      inside = in_stream < q->last_stream_publish_size;
   }

   mesa_loge("kbase: W66 ring queue %u: extract=%" PRIu64 " insert=%" PRIu64
             " pending=%" PRIu64 " bytes at ring offset %" PRIu64
             " (last stream: off %" PRIu64 " size %u published %u) -> "
             "CS_EXTRACT is %s the last stream",
             index, kbase_queue_extract(q), q->insert, pending, off,
             q->last_stream_off, q->last_stream_size,
             q->last_stream_publish_size,
             inside ? "INSIDE" : "BEFORE");
   mesa_loge("kbase: W66 unconsumed bytes (%" PRIu64 " of %" PRIu64
             " shown): %s", copied, pending, hex);
   mesa_loge("kbase: W66 unconsumed opcodes (top byte per 8-byte word): %s",
             ops);

   return inside;
}

/* Poll every queue's CS_EXTRACT for up to `ms`; return how many moved. */
static unsigned
kbase_stall_observe(struct pan_kmod_dev *dev, uint64_t *extract_before,
                    unsigned *queue_count, unsigned ms)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   unsigned moved = 0, elapsed = 0, i = 0;

   for (unsigned gi = 0; gi < KBASE_MAX_GROUPS; gi++) {
      const struct kbase_kmod_group *g = &kdev->groups[gi];

      if (!g->used)
         continue;
      for (unsigned qi = 0; qi < g->queue_count; qi++, i++)
         extract_before[i] = kbase_queue_extract(&g->queues[qi]);
   }
   *queue_count = i;

   do {
      usleep(50000);
      elapsed += 50;

      i = 0;
      for (unsigned gi = 0; gi < KBASE_MAX_GROUPS; gi++) {
         const struct kbase_kmod_group *g = &kdev->groups[gi];

         if (!g->used)
            continue;
         for (unsigned qi = 0; qi < g->queue_count; qi++, i++) {
            if (kbase_queue_extract(&g->queues[qi]) != extract_before[i])
               moved++;
         }
      }
      if (moved)
         break;
   } while (elapsed < ms);

   return moved;
}

int
pan_kmod_kbase_stall_probe(struct pan_kmod_dev *dev)
{
   struct kbase_kmod_dev *kdev = to_kbase_kmod_dev(dev);
   uint64_t extract_before[KBASE_MAX_GROUPS * PAN_KMOD_MAX_QUEUES_PER_GROUP];
   unsigned queue_count = 0, unextracted = 0, moved, i;
   uint64_t sync_stale[KBASE_MAX_GROUPS * PAN_KMOD_MAX_QUEUES_PER_GROUP];
   const uint64_t t0 = os_time_get_nano();
   int rc, err = 0;

   mesa_loge("kbase: W66 STALL PROBE -- KICK was accepted for every published "
             "INSERT; checking whether the firmware ever saw the last one");

   /* W67: full ring dump per queue, plus the live [extract, insert) window, so the
    * offline wait analysis has the real bytes instead of a reconstruction.
    */
   {
      const char *dir = "/tmp/kbase-streams";
      char path[256];
      os_mkdir(dir, 0700);

      for (unsigned gi = 0; gi < KBASE_MAX_GROUPS; gi++) {
         const struct kbase_kmod_group *g = &kdev->groups[gi];

         if (!g->used)
            continue;
         for (unsigned qi = 0; qi < g->queue_count; qi++) {
            const struct kbase_kmod_queue *q = &g->queues[qi];
            const uint64_t ex = kbase_queue_extract(q);
            FILE *f;

            snprintf(path, sizeof(path), "%s/stall-ring-sq%u.bin", dir, qi);
            f = fopen(path, "wb");
            if (f) {
               fwrite(q->host, 1, q->size, f);
               fclose(f);
               mesa_loge("kbase: W66 ring dump queue %u -> %s (%" PRIu64 " B)",
                         qi, path, q->size);
            }

            snprintf(path, sizeof(path), "%s/stall-live-sq%u.bin", dir, qi);
            f = fopen(path, "wb");
            if (f) {
               const uint64_t pending = q->insert - ex;

               for (uint64_t k = 0; k < pending; k++)
                  fputc(((const uint8_t *)q->host)[(ex % q->size + k) % q->size],
                        f);
               fclose(f);
               mesa_loge("kbase: W66 live dump queue %u -> %s (%" PRIu64
                         " B from extract=%" PRIu64 " insert=%" PRIu64 ")",
                         qi, path, pending, ex, q->insert);
            }
         }
      }
   }

   i = 0;
   for (unsigned gi = 0; gi < KBASE_MAX_GROUPS; gi++) {
      const struct kbase_kmod_group *g = &kdev->groups[gi];

      if (!g->used)
         continue;
      for (unsigned qi = 0; qi < g->queue_count; qi++, i++) {
         const struct kbase_kmod_queue *q = &g->queues[qi];
         const uint64_t ex = kbase_queue_extract(q);

         /* The breadcrumb slot is the *execution* witness (it is written by an
          * instruction), while CS_EXTRACT is the fetch pointer and can run
          * ahead.  The wrapper writes, in order:
          * 10 (prologue entered), 20 (FLUSH_CACHE2 issued), 30 (the flush WAIT
          * returned), 900 (the CALL returned), 800/850 (the post-CALL WAIT(all)
          * bracket).  So this one number says where the CS actually is.
          */
         uint64_t crumb = 0;

         memcpy(&crumb,
                (const uint8_t *)g->sync_obj.host + 2048 +
                   (uint64_t)qi * 16,
                sizeof(crumb));

         mesa_loge("kbase: W66 group %u queue %u: INSERT=%" PRIu64
                   " EXTRACT=%" PRIu64 " pending=%" PRIu64 " ACTIVE=0x%08x "
                   "sync=%" PRIu64 " crumb=%" PRIu64
                   " (10=prologue,20=flush issued,30=flush WAIT returned,"
                   "900=CALL returned,800/850=post-CALL)",
                   g->handle, qi, q->insert, ex, q->insert - ex,
                   kbase_queue_active(q), kbase_queue_sync_value(g, qi),
                   crumb);
         if (kbase_dump_unconsumed_stream(q, qi))
            unextracted++;
         else if (q->insert > ex)
            unextracted++;
         extract_before[i] = ex;
         sync_stale[i] = kbase_queue_sync_value(g, qi);
      }
   }
   queue_count = i;
   (void)sync_stale;

   if (!unextracted) {
      mesa_loge("kbase: W66 no unextracted bytes in any queue -- the stall is "
                "not this signature");
      return 0;
   }

   /* Step 1: the CPU->firmware event channel. */
   errno = 0;
   rc = pan_kmod_ioctl(dev->fd, KBASE_IOCTL_CS_EVENT_SIGNAL, NULL);
   err = errno;
   moved = kbase_stall_observe(dev, extract_before, &queue_count, 1000);
   mesa_loge("kbase: W66 step 1 CS_EVENT_SIGNAL rc=%d (%s) at +%" PRIu64
             " ms -> %u queue(s) advanced CS_EXTRACT in 1 s",
             rc, rc ? strerror(err) : "ok",
             (uint64_t)((os_time_get_nano() - t0) / 1000000), moved);
   if (moved)
      return 1;

   /* Step 2: publish the same bytes again with one more KICK per queue. */
   for (unsigned gi = 0; gi < KBASE_MAX_GROUPS; gi++) {
      const struct kbase_kmod_group *g = &kdev->groups[gi];

      if (!g->used)
         continue;
      for (unsigned qi = 0; qi < g->queue_count; qi++) {
         const struct kbase_kmod_queue *q = &g->queues[qi];
         struct kbase_ioctl_cs_queue_kick kick = { .buffer_gpu_addr = q->va };

         if (q->insert <= kbase_queue_extract(q))
            continue;

         errno = 0;
         rc = pan_kmod_ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_KICK, &kick);
         err = errno;
         mesa_loge("kbase: W66 step 2 re-KICK queue %u (INSERT=%" PRIu64
                   ") rc=%d (%s) at +%" PRIu64 " ms",
                   qi, q->insert, rc, rc ? strerror(err) : "ok",
                   (uint64_t)((os_time_get_nano() - t0) / 1000000));
      }
   }

   moved = kbase_stall_observe(dev, extract_before, &queue_count, 1000);
   mesa_loge("kbase: W66 step 2 re-KICK -> %u queue(s) advanced CS_EXTRACT in "
             "1 s (%s)", moved,
             moved ? "PUBLICATION WAS NOT SEEN -- memory order or lost doorbell"
                   : "still stuck -- firmware-side");

   return moved ? 2 : 0;
}

void
pan_kmod_dev_drain_notifications(struct pan_kmod_dev *dev)
{
   kbase_kmod_drain_notifications(to_kbase_kmod_dev(dev));
}


#ifdef PANVK_KBASE_DIAG
/* ==========================================================================
 * step 1d: the CPU<->GPU clock correlation and the line printer.
 * Appended at the end of this file on purpose (see panvk_physical_device.h):
 * with the switch off not one line moves.
 * ========================================================================== */
void panvk_kbase_diag_cpu_line(char *buf, size_t len); /* panvk_physical_device.c */

static int64_t g_m412_cg_off_ns;
static bool g_m412_cg_valid;
static uint64_t g_m412_cg_spread_us;
static int g_m412_cg_fd = -1;
static uint64_t g_m412_cg_refresh_ns;

/* One correlation sample: KBASE_IOCTL_GET_CPU_GPU_TIMEINFO returns the kernel's
 * monotonic clock and the GPU timestamp from one call.  `cpu_ns = gpu_ns + off`.
 * The request flags are the vendored UAPI's (mali_base_kernel.h). */
#define KBASE_TL_TIMEINFO_MONOTONIC     (1U << 0)
#define KBASE_TL_TIMEINFO_TIMESTAMP     (1U << 1)
#define KBASE_TL_TIMEINFO_CYCLE_COUNTER (1U << 2)

static bool
m412_cg_one(int fd, int64_t *off)
{
   union kbase_ioctl_get_cpu_gpu_timeinfo ti = {
      .in = { .request_flags = KBASE_TL_TIMEINFO_MONOTONIC |
                               KBASE_TL_TIMEINFO_TIMESTAMP },
   };

   if (fd < 0 || ioctl(fd, KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti) != 0 ||
       ti.out.timestamp == 0)
      return false;
   *off = (int64_t)((uint64_t)ti.out.sec * 1000000000ull +
                    (uint64_t)ti.out.nsec) -
          (int64_t)ti.out.timestamp;
   return true;
}

/* Called once per 5 s tick from the diagnostic thread.  Two samples 1 ms apart
 * give the correlation's own short-term spread (`sp`). */
void
kbase_m412_sample_cg(int fd)
{
   int64_t a = 0, b = 0;

   if (!m412_cg_one(fd, &a))
      return; /* keep the previous offset; the histogram counts a miss */
   g_m412_cg_fd = fd;
   os_time_sleep(1000);
   if (!m412_cg_one(fd, &b))
      b = a;

   __atomic_store_n(&g_m412_cg_off_ns, a, __ATOMIC_RELAXED);
   __atomic_store_n(&g_m412_cg_spread_us,
                    (uint64_t)(b > a ? b - a : a - b) / 1000, __ATOMIC_RELAXED);
   __atomic_store_n(&g_m412_cg_refresh_ns,
                    os_time_get_nano() + 10000000ull, __ATOMIC_RELAXED);
   __atomic_store_n(&g_m412_cg_valid, true, __ATOMIC_RELAXED);
}

/* The two clocks are different domains: measured on this device the offset moves
 * by ~200 us between two ticks (5 s), i.e. ~40 ppm, which is 4x the histogram's
 * first bucket.  A once-per-tick offset would therefore smear the histogram, so
 * the wait path refreshes it here -- but at most once every 10 ms (one ioctl is
 * ~1.5 us, so <= 100/s, ~0.02% of a CPU), which keeps the offset a sample is
 * compared against younger than 10 ms (< 0.5 us of drift).  Called from the tick
 * as well; the rate limit makes that free. */
bool
pan_kmod_kbase_diag_cg_offset(int64_t *offset_ns)
{
   const uint64_t now = os_time_get_nano();
   const int fd = g_m412_cg_fd;

   if (now >= __atomic_load_n(&g_m412_cg_refresh_ns, __ATOMIC_RELAXED)) {
      int64_t off = 0;

      if (m412_cg_one(fd, &off))
         __atomic_store_n(&g_m412_cg_off_ns, off, __ATOMIC_RELAXED);
      __atomic_store_n(&g_m412_cg_refresh_ns, now + 10000000ull,
                       __ATOMIC_RELAXED);
   }
   *offset_ns = __atomic_load_n(&g_m412_cg_off_ns, __ATOMIC_RELAXED);
   return __atomic_load_n(&g_m412_cg_valid, __ATOMIC_RELAXED);
}

uint64_t
pan_kmod_kbase_diag_cg_spread_us(void)
{
   return __atomic_load_n(&g_m412_cg_spread_us, __ATOMIC_RELAXED);
}

/* The tick prints the line right after the one; everything after
 * the elapsed seconds comes from panvk (the counters are process-global). */
void
kbase_m412_cpu_line(uint64_t t)
{
   char body[512];

   panvk_kbase_diag_cpu_line(body, sizeof(body));
   M403_LOGE("DIAG CPU t=%" PRIu64 "s %s", t, body);
}
#endif /* PANVK_KBASE_DIAG */




#ifdef PANVK_KBASE_DIAG
/* ==========================================================================
 * step 2: the ` DIAG SUBMITLAT` line printer.
 * Appended at the end of this file on purpose (see kbase_kmod.h): with the
 * switch off not one line moves. The counters are process-global and live in
 * panvk_physical_device.c, where the CPU<->GPU clock correlation is.
 * ========================================================================== */
void panvk_kbase_diag_submitlat_line(char *buf, size_t len); /* panvk_physical_device.c */

void
kbase_m413_cpu_line(uint64_t t)
{
   char body[512];

   panvk_kbase_diag_submitlat_line(body, sizeof(body));
   M403_LOGE("DIAG SUBMITLAT t=%" PRIu64 "s %s", t, body);
}

/* the `PANVK-DIAG SUBMIT` line -- where one vkQueueSubmit's time goes.
 * The body is built in panvk (the counters live next to the API entry hooks);
 * this is only the printer, same direction as the two lines above. */
void panvk_kbase_diag_submit_line(char *buf, size_t len); /* panvk_physical_device.c */

void
kbase_m419_submit_line(uint64_t t)
{
   char body[1024];

   panvk_kbase_diag_submit_line(body, sizeof(body));
   M403_LOGE("PANVK-DIAG SUBMIT t=%" PRIu64 "s %s", t, body);
}
#endif /* PANVK_KBASE_DIAG */


/* ==========================================================================
 * the GPU clock/occupancy sample for the 5 s line and for the pass
 * window's two endpoints.
 *
 * KBASE_IOCTL_GET_CPU_GPU_TIMEINFO's cycle counter is the only hardware
 * utilisation signal this kernel version exposes without the hwcnt reader.
 * The ioctl is answered only after the driver's own VERSION_CHECK + SET_FLAGS
 * handshake (which the submit path performs on first use, see the MEM_ALLOC
 * notes) -- the EPERM the previous round saw came from a standalone tool that
 * skipped that order, not from a permission boundary.
 *
 * The counter is a 32-bit GPU clock: an average over a tick is meaningful only
 * while the unit stayed powered. A power-down makes the delta go backwards
 * (reported as "reset") or wrap, so those samples are marked, never averaged.
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG
#include "kbase-uapi/gpu/arm/midgard/mali_kbase_ioctl.h"

#define M422C_HW_SAMPLES 256
/* Anything above this is a power-cycle artefact, not a clock (the device's
 * documented maximum is 854.4 MHz). */
#define M422C_HW_MAX_MHZ_X10 20000u

static struct {
   int fd;
   bool have;
   uint64_t last_cycles;
   uint64_t last_ns;
   /* one ring of every sample, so the pass dump can print the ones that
    * bracket its window */
   struct m422c_hw_sample {
      uint64_t t_ns;
      uint32_t mhz_x10;
      uint8_t state; /* 0 = ok, 1 = reset/backwards, 2 = first */
   } ring[M422C_HW_SAMPLES];
   uint32_t n;
   uint32_t last_mhz_x10;
   uint32_t last_state;
} g_m422c_hw = { .fd = -1 };

static const char *
m422c_hw_state_name(unsigned s)
{
   return s == 0 ? "ok" : (s == 1 ? "reset" : "first");
}

static void
m422c_hw_sample(int fd)
{
   union kbase_ioctl_get_cpu_gpu_timeinfo ti = {
      .in = { .request_flags = KBASE_TL_TIMEINFO_MONOTONIC |
                               KBASE_TL_TIMEINFO_CYCLE_COUNTER },
   };
   const uint64_t now = os_time_get_nano();

   if (fd < 0 || ioctl(fd, KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti) != 0)
      return;

   const uint64_t cyc = ti.out.cycle_counter;
   uint32_t mhz_x10 = 0;
   uint8_t state = 2;

   if (g_m422c_hw.have && now > g_m422c_hw.last_ns) {
      const uint64_t dn = now - g_m422c_hw.last_ns;
      /* The counter is 32-bit and free-running while the unit is powered: at
       * ~850 MHz it wraps every ~5 s, i.e. on nearly every 5 s tick, so a
       * reading that "went backwards" is a wrap, not a power cycle.  A real
       * power cycle shows up as a delta that is still implausible after the
       * wrap correction. */
      const uint64_t dc = cyc >= g_m422c_hw.last_cycles
                             ? cyc - g_m422c_hw.last_cycles
                             : (uint64_t)(uint32_t)(cyc - g_m422c_hw.last_cycles);
      const uint32_t m = (uint32_t)((dc * 10000ull) / dn);

      if (m <= M422C_HW_MAX_MHZ_X10) {
         mhz_x10 = m;
         state = 0;
      } else {
         state = 1;
      }
   } else if (g_m422c_hw.have) {
      state = 1;
   }
   g_m422c_hw.last_cycles = cyc;
   g_m422c_hw.last_ns = now;
   g_m422c_hw.have = true;
   g_m422c_hw.last_mhz_x10 = mhz_x10;
   g_m422c_hw.last_state = state;
   g_m422c_hw.fd = fd;

   g_m422c_hw.ring[g_m422c_hw.n % M422C_HW_SAMPLES] =
      (struct m422c_hw_sample){ now, mhz_x10, state };
   g_m422c_hw.n++;
}

void
kbase_m422c_hw_tick(int fd)
{
   m422c_hw_sample(fd);
}

/* Called from the pass dump for the window's two endpoints. */
void
kbase_m422c_hw_now(void)
{
   m422c_hw_sample(g_m422c_hw.fd);
}

void
kbase_m422c_hw_append(char *buf, size_t len)
{
   const size_t have = strlen(buf);

   if (have + 32 >= len)
      return;
   if (!g_m422c_hw.have)
      snprintf(buf + have, len - have, " hw=NA");
   else if (g_m422c_hw.last_state == 1)
      snprintf(buf + have, len - have, " hw=reset");
   else
      snprintf(buf + have, len - have, " hw=%.1fMHz",
               g_m422c_hw.last_mhz_x10 / 10.0);
}

const char *
kbase_m422c_hw_state_name_at(uint32_t i, uint64_t *t_ns, uint32_t *mhz_x10)
{
   if (i >= g_m422c_hw.n || i + M422C_HW_SAMPLES < g_m422c_hw.n)
      return NULL;
   const struct m422c_hw_sample *r = &g_m422c_hw.ring[i % M422C_HW_SAMPLES];

   *t_ns = r->t_ns;
   *mhz_x10 = r->mhz_x10;
   return m422c_hw_state_name(r->state);
}

uint32_t
kbase_m422c_hw_n(void)
{
   return g_m422c_hw.n;
}
#endif /* PANVK_KBASE_DIAG */
