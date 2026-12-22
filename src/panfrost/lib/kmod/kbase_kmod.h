/*
 * Copyright © 2026
 * SPDX-License-Identifier: MIT
 */

#ifndef PANFROST_KBASE_KMOD_H
#define PANFROST_KBASE_KMOD_H

#include "pan_kmod.h"

extern const struct pan_kmod_ops kbase_kmod_ops;

/* ---------------------------------------------------------------------------
 * turn "wait until this GPU-visible u64 reaches this value" into a
 * pollable sync_file fd.
 *
 * `gpu_va` must point at a u64 in a BO allocated with BASE_MEM_CSF_EVENT (the
 * kernel needs a permanent mapping on the region to reach a CQS object): the
 * group sync completion cells are. The returned fd is owned by the caller and
 * becomes readable when the kernel's KCPU queue observes `*(u64 *)gpu_va >=
 * value` and then signals the fence. Errors are negative errno values
 * (EBUSY when the shared KCPU ring is full); nothing is retried internally.
 *
 * The queue and the fence stream are per device, created on first use and
 * released in dev_destroy().
 * ------------------------------------------------------------------------- */
int kbase_kmod_export_sync_file(struct pan_kmod_dev *dev, uint64_t gpu_va,
                                uint64_t value, int *out_fd);

/* ---------------------------------------------------------------------------
 * the CSF_EVENT cell pool for native timeline semaphores.
 *
 * kbase_kmod_cell_alloc() hands out a 16 B-aligned u64 in a per-device BO
 * allocated with BASE_MEM_CSF_EVENT. The GPU can SYNC_SET64/SYNC_WAIT64 it,
 * the CPU can read/write it (no cache maintenance is needed: the mapping is
 * not CPU-cached), and kbase_kmod_export_sync_file() can wait on it, because
 * CSF_EVENT is what gives the kernel the permanent mapping a CQS object -- and
 * the CSF scheduler -- needs.
 *
 * The returned "GPU address" is the host address: kbase is SAME_VA, so the
 * mmap'ed pointer and the device address are the same value. Returns 0 and
 * fills the outputs on success, -1 when the pool is exhausted or the
 * allocation failed. Free with kbase_kmod_cell_free().
 * ------------------------------------------------------------------------- */
int kbase_kmod_cell_alloc(struct pan_kmod_dev *dev, uint64_t *out_va,
                          const volatile uint64_t **out_host,
                          unsigned *out_slot);
void kbase_kmod_cell_free(struct pan_kmod_dev *dev, unsigned slot);

#endif /* PANFROST_KBASE_KMOD_H */


/* ==========================================================================
 * step 1d: the CPU<->GPU clock correlation of the 5 s diagnostic line and
 * the two hooks the tick needs. Appended after the include guard for the same
 * reason as the block in panvk_physical_device.h: no existing line may move.
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG
#ifndef PANVK_M412_KMOD_DIAG_H
#define PANVK_M412_KMOD_DIAG_H

/* One CPU<->GPU clock correlation per tick, taken in the diagnostic thread with
 * KBASE_IOCTL_GET_CPU_GPU_TIMEINFO (never on a hot path).  `cpu_ns = gpu_ns +
 * offset`.  Returns false while no sample has succeeded yet (or when the ioctl
 * failed), in which case the histogram counts a miss instead of a bogus
 * latency. */
bool pan_kmod_kbase_diag_cg_offset(int64_t *offset_ns);
/* |sample1 - sample2| of two samples 1 ms apart, in us: the offset's own
 * resolution/drift, i.e. how far a <50 us bucket can be trusted. */
uint64_t pan_kmod_kbase_diag_cg_spread_us(void);

void kbase_m412_sample_cg(int fd);
void kbase_m412_cpu_line(uint64_t t);

#define M412_SAMPLE_CG(fd) kbase_m412_sample_cg(fd)
#define M412_CPU_LINE(t) kbase_m412_cpu_line(t)

#endif /* PANVK_M412_KMOD_DIAG_H */

#else
#define M412_SAMPLE_CG(fd) do { } while (0)
#define M412_CPU_LINE(t) do { } while (0)
#endif /* PANVK_KBASE_DIAG */



/* ==========================================================================
 * step 2 (submit -> GPU start): the submit-side macros of the kbase
 * submit path.
 *
 * APPENDED AFTER EVERYTHING (the block above is already after the include
 * guard) for the reason spelled out there: the diagnostic arms carry
 * -gline-tables-only, so inserting a line above existing code renumbers it and
 * changes.debug_line. Every call site of these macros is appended to the END
 * of an existing physical line, so no line number and no instruction column of
 * existing code moves; with PANVK_KBASE_DIAG undefined each macro expands to an
 * empty statement and the non-diagnostic object stays byte-identical.
 *
 * The record table, the counters and the line printer live in
 * panvk_physical_device.c, next to the CPU<->GPU clock correlation the buckets
 * are computed with (this file already calls panvk's diagnostic printers from
 * its 5 s thread, so the direction of the dependency is not new).
 * ========================================================================== */
#ifdef PANVK_KBASE_DIAG
#ifndef PANVK_M413_KMOD_DIAG_H
#define PANVK_M413_KMOD_DIAG_H

/* One kbase group submission (kbase_kmod_group_submit_nolock()). */
void panvk_m413_sub_reset(void);
void panvk_m413_sub_busy(int group_busy);
void panvk_m413_sub_pub(unsigned queue_index, const void *sync_host,
                        uint64_t published_target);
void panvk_m413_sub_slot(uint32_t cs_active);
void panvk_m413_sub_doorbell(void);
void panvk_m413_sub_kick(void);
void panvk_m413_sub_commit(void);

#define M413_SUB_RESET()       panvk_m413_sub_reset()
#define M413_SUB_BUSY(b)       panvk_m413_sub_busy(b)
#define M413_SUB_PUB(qi, h, t) panvk_m413_sub_pub((qi), (h), (t))
#define M413_SUB_SLOT(v)       panvk_m413_sub_slot(v)
#define M413_SUB_DB()          panvk_m413_sub_doorbell()
#define M413_SUB_KICK()        panvk_m413_sub_kick()
#define M413_SUB_COMMIT()      panvk_m413_sub_commit()

void kbase_m413_cpu_line(uint64_t t);
#define M413_CPU_LINE(t) kbase_m413_cpu_line(t)

void kbase_m419_submit_line(uint64_t t);
#define M419_SUBMIT_LINE(t) kbase_m419_submit_line(t)

#endif /* PANVK_M413_KMOD_DIAG_H */
#else /* !PANVK_KBASE_DIAG */
#define M413_SUB_RESET()       do { } while (0)
#define M413_SUB_BUSY(b)       do { } while (0)
#define M413_SUB_PUB(qi, h, t) do { } while (0)
#define M413_SUB_SLOT(v)       do { } while (0)
#define M413_SUB_DB()          do { } while (0)
#define M413_SUB_KICK()        do { } while (0)
#define M413_SUB_COMMIT()      do { } while (0)
#define M413_CPU_LINE(t)       do { } while (0)
#define M419_SUBMIT_LINE(t)    do { } while (0)
#endif /* PANVK_KBASE_DIAG */
