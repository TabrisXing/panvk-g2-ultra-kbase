/*
 * Copyright © 2025 Mesa contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * kbase CSF queue-ring arithmetic (W65).
 *
 * CS_INSERT and CS_EXTRACT are *monotone absolute* 64-bit byte counters -- the
 * kernel initialises both to 0 when the queue is bound (see the note in
 * kbase_kmod.c) -- and the position inside the ring is `value % ring_size`.
 *
 * Two consequences, both of which the pre-W65 code got wrong:
 *
 *  1. insert must never move backwards.  The old code handled a stream that
 *     would cross the end of the ring by draining the ring and then setting
 *     insert = 0, which leaves CS_INSERT < CS_EXTRACT as soon as the queue has
 *     ever run, and makes the kernel/firmware see an enormous pending range.
 *
 *  2. A stream *may* cross the end.  The firmware fetches instructions around
 *     the circular ring, and panthor's kernel does exactly the same two-part
 *     copy in copy_instrs_to_ringbuf() (drivers/gpu/drm/panthor/panthor_sched.c):
 *     `written = min(ringbuf_size - start, size)`, then the remainder at 0.
 *     So "must not straddle" was never a hardware rule; the only real
 *     requirement is that no more than ring_size bytes are in flight.
 *
 * This header is pure arithmetic so it can be unit-tested on its own
 * (kbase_ring_math_test.c, run by probe/tools/w65-ring-math-test.sh).
 */

#ifndef KBASE_RING_MATH_H
#define KBASE_RING_MATH_H

#include <stdbool.h>
#include <stdint.h>

struct kbase_ring_layout {
   /* Byte offset inside the ring where the stream starts. */
   uint64_t in_ring;
   /* Bytes written at in_ring, then (if tail) the rest at offset 0. */
   uint64_t head;
   uint64_t tail;
   /* The stream does not fit in the free space yet: wait for CS_EXTRACT to
    * reach drain_target (an absolute insert value) before writing.
    */
   bool wait_first;
   uint64_t drain_target;
};

static inline struct kbase_ring_layout
kbase_ring_layout(uint64_t insert, uint64_t extract, uint64_t ring_size,
                  uint32_t stream_size)
{
   struct kbase_ring_layout l = { 0 };
   const uint64_t used = insert - extract;

   /* Space is measured on the absolute distance, not on the ring offset. */
   if (used + stream_size > ring_size)
      l.drain_target = insert + stream_size - ring_size;

   l.wait_first = l.drain_target > extract;
   l.in_ring = insert % ring_size;
   l.head = stream_size < ring_size - l.in_ring ? stream_size
                                                : ring_size - l.in_ring;
   l.tail = stream_size - l.head;

   return l;
}

#endif /* KBASE_RING_MATH_H */
