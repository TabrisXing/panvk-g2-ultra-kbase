/*
 * Copyright © 2025 Mesa contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Unit test for kbase_ring_layout() (W65).  Self-contained: no Mesa headers, no
 * GPU, no kernel.  Run with probe/tools/w65-ring-math-test.sh, i.e.
 *
 *   gcc -std=gnu11 -Wall -Wextra -Werror -I. kbase_ring_math_test.c -o /tmp/t && /tmp/t
 *
 * The properties under test are the two the pre-W65 arithmetic broke:
 * monotone CS_INSERT, and a stream that is allowed to cross the end of the ring.
 */

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "kbase_ring_math.h"

#define RING (64 * 1024)
#define CHUNK 88u

static unsigned checks;

static void
check(bool cond, const char *what)
{
   checks++;
   if (!cond) {
      fprintf(stderr, "FAIL: %s\n", what);
      assert(cond);
   }
}

static void
check_layout(uint64_t insert, uint64_t extract, uint64_t ring_size,
             uint32_t stream_size, uint64_t want_in_ring, uint64_t want_head,
             uint64_t want_tail, bool want_wait, uint64_t want_target)
{
   const struct kbase_ring_layout l =
      kbase_ring_layout(insert, extract, ring_size, stream_size);

   printf("insert=%6" PRIu64 " extract=%6" PRIu64 " size=%6" PRIu64
          " stream=%4u -> in_ring=%6" PRIu64 " head=%4" PRIu64
          " tail=%4" PRIu64 " wait=%d target=%" PRIu64 "\n",
          insert, extract, ring_size, stream_size, l.in_ring, l.head, l.tail,
          l.wait_first, l.drain_target);

   check(l.in_ring == want_in_ring, "in_ring");
   check(l.head == want_head, "head");
   check(l.tail == want_tail, "tail");
   check(l.wait_first == want_wait, "wait_first");
   if (want_wait)
      check(l.drain_target == want_target, "drain_target");

   /* Invariants that must hold for every input. */
   check(l.head + l.tail == stream_size, "head + tail == stream_size");
   check(l.in_ring < ring_size, "in_ring < ring_size");
   check(l.in_ring + l.head <= ring_size, "head fits before the end");
   check(!l.wait_first || stream_size <= ring_size, "stream fits in the ring");
}

int
main(void)
{
   /* 1. Empty ring, no wrap. */
   check_layout(0, 0, RING, CHUNK, 0, CHUNK, 0, false, 0);

   /* 2. Exactly at the end: insert % size == 0, so no wrap at all. */
   check_layout(RING, RING, RING, CHUNK, 0, CHUNK, 0, false, 0);

   /* 3. A stream that crosses the end: 24 bytes then 64 at offset 0.
    *    This is the case the pre-W65 code "solved" by resetting insert to 0
    *    (which breaks monotonicity) after draining the whole ring.
    */
   check_layout(1000, 1000, 1024, CHUNK, 1000, 24, 64, false, 0);

   /* 4. Same, but with 100 bytes still in flight: still fits. */
   check_layout(1000, 900, 1024, CHUNK, 1000, 24, 64, false, 0);

   /* 5. Space pressure: 50 in flight + 1000 requested > 1024, so we must wait
    *    for extract to reach insert + stream - size = 976. */
   check_layout(1000, 950, 1024, 1000, 1000, 24, 976, true, 976);

   /* 6. Stream exactly as large as the ring, empty. */
   check_layout(0, 0, 1024, 1024, 0, 1024, 0, false, 0);

   /* 7. Stream exactly as large as the ring, non-zero insert. */
   check_layout(1024, 1024, 1024, 1024, 0, 1024, 0, false, 0);

   /* 8. insert already behind a full ring (should never happen, but the
    *    arithmetic must still ask for a drain instead of underflowing). */
   check_layout(2 * 1024, 1024, 1024, CHUNK, 0, CHUNK, 0, true, 1024 + CHUNK);

   /* 9. Property test, prompt consumer: the GPU drains every chunk before the
    *    next one is written, so there must be no drain wait at all -- and the
    *    wrap path must still be exercised (insert may sit anywhere in the
    *    ring).  insert must be monotone and never move backwards.
    */
   {
      uint64_t insert = 0, extract = 0, prev_insert = 0;
      unsigned long long waits = 0, wraps = 0;

      for (unsigned i = 0; i < 100000; i++) {
         const struct kbase_ring_layout l =
            kbase_ring_layout(insert, extract, RING, CHUNK);

         check(insert >= prev_insert, "insert is monotone (prompt consumer)");
         prev_insert = insert;
         check(!l.wait_first, "no spurious drain wait");
         if (l.wait_first)
            waits++;
         if (l.tail)
            wraps++;

         insert += CHUNK;
         extract = insert; /* the consumer keeps up */
      }

      printf("property run (prompt consumer): 100000 submissions, %llu wraps, "
             "%llu drain waits\n", wraps, waits);
      check(wraps > 0, "the wrap path is exercised");
      check(waits == 0, "prompt consumer never waits");
   }

   /* 10. Property test, lazy consumer: the wait path must trigger, the drain
    *     target must be reachable, and in-flight bytes must never exceed the
    *     ring size.
    */
   {
      uint64_t insert = 0, extract = 0, prev_insert = 0;
      unsigned long long waits = 0;

      for (unsigned i = 0; i < 100000; i++) {
         const struct kbase_ring_layout l =
            kbase_ring_layout(insert, extract, RING, CHUNK);

         check(insert >= prev_insert, "insert is monotone (lazy consumer)");
         prev_insert = insert;

         if (l.wait_first) {
            waits++;
            check(l.drain_target <= insert, "drain target is behind insert");
            extract = l.drain_target; /* the consumer drains just enough */
         }

         check(insert - extract + CHUNK <= RING, "in flight <= ring_size");
         insert += CHUNK;
      }

      printf("property run (lazy consumer): 100000 submissions, %llu drain "
             "waits\n", waits);
      check(waits > 0, "the wait path is exercised");
   }

   printf("kbase_ring_layout: all %u checks passed\n", checks);
   return 0;
}
