# PanVK over native kbase/CSF (Mali-G2-Ultra)

A fork of [Mesa](https://gitlab.freedesktop.org/mesa/mesa) at upstream commit
`8ace865d958b` (Mesa 26.3.0-devel) that adds a **native kbase / CSF backend**
to Panfrost's Vulkan driver (**panvk**) and reworks its submission and
synchronisation path.

Target device: **Mali-G2-Ultra MC16** in the Xiaomi 18 Fold (玄戒 O3), Android
17, kbase **r56p0-15bet0**, CSF arch 15.  The development workload is the
Switch emulator **Eden** running *The Legend of Zelda: Breath of the Wild* and
*Tears of the Kingdom* on top of this driver
(`Vulkan → panvk → /dev/mali0 kbase/CSF`).

## What is in the fork

- **kbase kernel-driver backend** (`-Dpanfrost-kmds=kbase`): device handshake
  and feature negotiation, `MEM_ALLOC` bookkeeping, CS queue groups, sync
  objects (timeline/counter), `CQS_EVENT` handling — `src/panfrost/lib/kmod/`.
- **CSF submission path** in `src/panfrost/vulkan/csf/`: wrapper / scoreboard
  scheduling, shared-scoreboard hand-off between subqueues, deferred barrier
  union with per-reader cache invalidation (only subqueues whose shaders read
  through the texture unit invalidate their read-only L1 caches; on v13+ the
  fragment subqueue never needs to), tiler / fragment job sequencing.
- **Optional DIAG instrumentation** behind the compile-time
  `-Dpanvk-kbase-diag=true` (default **off**): 5 s rate lines, submit-path
  timeline, per-pass table with GPU timestamps, frame capture.  With the option
  off none of it is compiled.
- The rest of the tree is unmodified Mesa.

## Build

Reference Android (aarch64, bionic) cross build with the NDK:

    meson setup build --cross-file android-aarch64.ini \
      --buildtype=release -Db_ndebug=true -Dbuild-tests=false -Dtools= \
      -Dvulkan-drivers=panfrost -Dpanfrost-kmds=kbase -Dgallium-drivers= \
      -Dmicrosoft-clc=disabled -Dmesa-clc=system -Dprecomp-compiler=system \
      -Dplatforms=android -Dandroid-stub=true -Dllvm=disabled \
      -Degl=disabled -Dgles1=disabled -Dgles2=disabled -Dopengl=false \
      -Dglx=disabled -Dgbm=disabled -Dvideo-codecs= \
      -Dlibunwind=disabled -Dzstd=disabled \
      -Dpanvk-broken-driver-default=true -Dkbase-kick-default=true \
      -Du-gralloc-stable-c-mapper=true \
      -Dpanvk-kbase-diag=false
    meson compile -C build

On a glibc host (used for the container-side tests):

    meson setup build \
      --buildtype=release -Db_ndebug=true -Dbuild-tests=false -Dtools= \
      -Dgallium-drivers= -Dvulkan-drivers=panfrost -Dpanfrost-kmds=kbase \
      -Dmicrosoft-clc=disabled -Dmesa-clc=system -Dprecomp-compiler=system \
      -Dglx=disabled -Dgbm=disabled -Dvideo-codecs= -Dplatforms=x11 \
      -Dllvm=enabled -Dpanfrost-rust=true
    meson compile -C build

`-Dpanfrost-kmds` is defined in `meson.options`: it selects the kernel-driver
backend(s) compiled in (`panfrost`, `panthor`, `kbase`); the kbase code stays
behind `HAVE_PAN_KMOD_KBASE`.  The three `-D*default*` options are the
distribution defaults the device builds use (broken-driver enum reported,
kick enabled, stable-c mapper).

## Status

- Runs Breath of the Wild / Tears of the Kingdom in Eden on the reference
  device; content is checked against the vendor driver and lavapipe on the
  project's test suites (dEQP subsets, render-pass / sampling matrices,
  long-run stability).
- Performance work is ongoing; at the time of writing the driver reaches about
  half of the vendor driver's frame rate on the reference scene.

## License

Mesa's license (MIT), see `licenses/`.

The upstream base is `8ace865d958b` ("llvmpipe: use os_free_aligned for
non-vma case"); everything after it in this repository is fork-specific.
