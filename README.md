# uniform-q4k-metal

A Metal kernel that makes Q4_K models faster on Apple GPUs of the M1 generation when every block of the file holds one scale and one minimum. It comes as a patch for [Splash](https://github.com/paperniuk/splash) 1.9.2-m1.

Measured on an M1 Max (24 GPU cores, macOS 27.2) with Muse Glimmer 1.5 30B INT4-Q4_K:

| | Splash 1.9.2-m1 | with the patch |
|---|---|---|
| one step of 8 token rows | 113.1 ms | 99.7 ms |
| median draft-and-check cycle | 122 ms | 110 ms |
| rms error of the kernel against exact arithmetic | 2.9e-7 | 1.1e-7 |

## The idea

A Q4_K block holds 256 weights in 8 groups of 32. A weight is `scale * code - minimum`, and each group may have its own scale and minimum. A kernel therefore closes its sum 8 times per block:

    result += scale[g] * dot(codes[g], x[g]) - minimum[g] * sum(x[g])      for g = 0..7

Some files give all 8 groups the same two values. Then they can be taken out of the sum, and the block is closed once:

    result += scale * (dot(codes[0], x[0]) + ... + dot(codes[7], x[7])) - minimum * (sum(x[0]) + ... + sum(x[7]))

This is the same number in exact arithmetic, with fewer instructions and fewer roundings. In floating point the two differ in the last digits: 99.96 to 99.98% of the bf16 results are identical, and the new kernel is the one closer to the exact value.

The kernel is wrong for a block with mixed values. The patch reads every block header of a tensor before the first use and keeps Splash's own kernel for a tensor with any other block. `tools/uniform.py FILE.gguf` tells whether a file is uniform (needs NumPy). Many Q4_K files are not, and gain nothing here.

## Build

Needs the Command Line Tools, not Xcode: macOS compiles the new kernels at the first start.

    git clone https://github.com/paperniuk/splash && cd splash
    git checkout b2a874ef83bcde09ec9ab055658e16cbf1055366
    git apply ../uniform-q4k-metal/engine/splash-1.9.2-m1.patch
    sh ../uniform-q4k-metal/engine/build.sh . RELEASE_PACKAGE OUT

`RELEASE_PACKAGE` is the unpacked splash-1.9.2-m1 release. Its shader library and Python environment are reused. Delete `OUT/engine/overlay.metal` to go back to the stock kernels.

## Tests

- `tests/header_test.cpp`: the header check against the definition of the format, on 54,198,400 headers: all 4,096 uniform ones, each with one group changed, and 50 million random ones. No wrong answer.
- `tests/kernel_test.mm`: time per kernel, error against a double-precision reference, and that a tensor with one changed group is refused.

The first line of each file says how to build and run it.

## Limits

- Tested on one M1 Max only. The patch covers the 8-row decode step of Splash's Apple7/8 path. Steps of 1, 2 and 16 rows still use the stock kernels.
- The refusal of mixed tensors is tested on the check itself, not yet with a complete mixed model file in the engine.
- There is no formal proof yet. The rewriting of the sum and the header check are planned in Lean. A proof cannot cover Apple's shader compiler or the GPU.

## Licence

Apache 2.0, as Splash. `engine/splash-1.9.2-m1.patch` changes Splash's source, and `engine/make_overlay.py` derives the new kernels from it.
