# uniform-q4k-metal

Metal kernels that make Q4_K models faster on Apple GPUs of the M1 and M2 generation, for files in which every block holds one scale and one minimum. They come as a patch for [Splash](https://github.com/paperniuk/splash) 1.9.2-m1.

Measured on an M1 Max (24 GPU cores, macOS 27.2) with Muse Glimmer 1.5 30B INT4-Q4_K:

| | Splash 1.9.2-m1 | with the patch |
|---|---|---|
| one step of 8 token rows | 111 ms | 90 ms |
| median draft-and-check cycle | 122 ms | 103 ms |
| rms error of the matrix kernel against exact arithmetic | 2.9e-7 | 1.1e-7 |

The step is a real one, recorded in the engine and replayed in turns with both sets of kernels. The model's weights and its sampling are unchanged.

## The ideas

**1. One scale per 256 weights.** A Q4_K block holds 256 weights in 8 groups of 32. A weight is `scale * code - minimum`, and each group may have its own scale and minimum. A kernel therefore closes its sum 8 times per block:

    result += scale[g] * dot(codes[g], x[g]) - minimum[g] * sum(x[g])      for g = 0..7

Some files give all 8 groups the same two values. Then the block is closed once:

    result += scale * (dot(codes[0], x[0]) + ... + dot(codes[7], x[7])) - minimum * (sum of all 256 x)

This is the same number in exact arithmetic, with fewer instructions and fewer roundings. Splash itself uses this for newer GPUs and switches it off on Apple7/8, for which it has no such kernel. That kernel is what this repository adds.

**2. A table of halves.** On these GPUs fp16 and fp32 multiply at the same rate, so fp16 looks useless. But the kernel also has to load its inputs, and a table of halves is half the bytes. The inputs are bfloats with 8 significant bits, and a half holds every such number from 2^-13 to 65504 exactly, so nothing is lost. Splash's register kernel reads an fp32 table.

**3. The sum of 256 inputs is computed once.** It is the same for every output column. The kernel that writes the table stores it.

**4. Norm and table in one pass.** Splash's norm writes a row, waits, and reads it back in another order to build the table. Here a simdgroup keeps its 256 inputs in registers from start to end.

## Why it is safe

- **Mixed files.** The kernels are wrong for a block with mixed values. The patch reads every block header of a tensor before the first use and keeps Splash's own kernels if any block is mixed. `tools/uniform.py FILE.gguf` tells whether a file is uniform. Many Q4_K files are not, and gain nothing here.
- **Large values.** A half ends at 65504. Where the writer sees all 256 inputs of a block, it divides them by a power of two if one reaches 2^15, and the matrix kernel multiplies it back. The attention's writer sees only 128 at a time. For it, `tools/bounds.py FILE.gguf` computes from the weights how large a value can get at all: at most 96 for Muse Glimmer. **Run it before you use another model.**
- **Missing kernels.** Only the norms and attention shapes of Muse Glimmer have the fused kernels. Another model falls back to plain rows and a separate preparation step.

## What is proved

`proofs/` is checked by Lean 4.37.1 (`lake build`), without `sorry`:

- `oneScale_iff`: the bit test on the header is true exactly when all 8 scales and all 8 minimums are equal.
- `halves_row_eq`: for blocks that pass this test, the formula of the new kernel, with its power of two, equals the definition of Q4_K for a row of any length.

What these proofs do not cover: they are about formulas in exact arithmetic, not about the shader text, rounding, Apple's compiler or the GPU. `oneScale_iff` uses `bv_decide`, which trusts Lean's compiler besides its small kernel. Rounding and the real kernels are tested instead.

## Tests

- `tests/header_test.cpp`: the header check on 54,198,400 headers: all 4,096 uniform ones, each with one group changed, and 50 million random ones. No wrong answer.
- `tests/kernel_test.mm`: time per kernel, error against a double-precision reference for usual inputs and for inputs up to 1e9, and that a tensor with one changed group is refused.

The first lines of each file say how to build and run it.

## Build

Needs the Command Line Tools, not Xcode: macOS compiles the new kernels at the first start.

    git clone https://github.com/paperniuk/splash && cd splash
    git checkout b2a874ef83bcde09ec9ab055658e16cbf1055366
    git apply ../uniform-q4k-metal/engine/splash-1.9.2-m1.patch
    sh ../uniform-q4k-metal/engine/build.sh . RELEASE_PACKAGE OUT

`RELEASE_PACKAGE` is the unpacked splash-1.9.2-m1 release. Its shader library and Python environment are reused. Delete `OUT/engine/overlay.metal` to go back to the stock kernels.

## Limits

- Tested on one M1 Max and with one model. M2 has the same kernel path in Splash but was not tested.
- The patch covers steps of up to 8 rows. Longer ones and prompt reading use the stock kernels.
- The refusal of mixed tensors is tested on the check itself, not with a complete mixed model file in the engine.

## Licence

Apache 2.0, as Splash. `engine/splash-1.9.2-m1.patch` changes Splash's source, and `engine/make_overlay.py` puts `engine/half_q4k.metal` behind Splash's own shader headers.
