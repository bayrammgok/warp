# Height gradients on a coplanar mesh

The two source trees use NVIDIA Warp main 42409b995014ced66f5a7427c20786335638d599 and that revision with the linked PR patch. Build each in Release mode with CUDA, Python 3.12 and the same compiler settings. This run used Windows 11, MSVC 14.44, CUDA 13.2, NVIDIA driver 616.56 and an RTX 5060. Both builds used build_lib.py --mode release --quick -j 4 --no-use-libmathdx with explicit Windows toolchain paths. A quick build targets PTX. No MathDx routines are used here.

## Reproduce

Run inside this evidence directory using Python with NumPy and Matplotlib. Set PYTHONPATH to the absolute root of the selected source tree and WARP_CACHE_PATH to a different empty directory for each revision. Confirm the source path printed by seam.py. Do not reuse cached kernels between trees.

    # main
    python reproduce.py
    python seam.py main-base
    python fit.py height-base
    python bench.py timing-base-1

    # switch to patched
    python reproduce.py
    python seam.py main-fixed
    python fit.py height-fixed
    python bench.py timing-fixed-2
    python bench.py timing-fixed-3

    # switch back to main
    python bench.py timing-base-4
    python report.py
    python figure.py

## Interpretation

Figure A uses the original face order. The second order is a sensitivity check. Coordinates along the diagonal range from -0.9 to 0.9 m. Controls shift y by ±0.05 m. All rays hit. Compare height derivatives against central differences with a 1/64 m step. A mismatch exceeds 0.001 in absolute value. The counts deliberately oversample the shared edge and do not estimate scene-wide incidence.

Figure B shows ten updates minimizing half squared range error for one vertical ray at the origin in x and y. The estimate starts at 1 m, the step size is 0.5 and the target is 0.75 m. The data also include an off-seam control and CPU runs. This is synthetic geometry, not a physical sensor test.

Timing measures CUDA graph replay of 50 identical forward or backward launches per sample, 262144 rays per launch. Backward accumulates into preallocated gradients. Ten graph replays warm up each measurement. Two processes per revision each record 21 samples per condition, ordered base, patched, patched, base. report.py pools the samples and reports quartiles in microseconds per launch plus median change relative to main. These measurements exclude compilation, setup and host transfers. They are not independent training runs. The unchanged forward path also varies between runs, so small differences should not be interpreted as speedups.
