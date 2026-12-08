# CUDA Sobel Batch Image Processing

A small CUDA C++ application that applies Sobel edge detection to every PGM image in an input directory and writes the results to an output directory.

## Features

- Performs pixel-level Sobel gradient calculations in a CUDA kernel.
- Uses a 16 × 16 CUDA thread block.
- Processes all `.pgm` files found directly inside the input directory.
- Supports PGM binary (P5) and ASCII (P2) grayscale images with maximum sample value up to 255.
- Writes edge images as binary PGM (P5).
- Reports the detected GPU, per-image status, success/failure counts, and total elapsed time including file I/O.

## Requirements

- NVIDIA GPU and a compatible NVIDIA driver
- CUDA Toolkit with `nvcc`
- C++17-capable host compiler
- `make` (optional, for the supplied Makefile)

## Build

```bash
make
```

Or compile directly:

```bash
nvcc -O2 -std=c++17 src/main.cu -o sobel_batch
```

## Run

```bash
mkdir -p dataset/input dataset/output
./build/sobel_batch dataset/input dataset/output
```

Place one or more `.pgm` images in `dataset/input`. Output files are named `<input-name>_sobel.pgm`.

You can also use:

```bash
./run.sh dataset/input dataset/output
```

## Create a quick test image

If you do not already have PGM images, this Python standard-library snippet creates a small PGM test image. It is a synthetic test image, not photographic dataset evidence.

```bash
python3 - <<'PY'
from pathlib import Path
w, h = 256, 256
pixels = bytearray()
for y in range(h):
    for x in range(w):
        pixels.append(220 if 60 < x < 190 and 60 < y < 190 else 30)
Path("dataset/input/test.pgm").write_bytes(
    f"P5\n{w} {h}\n255\n".encode() + pixels
)
PY
```

## Algorithm

The CUDA kernel calculates horizontal and vertical gradients using the standard 3 × 3 Sobel masks:

```text
Gx:                  Gy:
-1  0  1             -1 -2 -1
-2  0  2              0  0  0
-1  0  1              1  2  1
```

It computes `sqrt(Gx*Gx + Gy*Gy)`, clamps the result to 255, and writes it as an 8-bit grayscale pixel. The outermost border pixels are set to black because a complete 3 × 3 neighborhood is unavailable there.

## Limitations

- Only PGM grayscale files (P2 and P5) are supported; JPEG and PNG are not supported by this implementation.
- Only files in the top level of the input directory are processed; subdirectories are not scanned.
- This is a straightforward implementation that allocates and copies device memory for each image. It is intended as a clear CUDA demonstration, not an optimized production pipeline.

## Execution evidence for the course

After building and running on a CUDA-enabled GPU:

1. Save the actual terminal output to `docs/execution-log.txt`.
2. Capture a screenshot showing the build and run commands and the reported GPU.
3. Keep representative input PGM files and their corresponding `_sobel.pgm` outputs.
4. Record the actual number of images processed and the actual elapsed time in your project description.

Do not claim a run succeeded until you have run it on a CUDA-enabled environment. Do not fabricate screenshots, logs, timings, or GPU details.

## Author

Update this section with your name and course details before publishing.
