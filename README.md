# CUDA Sobel Batch Image Processing

A CUDA C++ application that applies Sobel edge detection to every PGM image in an input directory and writes the results to an output directory.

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
- `make` (optional)

## Build

The CUDA source file is in the repository root:

```bash
make
```

Or compile directly:

```bash
nvcc -O2 -std=c++17 main.cu -o sobel_batch
```

## Run

```bash
mkdir -p dataset/input dataset/output
./build/sobel_batch dataset/input dataset/output
```

Or:

```bash
./run.sh dataset/input dataset/output
```

Place one or more `.pgm` images in `dataset/input`. Output files are named `<input-name>_sobel.pgm`.

Three synthetic sample inputs are included in `dataset/input` (rectangle, diagonal, and gradient patterns). They are test images, not photographic data.

## Algorithm

The CUDA kernel calculates horizontal and vertical gradients using the standard 3 × 3 Sobel masks:

```text
Gx:                  Gy:
-1  0  1             -1 -2 -1
-2  0  2              0  0  0
-1  0  1              1  2  1
```

It computes `sqrt(Gx*Gx + Gy*Gy)`, clamps the result to 255, and writes an 8-bit grayscale pixel. The outermost border pixels are set to black because a complete 3 × 3 neighborhood is unavailable there.

## Limitations

- Only PGM grayscale files (P2 and P5) are supported; JPEG and PNG are not supported.
- Only files in the top level of the input directory are processed; subdirectories are not scanned.
- Device memory is allocated and copied for each image. This is a straightforward CUDA demonstration rather than an optimized production pipeline.

## Execution evidence — still to be added

The repository currently contains sample input images, but it does **not yet contain verified CUDA execution evidence or generated output images**. After running on a CUDA-enabled GPU:

1. Save the real terminal output as `docs/execution-log.txt`.
2. Capture a screenshot showing the build/run commands and reported GPU.
3. Commit the generated `*_sobel.pgm` files to `dataset/output/`.
4. Record the actual image count and elapsed time in your project description.

Do not submit placeholder logs or claim execution until the program has actually run.

## Author

Add your name and course details before final submission.
