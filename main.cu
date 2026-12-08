#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            throw std::runtime_error(std::string("CUDA error: ") +             \
                                     cudaGetErrorString(err__));               \
        }                                                                      \
    } while (0)

struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels;
};

static std::string nextPgmToken(std::istream& in) {
    std::string token;
    char ch;

    while (in.get(ch)) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            continue;
        }
        if (ch == '#') {
            std::string ignored;
            std::getline(in, ignored);
            continue;
        }
        token.push_back(ch);
        break;
    }

    while (in.get(ch)) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            break;
        }
        token.push_back(ch);
    }
    return token;
}

static GrayImage readPgm(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open input: " + path.string());
    }

    const std::string magic = nextPgmToken(in);
    if (magic != "P5" && magic != "P2") {
        throw std::runtime_error("Only P5/P2 PGM images are supported: " +
                                 path.string());
    }

    GrayImage image;
    image.width = std::stoi(nextPgmToken(in));
    image.height = std::stoi(nextPgmToken(in));
    const int maxValue = std::stoi(nextPgmToken(in));

    if (image.width <= 0 || image.height <= 0 ||
        maxValue <= 0 || maxValue > 255) {
        throw std::runtime_error("Invalid PGM dimensions or max value: " +
                                 path.string());
    }

    const std::size_t count =
        static_cast<std::size_t>(image.width) * image.height;
    image.pixels.resize(count);

    if (magic == "P5") {
        in.read(reinterpret_cast<char*>(image.pixels.data()),
                static_cast<std::streamsize>(count));
        if (in.gcount() != static_cast<std::streamsize>(count)) {
            throw std::runtime_error("Incomplete PGM pixel data: " +
                                     path.string());
        }
        if (maxValue != 255) {
            for (auto& pixel : image.pixels) {
                pixel = static_cast<unsigned char>(
                    (static_cast<int>(pixel) * 255) / maxValue);
            }
        }
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            const std::string value = nextPgmToken(in);
            if (value.empty()) {
                throw std::runtime_error("Incomplete PGM pixel data: " +
                                         path.string());
            }
            const int sample = std::stoi(value);
            image.pixels[i] = static_cast<unsigned char>(
                std::clamp(sample * 255 / maxValue, 0, 255));
        }
    }

    return image;
}

static void writePgm(const fs::path& path, const GrayImage& image) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot write output: " + path.string());
    }

    out << "P5\n" << image.width << " " << image.height << "\n255\n";
    out.write(reinterpret_cast<const char*>(image.pixels.data()),
              static_cast<std::streamsize>(image.pixels.size()));

    if (!out) {
        throw std::runtime_error("Failed while writing: " + path.string());
    }
}

__global__ void sobelKernel(const unsigned char* input,
                            unsigned char* output,
                            int width,
                            int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int index = y * width + x;

    // Keep the outermost border black because a full 3x3 neighborhood
    // is not available for border pixels.
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        output[index] = 0;
        return;
    }

    const int p00 = input[(y - 1) * width + (x - 1)];
    const int p01 = input[(y - 1) * width + x];
    const int p02 = input[(y - 1) * width + (x + 1)];
    const int p10 = input[y * width + (x - 1)];
    const int p12 = input[y * width + (x + 1)];
    const int p20 = input[(y + 1) * width + (x - 1)];
    const int p21 = input[(y + 1) * width + x];
    const int p22 = input[(y + 1) * width + (x + 1)];

    const int gx = -p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22;
    const int gy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;

    const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
    output[index] = static_cast<unsigned char>(fminf(255.0f, magnitude));
}

static GrayImage sobelCuda(const GrayImage& input) {
    const std::size_t bytes = input.pixels.size() * sizeof(unsigned char);
    unsigned char* d_input = nullptr;
    unsigned char* d_output = nullptr;

    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    try {
        CUDA_CHECK(cudaMalloc(&d_output, bytes));
        CUDA_CHECK(cudaMemcpy(d_input, input.pixels.data(), bytes,
                              cudaMemcpyHostToDevice));

        const dim3 block(16, 16);
        const dim3 grid((input.width + block.x - 1) / block.x,
                        (input.height + block.y - 1) / block.y);

        sobelKernel<<<grid, block>>>(d_input, d_output,
                                     input.width, input.height);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        GrayImage output;
        output.width = input.width;
        output.height = input.height;
        output.pixels.resize(input.pixels.size());

        CUDA_CHECK(cudaMemcpy(output.pixels.data(), d_output, bytes,
                              cudaMemcpyDeviceToHost));

        cudaFree(d_output);
        cudaFree(d_input);
        return output;
    } catch (...) {
        if (d_output != nullptr) cudaFree(d_output);
        if (d_input != nullptr) cudaFree(d_input);
        throw;
    }
}

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <input_directory> <output_directory>\n"
                  << "Supported input formats: .pgm (P2 and P5)\n";
        return 2;
    }

    const fs::path inputDir(argv[1]);
    const fs::path outputDir(argv[2]);

    if (!fs::is_directory(inputDir)) {
        std::cerr << "Input directory does not exist: " << inputDir << "\n";
        return 1;
    }

    try {
        fs::create_directories(outputDir);

        std::vector<fs::path> inputs;
        for (const auto& entry : fs::directory_iterator(inputDir)) {
            if (!entry.is_regular_file()) continue;
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            if (ext == ".pgm") inputs.push_back(entry.path());
        }
        std::sort(inputs.begin(), inputs.end());

        if (inputs.empty()) {
            std::cerr << "No .pgm images found in " << inputDir << "\n";
            return 1;
        }

        int device = 0;
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

        std::cout << "CUDA Sobel Batch Image Processing\n";
        std::cout << "GPU: " << properties.name << "\n";
        std::cout << "Input directory: " << inputDir << "\n";
        std::cout << "Output directory: " << outputDir << "\n";
        std::cout << "PGM images found: " << inputs.size() << "\n";

        const auto start = std::chrono::steady_clock::now();
        std::size_t succeeded = 0;
        std::size_t failed = 0;

        for (const auto& path : inputs) {
            try {
                const GrayImage image = readPgm(path);
                const GrayImage edges = sobelCuda(image);
                const fs::path outputPath =
                    outputDir / (path.stem().string() + "_sobel.pgm");
                writePgm(outputPath, edges);
                ++succeeded;
                std::cout << "[OK] " << path.filename().string()
                          << " -> " << outputPath.filename().string()
                          << " (" << image.width << "x" << image.height
                          << ")\n";
            } catch (const std::exception& error) {
                ++failed;
                std::cerr << "[FAILED] " << path.filename().string()
                          << ": " << error.what() << "\n";
            }
        }

        CUDA_CHECK(cudaDeviceSynchronize());
        const auto end = std::chrono::steady_clock::now();
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                end - start).count();

        std::cout << "\nProcessing summary\n";
        std::cout << "Successfully processed: " << succeeded << "\n";
        std::cout << "Failed: " << failed << "\n";
        std::cout << "Total elapsed time (including file I/O): "
                  << elapsed << " ms\n";

        return (succeeded > 0 && failed == 0) ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Fatal error: " << error.what() << "\n";
        return 1;
    }
}
