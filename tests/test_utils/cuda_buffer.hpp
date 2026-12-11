#pragma once

#include <cstddef>
#include <stdexcept>
#include <cuda_runtime.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>


template <typename T>
struct CudaFree {
    void operator()(T* ptr) const noexcept {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
};

template <typename T>
using DeviceBuffer = std::unique_ptr<T, CudaFree<T>>;

template <typename T>
DeviceBuffer<T> makeDeviceBuffer(std::size_t count) {
    T* ptr = nullptr;
    const cudaError_t error = cudaMalloc(
        reinterpret_cast<void**>(&ptr),
        count * sizeof(T)
    );

    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
    return DeviceBuffer<T>(ptr);
}
