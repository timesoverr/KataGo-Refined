#ifndef NEURALNET_OPENCLHANDLES_H_
#define NEURALNET_OPENCLHANDLES_H_

#include "../neuralnet/openclincludes.h"

#include <type_traits>
#include <utility>

namespace OpenCLHelpers {
  // Adopt exactly one reference returned by OpenCL. Passing a handle to an
  // OpenCL call borrows it. Never construct an owner from a borrowed handle.
  template<class T, auto Release>
  class OwnedCL {
    T value = nullptr;

   public:
    OwnedCL() = default;
    OwnedCL(T v) noexcept : value(v) {}
    ~OwnedCL() {
      if(value != nullptr)
        Release(value);
    }

    OwnedCL(const OwnedCL&) = delete;
    OwnedCL& operator=(const OwnedCL&) = delete;
    OwnedCL(OwnedCL&& other) noexcept : value(std::exchange(other.value,nullptr)) {}
    OwnedCL& operator=(OwnedCL&& other) noexcept {
      std::swap(value,other.value);
      return *this;
    }

    operator T() const noexcept { return value; }
    const T* address() const noexcept { return &value; }
  };

  using OwnedBuffer = OwnedCL<cl_mem,clReleaseMemObject>;
  using OwnedProgram = OwnedCL<cl_program,clReleaseProgram>;
  using OwnedKernel = OwnedCL<cl_kernel,clReleaseKernel>;
  using OwnedEvent = OwnedCL<cl_event,clReleaseEvent>;

  // The global shape sets the work dimension. The local shape can be null
  // when the device is free to select a work-group size.
  template<size_t D>
  inline cl_int enqueueKernel(
    cl_command_queue queue, cl_kernel kernel, const size_t (&global)[D], const size_t* local, cl_event* event
  ) {
    static_assert(D >= 1 && D <= 3);
    return clEnqueueNDRangeKernel(queue,kernel,(cl_uint)D,nullptr,global,local,0,nullptr,event);
  }

  struct LocalBytes { size_t size; };

  // The host type fixes the byte count. Do not allow an accidental size_t,
  // bool, host pointer or C++ wrapper to change the kernel argument ABI.
  template<class T>
  inline cl_int setArg(cl_kernel kernel, cl_uint index, const T& arg) {
    if constexpr(std::is_same_v<T,LocalBytes>)
      return clSetKernelArg(kernel,index,arg.size,nullptr);
    else if constexpr(std::is_same_v<T,OwnedBuffer>)
      return clSetKernelArg(kernel,index,sizeof(cl_mem),arg.address());
    else {
      static_assert(std::is_same_v<T,int> || std::is_same_v<T,float> || std::is_same_v<T,cl_mem>);
      return clSetKernelArg(kernel,index,sizeof(T),&arg);
    }
  }

  template<class... Args>
  inline cl_int setKernelArgs(cl_kernel kernel, const Args&... args) {
    cl_int status = CL_SUCCESS;
    cl_uint index = 0;
    auto bindNext = [&](const auto& arg) {
      if(status == CL_SUCCESS)
        status = setArg(kernel,index++,arg);
    };
    (bindNext(args), ...);
    return status;
  }
}

#endif
