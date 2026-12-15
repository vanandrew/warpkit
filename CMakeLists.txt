cmake_minimum_required(VERSION 3.24)

project(warpkit_cpp LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Python headers for the extension. pybind11 itself comes from the build
# environment (pinned in [build-system].requires in pyproject.toml);
# scikit-build-core puts that environment's site-packages on
# CMAKE_PREFIX_PATH, where pybind11 ships its CMake package.
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# the warp kernels run on a std::thread pool (include/warpkit/parallel.h)
find_package(Threads REQUIRED)

pybind11_add_module(warpkit_cpp MODULE src/warpkit.cpp)
target_compile_features(warpkit_cpp PRIVATE cxx_std_17)
target_include_directories(warpkit_cpp PRIVATE include)
target_link_libraries(warpkit_cpp PRIVATE Threads::Threads)
target_compile_options(warpkit_cpp PRIVATE -Wall)

# Architecture baseline. The optimization level comes from the build type
# (scikit-build-core builds Release: -O3 -DNDEBUG), so Debug and
# RelWithDebInfo builds keep their own flags.
# x86_64 targets the v2 microarch level (Nehalem 2008 — SSE3/SSE4.1/SSE4.2/
# popcnt). v2 features are universal in anything that can install a current
# Linux distro, and it matches the "above baseline" stance taken on aarch64.
# Consumers needing to override (older CPU, or a higher microarch level) can
# pass CXXFLAGS at build time.
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    set(_warpkit_arch_flags -mcpu=apple-m1)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(_warpkit_arch_flags -march=armv8.2-a)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(_warpkit_arch_flags -march=x86-64-v2)
else()
    set(_warpkit_arch_flags "")
endif()
message(STATUS "warpkit arch flags for ${CMAKE_SYSTEM_PROCESSOR}: ${_warpkit_arch_flags}")
target_compile_options(warpkit_cpp PRIVATE ${_warpkit_arch_flags})

# Install the extension into the warpkit/ Python package within the wheel.
# scikit-build-core sets CMAKE_INSTALL_PREFIX to the wheel root, so this lands
# at <wheel>/warpkit/warpkit_cpp.so.
install(TARGETS warpkit_cpp LIBRARY DESTINATION warpkit)
