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
target_compile_features(warpkit_cpp PRIVATE cxx_std_20)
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
function(_warpkit_arch_flags arch out)
    if(arch MATCHES "^(arm64|aarch64)$")
        if(APPLE)
            set(flags -mcpu=apple-m1)
        else()
            set(flags -march=armv8.2-a)
        endif()
    elseif(arch MATCHES "^(x86_64|AMD64)$")
        set(flags -march=x86-64-v2)
    else()
        set(flags "")
    endif()
    set(${out} ${flags} PARENT_SCOPE)
endfunction()

# A macOS universal2 build compiles each source once per architecture in
# CMAKE_OSX_ARCHITECTURES; -Xarch_<arch> hands each slice only its own flags
# (a bare -mcpu=apple-m1 would also reach the x86_64 slice, which clang
# accepts silently, leaving it without -march=x86-64-v2).
list(LENGTH CMAKE_OSX_ARCHITECTURES _warpkit_num_archs)
if(APPLE AND _warpkit_num_archs GREATER 1)
    set(_warpkit_flags "")
    foreach(_arch IN LISTS CMAKE_OSX_ARCHITECTURES)
        _warpkit_arch_flags(${_arch} _arch_flags)
        foreach(_flag IN LISTS _arch_flags)
            list(APPEND _warpkit_flags "SHELL:-Xarch_${_arch} ${_flag}")
        endforeach()
    endforeach()
elseif(APPLE AND _warpkit_num_archs EQUAL 1)
    _warpkit_arch_flags(${CMAKE_OSX_ARCHITECTURES} _warpkit_flags)
else()
    _warpkit_arch_flags(${CMAKE_SYSTEM_PROCESSOR} _warpkit_flags)
endif()
message(STATUS "warpkit arch flags: ${_warpkit_flags}")
target_compile_options(warpkit_cpp PRIVATE ${_warpkit_flags})

# Install the extension into the warpkit/ Python package within the wheel.
# scikit-build-core sets CMAKE_INSTALL_PREFIX to the wheel root, so this lands
# at <wheel>/warpkit/warpkit_cpp.so.
install(TARGETS warpkit_cpp LIBRARY DESTINATION warpkit)
