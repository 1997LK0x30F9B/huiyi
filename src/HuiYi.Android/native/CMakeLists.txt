# Builds libhuiyi_llm.so — the built-in offline model bridge (llama.cpp + mtmd + huiyi_llm.cpp).
#
#   cmake -B build-android -G Ninja \
#     -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake \
#     -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 \
#     -DLLAMA_CPP_DIR=/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-android --target huiyi_llm
#
# scripts/build-android-llm.sh does all of that, including fetching llama.cpp.
cmake_minimum_required(VERSION 3.20)
project(huiyi_llm CXX)

set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp checkout (the pinned commit scripts/build-android-llm.sh uses)")
if (NOT LLAMA_CPP_DIR)
    message(FATAL_ERROR "pass -DLLAMA_CPP_DIR=/path/to/llama.cpp")
endif ()

set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
# llama.cpp adds tools/ (and so the mtmd vision library) only when COMMON is on too.
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
# Video (ffmpeg) and the subprocess helper need bionic calls that API 26 lacks; images only.
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
# GPU on the phone: Vulkan (CPU is used automatically when the device has no Vulkan device).
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(GGML_OPENCL OFF CACHE BOOL "" FORCE)

add_subdirectory(${LLAMA_CPP_DIR} ${CMAKE_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)

find_package(Threads REQUIRED)

add_library(huiyi_llm SHARED huiyi_llm.cpp)
target_include_directories(huiyi_llm PRIVATE
    ${LLAMA_CPP_DIR}/include
    ${LLAMA_CPP_DIR}/ggml/include
    ${LLAMA_CPP_DIR}/tools/mtmd)
target_link_libraries(huiyi_llm PRIVATE mtmd llama ggml Threads::Threads)
# Static libc++ and no NDK libc++_shared.so dependency: the .so is standalone inside the APK.
target_link_options(huiyi_llm PRIVATE -nostdlib++ -Wl,--exclude-libs,ALL)
target_link_libraries(huiyi_llm PRIVATE "-lc++_static" "-lc++abi")
target_compile_features(huiyi_llm PRIVATE cxx_std_17)
set_target_properties(huiyi_llm PROPERTIES CXX_VISIBILITY_PRESET hidden)
