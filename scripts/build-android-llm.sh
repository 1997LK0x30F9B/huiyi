#!/usr/bin/env bash
# Builds src/HuiYi.Android/lib/<abi>/libhuiyi_llm.so — the built-in offline model bridge
# (llama.cpp + mtmd + huiyi_llm.cpp), the native half of the 「本机内置模型」 AI service.
#
# Needs an Android NDK (r26+), cmake, ninja and git. GitHub Actions' ubuntu runners have them
# preinstalled; locally set ANDROID_NDK_ROOT.
#
#   scripts/build-android-llm.sh                 # arm64-v8a (phones)
#   ABIS="arm64-v8a x86_64" scripts/build-android-llm.sh
set -euo pipefail

# llama.cpp is pinned: the bridge calls the llama/mtmd C API, which moves between releases.
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_REF="${LLAMA_REF:-b13810}"
NDK="${ANDROID_NDK_ROOT:-${ANDROID_NDK_HOME:-}}"
WORK="${WORK:-${TMPDIR:-/tmp}/huiyi-llm-build}"
ABIS="${ABIS:-arm64-v8a}"
# Vulkan 1.1 entry points (vkGetPhysicalDeviceFeatures2 ...) are only in the API 28+ stub.
ANDROID_API="${ANDROID_API:-28}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHIM="$ROOT/src/HuiYi.Android/native"

if [ -z "$NDK" ] || [ ! -d "$NDK" ]; then
  echo "ANDROID_NDK_ROOT is not set (need an Android NDK, r26 or newer)" >&2
  exit 1
fi
if [ ! -d "$WORK/llama.cpp/.git" ]; then
  mkdir -p "$WORK"
  git clone --filter=blob:none "$LLAMA_REPO" "$WORK/llama.cpp"
fi
git -C "$WORK/llama.cpp" fetch --depth 1 origin "$LLAMA_REF"
git -C "$WORK/llama.cpp" checkout --detach FETCH_HEAD

# ggml-vulkan needs the Vulkan *C++* headers (<vulkan/vulkan.hpp>) and vk_video/*, which the NDK
# sysroot does not ship: copy them from the Khronos headers into the sysroot (once).
if [ ! -d "$WORK/vulkan-headers/include/vulkan" ]; then
  git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git "$WORK/vulkan-headers"
fi
SYSROOT="$(ls -d "$NDK"/toolchains/llvm/prebuilt/*/sysroot | head -1)"
cp -r "$WORK/vulkan-headers/include/vulkan" "$WORK/vulkan-headers/include/vk_video" "$SYSROOT/usr/include/"

for abi in $ABIS; do
  build="$WORK/build-$abi"
  echo "== building libhuiyi_llm.so for $abi"
  cmake -S "$SHIM" -B "$build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="$abi" -DANDROID_PLATFORM=android-${ANDROID_API:-28} \
    -DLLAMA_CPP_DIR="$WORK/llama.cpp" \
    -DGGML_VULKAN=ON -DGGML_OPENCL=OFF -DMTMD_VIDEO=OFF -DLLAMA_SUBPROCESS=OFF \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build "$build" --target huiyi_llm
  mkdir -p "$ROOT/src/HuiYi.Android/lib/$abi"
  cp "$build/libhuiyi_llm.so" "$ROOT/src/HuiYi.Android/lib/$abi/libhuiyi_llm.so"
  ls -la "$ROOT/src/HuiYi.Android/lib/$abi/libhuiyi_llm.so"
done
echo "done: the .so files sit in src/HuiYi.Android/lib/<abi>/ and are packaged into the APK"
