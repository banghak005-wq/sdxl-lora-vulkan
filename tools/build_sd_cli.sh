#!/bin/bash
# 번들 sd-cli 빌드 (v0.6): third_party/stable-diffusion.cpp (SDXL 전용 사본, 79dc7ca) + 수정 없는 ggml eeda9ec4
# 학습기용 ggml(패치된 것, patches/get_ggml.sh)과는 별개의 체크아웃을 쓴다 (sd-cli는 검증된 원본 ggml 그대로).
# 사용 (저장소 루트에서): tools/build_sd_cli.sh [작업 수=4]
#   결과: build-sdcli/bin/sd-cli  (서버는 --sd-cli 없이도 bin/../build-sdcli/bin/sd-cli 또는 자기 옆의 sd-cli를 찾음)
# 필요: git, cmake, C/C++ 컴파일러, glslc, Vulkan 헤더 (학습기 빌드와 같음)
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
JOBS=${1:-4}
GG="$ROOT/ggml-sdcpp"
if [ ! -d "$GG/.git" ]; then
    git clone --branch sd.cpp https://github.com/leejet/ggml.git "$GG"
fi
git -C "$GG" checkout --detach eeda9ec48fc84a3df0bb9dcc19ae9053075a2539
if [ -n "$(git -C "$GG" status --porcelain)" ]; then
    echo "오류: $GG 에 수정된 파일이 있음 (sd-cli는 수정 없는 ggml로 빌드해야 함)" >&2
    exit 1
fi
cmake -S "$ROOT/third_party/stable-diffusion.cpp" -B "$ROOT/build-sdcli" -DCMAKE_BUILD_TYPE=Release \
    -DSD_VULKAN=ON -DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_BUILD_EXAMPLES=ON -DGGML_NATIVE=OFF \
    -DSD_GGML_SOURCE_DIR="$GG"
cmake --build "$ROOT/build-sdcli" -j"$JOBS" --target sd-cli
"$ROOT/build-sdcli/bin/sd-cli" --version
echo "준비됨: $ROOT/build-sdcli/bin/sd-cli"
