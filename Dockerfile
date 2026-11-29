# sdxl-lora-vulkan: SDXL LoRA training on Vulkan (no CUDA, no ROCm)
#
# Build:  docker build -t sdxl-lora-vulkan .
# Run:    docker run --rm -it --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" \
#           --user "$(id -u):$(id -g)" -e HOME=/work -v /path/to/work:/work -p 127.0.0.1:8090:8090 sdxl-lora-vulkan
#         (/path/to/work/models/ must contain sd_xl_base_1.0.safetensors and sdxl_vae.safetensors; open the printed
#          http://127.0.0.1:8090/?token=... in a browser). CLI: append e.g. "sdxl_lora --train cache/x --ckpt --native all".
#
# Two stages: build everything from source on Debian 13, then copy only the binaries into a small Debian 13 image with
# the Vulkan driver. ggml is fetched at the pinned commit (patches/get_ggml.sh for the trainer, tools/build_sd_cli.sh
# for the bundled sd-cli). No models are included. The binaries run on any GPU with a Vulkan driver; only the
# Radeon 660M (Mesa RADV) has been verified. For other vendors, install their Vulkan driver in the runtime stage.

FROM debian:trixie AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates glslc libvulkan-dev spirv-headers \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
ARG JOBS=4
RUN bash patches/get_ggml.sh ggml \
 && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_DIR=ggml -DSDXL_TESTS=OFF \
 && cmake --build build -j"$JOBS" --target sdxl_lora sdxl_lora_server \
 && bash tools/build_sd_cli.sh "$JOBS" \
 && mkdir -p /out/tools \
 && cp build/sdxl_lora build/sdxl_lora_server build-sdcli/bin/sd-cli /out/ \
 && cp tools/guard.sh /out/tools/ \
 && cp LICENSE THIRD_PARTY_LICENSES.md /out/

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        libvulkan1 mesa-vulkan-drivers libgomp1 procps \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/ /opt/sdxl-lora/
ENV PATH=/opt/sdxl-lora:$PATH
WORKDIR /work
EXPOSE 8090
# The server finds sdxl_lora, sd-cli and tools/guard.sh next to itself. --host 0.0.0.0 is for Docker's port mapping;
# publish the port on 127.0.0.1 (see "Run" above) and keep --token.
CMD ["sdxl_lora_server", "--root", "/work", "--host", "0.0.0.0", "--port", "8090", "--token", "auto"]
