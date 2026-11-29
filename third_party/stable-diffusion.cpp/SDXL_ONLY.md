# stable-diffusion.cpp — SDXL-only copy used by sdxl-lora-vulkan

This folder is a **reduced and slightly modified copy** of [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) by leejet (MIT, see `LICENSE` in this folder), used to build the `sd-cli` that sdxl-lora-vulkan bundles for building the training cache and generating SDXL images. It is not an official stable-diffusion.cpp release. For other models, use upstream stable-diffusion.cpp.

| | |
|---|---|
| Upstream commit | `79dc7ca9074d79419a46380cdb95a4524db9b74c` (`master-1127-79dc7ca`) |
| ggml | **not included here**. Built against unmodified ggml `eeda9ec48fc84a3df0bb9dcc19ae9053075a2539` (the submodule commit of this stable-diffusion.cpp version), fetched by `tools/build_sd_cli.sh`. This is a separate checkout from the patched ggml that the trainer uses |
| Build | `tools/build_sd_cli.sh` (repository root) → `build-sdcli/bin/sd-cli`. Options: `SD_VULKAN=ON`, `SD_WEBP=OFF`, `SD_WEBM=OFF`, `GGML_NATIVE=OFF` |
| Version string | `master-1127-79dc7ca+sdxl-only` (`sd-cli --version`) |

## What was removed (563 of 1167 files; exact list: `REMOVED_FILES.txt`)
- **Tokenizer data of other models** (`src/tokenizers/vocab/`): Gemma, Qwen2, Mistral, T5 and UMT5 vocabularies/merges (~137 MB). They come from other models with their own licenses (e.g. the Gemma Terms of Use) and SDXL does not use them. Only the CLIP BPE merges (SDXL's text encoders) are kept
- **`src/core/rng_philox.hpp`** (the `cuda` RNG). Upstream marks it as a port of `modules/rng_philox.py` from AUTOMATIC1111/stable-diffusion-webui, which is licensed AGPL-3.0. It is removed so that this bundle contains only permissively licensed code. Consequences: `--rng cuda` and DGL `make_rng("cuda")` fail with an explanatory error, the default RNG is `cpu` (the PyTorch-CPU-compatible MT19937 generator), and the same seed gives a different image than with upstream's default `cuda` RNG (quality is unaffected; the same seed still always gives the same image)
- Optional libraries and backends not used by this build: `thirdparty/libwebp`, `thirdparty/libwebm` (WebP/WebM I/O), `thirdparty/cutlass` and `src/core/cuda` (CUDA; `src/core/cuda/registration.h` is kept because a generated header includes it), `src/core/metal`, `thirdparty/httplib.h` and `examples/server` (sd-server)
- Repository material not needed to build sd-cli: `assets/` (sample images and videos), `docs/`, `docker/`, `scripts/`, `start-server.*`, editor/git configuration files (`.gitignore`, `.gitattributes`, ...; they would affect the enclosing repository), upstream's `AGENTS.md`/`CLAUDE.md`/`CONTRIBUTING.md`

## What was modified (9 files; full diff: `patches/sdcpp-sdxl-only.patch` at the repository root)
| File | Change |
|---|---|
| `src/tokenizers/vocab/vocab.cpp` | Only the CLIP merges are embedded; the other loaders throw "not included in this SDXL-only build" |
| `src/config.cpp` | Default RNG `cuda` → `cpu` |
| `src/dgl/bindings/rng.cpp`, `src/runtime/denoiser.hpp` | No Philox include; requesting the `cuda` RNG throws an explanatory error |
| `src/dgl/bindings/registration.cpp` | DGL `make_rng` default algorithm `cuda` → `cpu` |
| `examples/common/common.cpp` | `--rng` help text |
| `examples/CMakeLists.txt` | The server example is not added |
| `CMakeLists.txt` | Version and commit are fixed (this copy has no `.git`; git would report the enclosing repository) |
| `src/dgl/models/denoising_parameterization.cpp` (v0.7) | **Zero terminal SNR**: if the checkpoint has the `ztsnr` marker (ComfyUI's convention, e.g. NoobAI-XL V-Pred), the discrete noise schedule is rescaled with Lin et al. 2023 Algorithm 1 and the last alphas_cumprod is set to 4.8973451890853435e-08 as in ComfyUI (sigma_max ≈ 4500). Upstream stable-diffusion.cpp (checked up to `3d0df00`, 2026-11-29) does not implement this. Checkpoints without the marker are unaffected |

## Line endings
33 upstream files (Oniguruma, utf8proc, `clip_merges.hpp` and a few sources) use CRLF line endings. `.gitattributes` in this folder (`* -text`) keeps Git from converting them, so the copy stays byte-identical to upstream. (The first v0.6 commit was made without it, and Git on Windows stored those 33 files with LF; the content is otherwise identical.)

## Verified (sdxl-lora-vulkan v0.6)
Against the unmodified upstream build of the same commit (`79dc7ca`, ggml `eeda9ec4`): training caches built with both are bit-identical, and SDXL images generated with `--rng cpu` (with and without a LoRA) are pixel-identical (v0.6). v0.7: with the zero-SNR change, SDXL base images stay pixel-identical to the v0.6 build; with NoobAI-XL V-Pred the log shows "zero terminal SNR noise schedule". See `verification/` in the repository.

## Third-party code inside this folder
`thirdparty/` (stb, nlohmann/json, miniz, kuba--/zip, darts-clone, Oniguruma, utf8proc) and code that upstream marks as ported from other projects (PyTorch, llama.cpp, sentencepiece, NumCpp, ...) keep their own licenses. All of them, with full license texts, are listed in `THIRD_PARTY_LICENSES.md` at the repository root.
