# verification — 검증 결과물 (v0.6)

이 폴더는 v0.6 코드(sd-cli 동봉)를 실제로 돌린 **증거**다. 이전 판 검증은 [`v0.5/`](../v0.5/README.md), [`v0.4/`](../v0.4/README.md), [`v0.3/`](../v0.3/README.md), [`v0.2/`](../v0.2/README.md), [`v0.1/`](../v0.1/README.md)에 그대로 있다 (학습한 LoRA 파일은 배포하지 않음).
환경: AMD Radeon 660M (RDNA2 iGPU, 6 CU, UMA), Mesa 25.0.7 RADV, Vulkan 1.4, Linux 7.0, glibc 2.41. 로그의 경로는 `<work>`(작업 폴더)로 치환했다.

**무엇을 검증했나**: v0.6이 동봉하는 sd-cli(`third_party/stable-diffusion.cpp` = sd.cpp `79dc7ca`의 SDXL 전용 사본, Philox 제거, 범용 x86-64 빌드)가 지금까지 모든 검증에 쓴 sd-cli(같은 커밋의 수정 없는 빌드)와 **같은 결과를 내는지**. 학습기와 ggml 패치는 v0.5와 같다.

## 한눈에

| 무엇을 | 결과 | 증거 |
|---|---|---|
| 동봉 sd-cli를 v0.6 폴더에서 새로 빌드 (`tools/build_sd_cli.sh`, ggml도 GitHub에서 새로 받음) | 성공, 버전 `master-1127-79dc7ca+sdxl-only`, 의존 라이브러리·glibc 2.38+는 학습기와 같음 | `logs/v06_bundled_sdcli.txt` 빌드 |
| 학습 캐시 (정사각형 384, 직사각형 768x512) | 기준 sd-cli + v0.5 도구(`cuda` RNG)와 `.npy` 30개 **비트 일치**, `.check.png` 10장 **픽셀 일치** | 1 |
| SDXL 생성 (LoRA 있음·없음, 768x512) | 동봉 sd-cli 기본값(`cpu` RNG) = 기준 sd-cli `--rng cpu`, **픽셀 일치**. 반복 실행도 일치 | 2 |
| `cuda`(Philox) RNG 제거 | `--rng cuda`, DGL `make_rng("cuda")` → 이유를 밝힌 오류로 종료. 기본값은 `cpu` | 3 |
| UNet 출력 vs sd.cpp (`--check-ref`, 동봉 sd-cli로 기준값 새로 생성) | 정사각형 256: **2.315e-4**, 직사각형 256x512: **2.365e-4** (지금까지 2.3e-4와 같은 수준) | 4, `sdxl_ref_bundled_*/` |
| 참고: CPU vs 660M 학습 속도 (512px) | 660M fp16 7.5 s/스텝, f32 12.4 / 6650H CPU 최적(6스레드) 26.9 → 660M이 3.6배 빠름. CPU·660M f32 손실 일치 | `logs/v06_cpu_vs_gpu.txt` |
| 서버 (가짜 학습기·sd-cli) | **62/62 PASS**: v0.5 61항목 + 릴리스 구조(서버 옆에 sd-cli)에서 옵션 없이 sd-cli를 찾아 캐시 작업 실행 | `logs/v06_server_tests.txt` |

## 밟은 것
- 첫 비교에서 생성 그림이 PSNR 26~28dB로 달랐음 → 같은 조건 반복과 LoRA 없음 비교로 가려 보니, **기준 sd-cli의 첫 실행 한 번만 혼자 다른 것**이었음 (기준 2회차 = 동봉판, v0.4에서 기록한 sd-cli 실행 간 차이와 같은 현상). 동봉판은 매번 같음
- 사본에 `.git`이 없어서 버전 문자열이 바깥 저장소의 커밋을 읽음 → CMake에 버전 고정
- 생성되는 헤더(`sd_backend_extensions.h`)가 `core/cuda/registration.h`를 무조건 include → CUDA 폴더에서 그 파일 하나만 남김
- `tools/ref_unet.dgl`도 `make_rng("cuda")`를 써서 동봉판에선 오류 → `cpu`로. 그래서 v0.5 이전 기준 데이터(`v0.1/`, `v0.2/`, `v0.5/sdxl_ref_r256x512/`)는 원본 sd-cli로만 다시 만들 수 있음 (비교 자체는 여전히 유효)

## 파일
- `logs/v06_bundled_sdcli.txt` — 빌드, 캐시·생성 대조, cuda RNG 거부, `--check-ref`
- `logs/v06_server_tests.txt` — 서버 시험 62항목 출력
- `sdxl_ref_bundled_sq256/`, `sdxl_ref_bundled_r256x512/` — 동봉 sd-cli(CPU)로 만든 기준값 (`ref_unet.dgl` 포함). `GGML_VK_DISABLE_F16=1 ../../build/sdxl_lora --check-ref sdxl_ref_bundled_sq256 --native all` → 2.315e-4 (SDXL base 체크포인트 필요)
- `png_px.py` — 표준 라이브러리만으로 PNG 픽셀 비교 (v0.5에서 만든 것)
- `lora_norms.py`, `lora_filter.py`, `train_stats.py` — 이전 판과 같음

## 재현 (요약)
```sh
tools/build_sd_cli.sh                      # build-sdcli/bin/sd-cli
python3 tools/make_cache.py dataset/dog cache/x --size 384 --caption "a photo of sks dog"   # 동봉 sd-cli 자동
# 기준 sd-cli(수정 없는 sd.cpp 79dc7ca)로 같은 캐시를 만들어 .npy를 cmp, 같은 seed --rng cpu 그림을 png_px.py로 비교
```
