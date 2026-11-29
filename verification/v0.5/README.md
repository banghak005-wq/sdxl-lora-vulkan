# verification — 검증 결과물 (v0.5)

이 폴더는 v0.5 코드(직사각형 비율 학습)를 실제로 돌린 **증거**다. 이전 판 검증은 [`v0.4/`](../v0.4/README.md), [`v0.3/`](../v0.3/README.md), [`v0.2/`](../v0.2/README.md), [`v0.1/`](../v0.1/README.md)에 그대로 있다 (학습한 LoRA 파일은 배포하지 않음).
환경: AMD Radeon 660M (RDNA2 iGPU, 6 CU, UMA), Mesa 25.0.7 RADV, Vulkan 1.4, Linux 7.0, glibc 2.41, sd.cpp `master-1127-79dc7ca`. 로그의 경로는 `<work>`(작업 폴더)로 치환했다.

## 한눈에

| 무엇을 | 결과 | 증거 |
|---|---|---|
| 정사각형 회귀 (v0.4 make_cache.py vs v0.5, 384px, 실제 sd-cli) | `.npy` 15개 **비트 일치**, `.check.png` 5장 **픽셀 일치** → 정사각형 사용자는 v0.4와 같은 캐시 | `logs/v05_rect_checks.txt` 1-a |
| 직사각형 캐시 512x1024 / 256x512 | 그림 512x1024(너비x높이), 잠재값 `(1,4,128,64)` = 높이 128·너비 64. SDXL 크기 조건을 역산하면 (h, w) = (1024, 512) 순서 맞음 (`check_vector.py`) | 1-b |
| UNet 순전파 vs sd.cpp (직사각형 256x512) | eps rel_l2 **2.339e-4** (정사각형 256px 때 2.3e-4와 같은 수준). 대조: 입력을 전치(높이↔너비)하면 4.98e-2(213배) → 축이 바뀌면 이 비교가 잡아냄 | 2, `sdxl_ref_r256x512/` |
| 체크포인팅 기울기 = 전체 그래프 (실물 SDXL, 256x512) | LoRA 4.7e-7, LoCon 4.3e-7 (기준 1e-6 미만) | 3-a |
| 축소판 UNet vs PyTorch (직사각형 8x16 세로, 16x8 가로) | LoRA·LoCon × CPU·Vulkan **8/8 PASS**, 기울기 rel_l2 1.4e-6~3.2e-6 (정사각형 때와 같은 수준) | 3-b |
| 메모리 계획 `--mem-plan 64x128 --ckpt` | 계산 버퍼 1442 MiB = 512² 의 2.09배 (픽셀 2배), 가로·세로 바꿔도 같음. 실측 GTT 5.5GiB, guard 합계 최대 7.7GiB | 4 |
| 서버 (가짜 학습기·sd-cli) | **61/61 PASS**: v0.4 56항목 + 직사각형 기본 폴더 `_768x512`·W·H 인자, 64 배수 아님·범위 밖 거부, 서버 DGL `prep` = make_cache.py `prep`(글자 단위), VAE 자동(512² 초과 CPU)·`vulkan` 강제 | `../../tests/test_server.py` |
| 실제 학습 512x1024 vs 정사각형 704 (500스텝, fp16) | 둘 다 넘침 0, 0인 모듈 0/560. 21.05 / 20.04 s/스텝 | `logs/v05_rect_training.txt` |
| 생성 비교 (학습에 없던 1:2 세로 704x1408 + 512x1024, 27장) | LoRA 18장 모두 학습한 개, 기본 9장은 다른 개. 1:2에서 복제·늘어짐 없음. **직사각형·정사각형 학습 차이는 이 데이터에선 거의 없음** (원본이 거의 정사각형) | `../../docs/images/rect_v05_*.png` |

## 밟은 것
- 512x1024 캐시를 Vulkan VAE로 인코드하자 **ErrorDeviceLost**(GPU 리셋, 곧 회복). sd.cpp Vulkan VAE의 큰 해상도 한계 → v0.5부터 512² 픽셀을 넘으면 VAE 자동 CPU (`--vae-backend auto`, 서버도 같음)
- DGL에는 비교 연산자가 없어 `if lw > 0 {…}`가 문법 오류 → `ref_unet.dgl`은 `lw`/`lh`(잠재값 너비·높이)를 바로 쓰게 바꿈
- 스텝 시간이 부하 시작 약 90초 뒤 1.4배로 늘어남 (재현됨, 원인 미확인, v0.5와 무관). 상세는 `logs/v05_rect_training.txt` 끝

## 파일
- `logs/v05_rect_checks.txt` — 1~4단계 (캐시, 순전파, 기울기, 메모리)
- `logs/v05_rect_training.txt` — 실제 학습 두 개, 생성 비교 판정, 스텝 시간 관찰
- `sdxl_ref_r256x512/` — 직사각형 기준값 (sd.cpp CPU, `ref_unet_r256x512.dgl` = v0.5의 `tools/ref_unet.dgl`(cuda RNG)에서 `height = 512`, `lh = 64`만 바꾼 것. v0.6 동봉 sd-cli로는 안 돎(cuda RNG 없음) → 원본 sd.cpp 필요). `GGML_VK_DISABLE_F16=1 ../../build/sdxl_lora --check-ref sdxl_ref_r256x512 --native all` → 2.339e-4 (SDXL base 체크포인트 필요)
- `check_vector.py` — 캐시의 잠재값 모양과 SDXL 크기 조건 (h, w) 역산 (numpy)
- `png_px.py` — 표준 라이브러리만으로 PNG 픽셀 비교 (캐시 `.check.png`는 sd.cpp가 스크립트 전문을 넣어 파일 자체는 달라짐)
- `lora_norms.py`, `lora_filter.py`, `train_stats.py` — 이전 판과 같음

## 재현 (요약)
```sh
python3 tools/make_cache.py dataset/dog cache/r512x1024 --width 512 --height 1024 --caption "a photo of sks dog" --sd-cli sd-cli
build/sdxl_lora --train cache/r512x1024 --ckpt --native all --steps 500 --seed 42 --out out/dog_r512x1024.safetensors
bash tools/eval_prompt.sh beach "a photo of sks dog on a sunny beach" dog_r512x1024 1 704x1408 42
# 축소판: python3 tests/ref_tiny_unet.py --out t.gguf --size 8 --height 16 && build/tinyunet t.gguf
```
