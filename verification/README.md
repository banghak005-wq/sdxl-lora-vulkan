# verification — 검증 결과물 (v0.7)

이 폴더는 v0.7 코드(SDXL 파생 체크포인트 + v-prediction + zero terminal SNR)를 실제로 돌린 **증거**다. 이전 판 검증은 [`v0.6/`](v0.6/README.md), [`v0.5/`](v0.5/README.md), [`v0.4/`](v0.4/README.md), [`v0.3/`](v0.3/README.md), [`v0.2/`](v0.2/README.md), [`v0.1/`](v0.1/README.md)에 그대로 있다 (학습한 LoRA 파일은 배포하지 않음).
환경: AMD Radeon 660M (RDNA2 iGPU, 6 CU, UMA), Mesa 25.0.7 RADV, Vulkan 1.4, Linux 7.0, glibc 2.41. 로그의 경로는 `<work>`(작업 폴더)로 치환했다.

시험한 모델:
- **Illustrious-XL v2.0** (eps, CreativeML OpenRAIL-M, sha256 `c2a1a3ea…`) — 문서 그림은 이 모델로만 만들었다
- **NoobAI-XL V-Pred 1.0** (v-prediction + zero terminal SNR, 표식 `v_pred`·`ztsnr`, UNet bf16, sha256 `ea349eea…`) — 라이선스(FAIPL-1.0-SD + 상업 금지(생성물 포함) + 파생물 공개 의무) 때문에 **이 모델로 만든 LoRA와 그림은 저장소에 넣지 않았다**. 결과는 숫자와 판정만 기록

## 한눈에

| 무엇을 | 결과 | 증거 |
|---|---|---|
| 학습 노이즈 일정·x_t·정답(eps / v) vs diffusers 0.31.0 `DDPMScheduler`(`rescale_betas_zero_snr`, `add_noise`, `get_velocity`) + 논문 Algorithm 1 독립 구현 | **6/6 PASS** (eps, v+zero-SNR, v만, t=999·t=0 경계, 체크포인팅·전체 그래프) | `logs/v07_vpred_target.txt`, `../tests/check_vpred_target.py` |
| 회귀: SDXL 원본 eps 학습 | v0.6 학습기와 손실 5개·LoRA 파일 **비트 일치** | `logs/v07_derived_vpred.txt` 2 |
| 회귀: 동봉 sd-cli(zero-SNR 패치) | SDXL 원본 그림이 v0.6 sd-cli와 **픽셀 일치** (표식 없는 모델은 영향 없음) | 2 |
| 체크포인트 판별·로드 | Illustrious → eps·기본 일정, NoobAI → v + zero-SNR 자동. NoobAI UNet bf16 → f16 (최대 \|w\| 2.344, 넘침 0). sd-cli도 NoobAI에서 v-pred + zero-SNR 자동 | 3 |
| Illustrious 실제 학습 (300스텝) | 7.78 s/스텝, 넘침 0, 0인 모듈 0/560. 기본은 애니메이션풍 다른 개, LoRA는 학습한 코기 + 장면 따름 → **성공** | 4·5, `../docs/images/illu_v07_base_vs_lora.png` |
| NoobAI V-Pred 실제 학습 (300스텝) | 7.67 s/스텝, 넘침 0, 0인 모듈 0/560. LoRA는 학습한 코기가 선명하지만 학습 사진 배경으로 **과적합**. 100/200/300스텝 비교로 정상 학습 곡선 확인 (100 = 장면 따름·일반 개 → 300 = 코기·과적합). NoobAI는 더 빨리 과적합 → 150~200스텝 권장 | 4·5 |
| zero-SNR 켬(v0.7 sd-cli) vs 끔(v0.6) | 둘 다 정상 그림, 첫 sigma 14.6 → ≈4500이라 초반 구도가 달라질 수 있음. 이 프롬프트들에선 끈 쪽의 뚜렷한 열화는 못 봄 (효과가 크게 보이는 장면은 못 찾음) | 5 |
| 서버 (가짜 학습기·sd-cli) | **69/69 PASS**: v0.6 62항목 + 작업별 `model`(캐시 텍스트 인코더·학습·생성), 학습 `prediction`/`zsnr`, 생성 `prediction`, 잘못된 값 거부, 목록 `models`, `models/` 아래 링크 체크포인트 허용·그 밖의 링크와 `..` 거부 | `logs/v07_server_tests.txt` |

## 추가: Dockerfile (2026-11-29, 문서 보강)
- 개발 컨테이너에 Docker가 없어 `docker build`는 못 돌렸다. 대신 GitHub v0.7(`820015d`)을 새로 받아 `.dockerignore` 규칙대로 거른 빌드 컨텍스트(641개)를 만들고, `Dockerfile` 빌드 단계의 `RUN`을 그대로 실행 → 성공. 서버 실행 파일은 Release와 바이트 동일, 학습기는 크기 같고 바이트만 다름(ggml 오류 메시지의 소스 경로), sd-cli 버전 `master-1127-79dc7ca+sdxl-only`. 이미지 배치(`/opt/sdxl-lora`)대로 서버를 띄우면 학습기·sd-cli·guard 자동 탐지
- 루트 `.gitattributes`: Windows식 체크아웃(autocrlf=true) 흉내에서 스크립트·소스·Dockerfile CR 0줄, 패치 2개·sd.cpp 사본 607개 바이트 그대로, 기존 파일 변경 0

## 밟은 것
- 검증 스크립트 첫판은 diffusers가 일정을 float32로 저장한다는 걸 몰라 허용 오차를 1e-12로 잡았고, x_t에서 노이즈를 거꾸로 복원하다 t=0(√(1−ā)=0.029)에서 반올림 오차가 34배로 커짐 → 학습기가 원래 노이즈도 내보내게(`noise.npy`) 하고 허용 오차를 float32 기준으로
- "pure black/white background" 프롬프트로 zero-SNR 효과를 보려 했으나 켬·끔 모두 인물 없이 단색으로 무너짐 → 프롬프트 문제로 보고 제외
- NoobAI 다운로드 대기 조건을 `pgrep -f`로 걸었다가 대기 명령 자신이 걸려 무한 대기 → 파일로 상태 확인

## 파일
- `logs/v07_vpred_target.txt` — 정답·일정 대조 6가지 전체 출력
- `logs/v07_derived_vpred.txt` — 회귀, 판별·로드, 실제 학습 두 개, 생성 판정
- `logs/v07_server_tests.txt` — 서버 시험 69항목
- `png_px.py`, `lora_norms.py`, `lora_filter.py`, `train_stats.py` — 이전 판과 같음

## 재현 (요약)
```sh
# 정답·일정 대조 (diffusers 필요)
SDXL_DUMP_TARGET=/tmp/t build/sdxl_lora --train <캐시> --ckpt --native all --steps 1 --lr 0 --prediction v --zsnr on
python3 tests/check_vpred_target.py /tmp/t
# 파생 체크포인트: 캐시도 같은 모델로 (텍스트 인코더가 다름)
python3 tools/make_cache.py dataset/dog cache/illu --size 512 --caption "a photo of sks dog" --model models/Illustrious-XL-v2.0.safetensors
build/sdxl_lora --train cache/illu --ckpt --native all --steps 300 --model models/Illustrious-XL-v2.0.safetensors --out out/dog_illu.safetensors
MODEL=models/Illustrious-XL-v2.0.safetensors bash tools/eval_prompt.sh beach "a photo of sks dog on a sunny beach" dog_illu 1 768
```
