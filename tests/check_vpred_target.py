# v0.7: 학습기의 노이즈 일정과 학습 정답(eps / v-prediction)을 diffusers와 독립 구현으로 대조
# 사용: SDXL_DUMP_TARGET=<폴더> build/sdxl_lora --train ... --steps 1 ...  →  python3 tests/check_vpred_target.py <폴더>
# 필요: numpy, torch, diffusers (검증한 버전 0.31.0)
#   1) ā(1000개): 학습기 vs diffusers DDPMScheduler(scaled_linear 0.00085~0.012, rescale_betas_zero_snr) vs numpy로 쓴
#      Lin et al. 2023 Algorithm 1 (rescale_zero_terminal_snr)
#   2) x_t = sqrt(ā)·x0 + sqrt(1−ā)·noise 에서 noise를 복원해, 정답을 diffusers로 다시 계산 (v: get_velocity, eps: noise)
import sys
import numpy as np
import torch
from diffusers import DDPMScheduler

d = sys.argv[1]
meta = np.load(f'{d}/meta.npy')
t, ac_ours, vpred, zsnr = int(meta[0]), float(meta[1]), bool(meta[2]), bool(meta[3])
x0 = np.load(f'{d}/x0.npy').astype(np.float64)
xt = np.load(f'{d}/xt.npy').astype(np.float64)
tgt = np.load(f'{d}/target.npy').astype(np.float64)
acs_ours = np.load(f'{d}/alphas_cumprod.npy').astype(np.float64)

# diffusers (float64로 계산하게 betas를 직접 넘김)
betas = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=np.float64) ** 2
sch = DDPMScheduler(num_train_timesteps=1000, trained_betas=betas, prediction_type='v_prediction' if vpred else 'epsilon',
                    rescale_betas_zero_snr=zsnr)
acs_diff = sch.alphas_cumprod.double().numpy()


# 논문 Algorithm 1 (numpy, 독립 구현)
def rescale_zero_terminal_snr(b):
    a_bar_sqrt = np.sqrt(np.cumprod(1.0 - b))
    a0, aT = a_bar_sqrt[0], a_bar_sqrt[-1]
    a_bar_sqrt = (a_bar_sqrt - aT) * a0 / (a0 - aT)
    a_bar = a_bar_sqrt ** 2
    alphas = np.concatenate([a_bar[:1], a_bar[1:] / a_bar[:-1]])
    return 1.0 - alphas


acs_alg = np.cumprod(1.0 - (rescale_zero_terminal_snr(betas) if zsnr else betas))

ok = True


def check(name, a, b, tol):
    global ok
    err = float(np.max(np.abs(a - b)))
    good = err <= tol
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {name}: 최대 |차| {err:.3e} (허용 {tol:g})")


print(f't={t}, ā={ac_ours:.6g}, 예측={"v" if vpred else "eps"}, zero terminal SNR={zsnr}, 원소 {x0.size}개')
check('ā 학습기 vs diffusers', acs_ours, acs_diff, 1e-6)
check('ā 학습기 vs 논문 Algorithm 1(numpy)', acs_ours, acs_alg, 1e-6)
check('diffusers vs Algorithm 1', acs_diff, acs_alg, 1e-6)  # diffusers는 일정을 float32로 저장
if zsnr:
    check('zero terminal SNR: ā[999] = 0', np.array([acs_ours[-1]]), np.array([0.0]), 1e-12)
check('이 스텝의 ā = 표[t]', np.array([ac_ours]), np.array([acs_ours[t]]), 1e-7)
noise = np.load(f'{d}/noise.npy').astype(np.float64)  # 학습기가 뽑은 원래 노이즈
a = acs_diff[t]
check('x_t = sqrt(ā)·x0 + sqrt(1−ā)·noise (diffusers add_noise)', xt,
      sch.add_noise(torch.from_numpy(x0), torch.from_numpy(noise), torch.tensor([t])).numpy(), 2e-6 * max(1.0, float(np.max(np.abs(xt)))))
if vpred:
    expect = sch.get_velocity(torch.from_numpy(x0), torch.from_numpy(noise), torch.tensor([t])).numpy()
else:
    expect = noise
scale = max(1.0, float(np.max(np.abs(expect))))
check('정답(target) 학습기 vs diffusers ' + ('get_velocity' if vpred else 'noise'), tgt / scale, expect / scale, 2e-6)
print('결과:', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
