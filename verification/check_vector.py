# 캐시 잠재값 모양 + SDXL vector 크기 조건 확인
# vector = [pooled 1280 | 원본(h,w) | crop(top,left) | 목표(h,w)] 각 256차원 사인 임베딩. 기대값을 만들어 가장 가까운 (h,w) 조합을 찾는다
import sys, glob, math, itertools
import numpy as np
def emb(x, dim=256):
    half = dim // 2
    f = np.exp(-math.log(10000) * np.arange(half) / half)
    a = x * f
    return np.concatenate([np.cos(a), np.sin(a)])
for d in sys.argv[1:]:
    lat = np.load(sorted(glob.glob(d + '/*.latent.npy'))[0])
    v = np.load(sorted(glob.glob(d + '/*.vector.npy'))[0]).reshape(-1)
    tail = v[1280:].reshape(6, 256)
    cands = [0, 256, 384, 512, 768, 1024]
    got = []
    for k in range(6):
        errs = {c: np.abs(tail[k] - emb(c)).max() for c in cands}
        c = min(errs, key=errs.get)
        got.append((c, float(errs[c])))
    print(f'{d}: latent {lat.shape} (N,C,H,W), vector {v.shape}, finite={np.isfinite(lat).all()}')
    print('   크기 조건 (orig_h, orig_w, crop_t, crop_l, tgt_h, tgt_w) =', [g[0] for g in got], ' 최대오차', max(g[1] for g in got))
