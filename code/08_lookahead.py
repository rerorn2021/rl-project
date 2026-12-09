"""계획 여지 측정: 미리 내다보고 고르면 기존 규칙보다 문항을 얼마나 더 줄일 수 있는가 (학습 없음).

비교하는 규칙
  base     : 조건 없음 = MFI, 단원 조건 = MFI-first (가장 강한 기존 규칙)
  2step    : 두 수 앞 기대 사후분산 최소 (후보 상위 K개)
  rollout  : 후보 상위 K개마다, 현재 사후에서 θ를 뽑아 base 규칙으로 끝까지 M번 가상 진행
             → 평균 총 문항 수가 가장 작은 후보를 고름 (몬테카를로 계획)
가짜 학생은 03_baselines_sim.py와 같은 θ(seed 12345)를 쓰므로 응시자별로 짝지어 비교한다.

사용법:  py code/08_lookahead.py data/bank_g4s1.npz results [N] [K] [M] [workers]
"""
import copy
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from baselines import cover_first, pick_mfi, sample_thetas  # noqa: E402
from cat_env import GRID, Bank, CATEpisode  # noqa: E402

EVAL_SEED, TAU, H, UMIN, UMAX = 12345, 0.4, 30, 1, 5
BANK = None
CFG = {}


def init(bank_path, cfg):
    global BANK, CFG
    BANK = Bank(bank_path); CFG = cfg


def base_rule(constrained):
    return cover_first(pick_mfi) if constrained else pick_mfi


def candidates(ep, K):
    """고를 수 있는 문항 중 현재 EAP에서 정보가 큰 상위 K개 + base 규칙의 선택."""
    m = ep.mask(); bk = ep.bk
    p = 1 / (1 + np.exp(-bk.a * (ep.mean - bk.b)))
    info = bk.a ** 2 * p * (1 - p); info[~m] = -np.inf
    top = list(np.argsort(-info)[:K])
    j0 = base_rule(ep.constrained)(ep)
    if j0 not in top:
        top.append(j0)
    return [int(j) for j in top if m[j]]


def clone(ep, rng, theta):
    c = copy.copy(ep)
    c.logpost = ep.logpost.copy(); c.used = ep.used.copy(); c.counts = ep.counts.copy()
    c.items = list(ep.items); c.ys = list(ep.ys)
    c.rng, c.theta, c.responses = rng, theta, None
    return c


def pick_rollout(ep, rng):
    K, M = CFG['K'], CFG['M']
    base = base_rule(ep.constrained)
    cands = candidates(ep, K)
    if len(cands) == 1:
        return cands[0]
    thetas = rng.choice(GRID, size=M, p=ep.post)        # 현재 사후에서 θ를 뽑음 (모든 후보에 같은 θ: 공통 난수)
    seeds = rng.integers(0, 2**31, size=M)
    best, best_v = None, np.inf
    for j in cands:
        tot = 0
        for th, sd in zip(thetas, seeds):
            c = clone(ep, np.random.default_rng(sd), th)
            c.step(j)
            while not c.done:
                c.step(base(c))
            tot += c.t
        v = tot / M
        if v < best_v - 1e-9:
            best, best_v = j, v
    return best


def epv_after(post, P):
    """사후 post에서 문항들(P: k×G)을 하나 낼 때 기대 사후분산 (k,)."""
    w1 = post[None] * P; w0 = post[None] * (1 - P)
    p1, p0 = w1.sum(1), w0.sum(1)
    var = lambda w, s: (w @ GRID ** 2) / s - ((w @ GRID) / s) ** 2
    return p1 * var(w1, p1) + p0 * var(w0, p0), p1, w1 / p1[:, None], w0 / p0[:, None]


def pick_2step(ep, rng):
    K = CFG['K']
    cands = candidates(ep, K)
    m = ep.mask()
    P = ep.bk.P
    _, p1, post1, post0 = epv_after(ep.post, P[cands])
    best, best_v = None, np.inf
    for k, j in enumerate(cands):
        m2 = m.copy(); m2[j] = False
        if ep.constrained:                               # 단원 조건: 두 번째 문항은 base 규칙과 같은 단원 제한을 근사 적용
            c2 = ep.counts.copy(); c2[ep.bk.unit[j]] += 1
            m2 &= c2[ep.bk.unit] < ep.umax
        idx = np.flatnonzero(m2)
        if len(idx) == 0:                                # 남은 문항이 없으면 한 수 뒤 분산 그대로
            var = lambda q: q @ GRID ** 2 - (q @ GRID) ** 2
            v1, v0 = var(post1[k]), var(post0[k])
        else:
            v1 = epv_after(post1[k], P[idx])[0].min()
            v0 = epv_after(post0[k], P[idx])[0].min()
        v = p1[k] * v1 + (1 - p1[k]) * v0
        if v < best_v:
            best, best_v = j, v
    return best


def run_one(args):
    k, theta, constrained, rule = args
    rng_resp = np.random.default_rng([EVAL_SEED, k])           # 응답 난수: 03_baselines_sim.py와 같음
    rng_plan = np.random.default_rng([EVAL_SEED, k, 999])      # 계획용 난수는 따로
    ep = CATEpisode(BANK, rng_resp, theta=theta, tau=TAU, H=H, constrained=constrained, umin=UMIN, umax=UMAX)
    if rule == 'base':
        pol = lambda e: base_rule(constrained)(e)
    elif rule == '2step':                     # 단원 조건에서는 base와 같이 '못 채운 단원 먼저'를 씌움
        two = lambda e: pick_2step(e, rng_plan)
        pol = cover_first(two) if constrained else two
    else:
        pol = lambda e: pick_rollout(e, rng_plan)
    while not ep.done:
        ep.step(pol(ep))
    return k, ep.t, ep.mean - theta, ep.reached


def main():
    bank_path, res_dir = sys.argv[1], sys.argv[2]
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    K = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    M = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    W = int(sys.argv[6]) if len(sys.argv) > 6 else os.cpu_count()
    cfg = {'K': K, 'M': M}
    bank = Bank(bank_path)
    thetas = sample_thetas('normal', 1000, np.random.default_rng(EVAL_SEED), bank)[:N]
    out = {'N': N, 'K': K, 'M': M, 'results': {}}
    with Pool(W, initializer=init, initargs=(bank_path, cfg)) as pool:
        for constrained in [False, True]:
            Ls = {}
            for rule in ['base', '2step', 'rollout']:
                t0 = time.time()
                r = sorted(pool.map(run_one, [(k, th, constrained, rule) for k, th in enumerate(thetas)],
                                    chunksize=4))
                L = np.array([x[1] for x in r]); err = np.array([x[2] for x in r])
                Ls[rule] = L
                d = L - Ls['base']
                ci = 1.96 * d.std(ddof=1) / np.sqrt(N) if rule != 'base' else 0.0
                res = {'length': float(L.mean()), 'diff_vs_base': float(d.mean()), 'diff_ci': float(ci),
                       'rmse': float(np.sqrt((err ** 2).mean())), 'reached': float(np.mean([x[3] for x in r])),
                       'sec': time.time() - t0}
                out['results'][f'c{int(constrained)}/{rule}'] = res
                print(f"con={int(constrained)} {rule:8s} len {res['length']:.3f}  vs base {res['diff_vs_base']:+.3f} "
                      f"± {res['diff_ci']:.3f}  rmse {res['rmse']:.3f}  reach {res['reached']:.3f}  "
                      f"({res['sec']:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(res_dir, f'lookahead_N{N}_K{K}_M{M}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
