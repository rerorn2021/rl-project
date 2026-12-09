"""4단계: 정책 경사(PPO, 클리핑 + GAE)로 문항 선택 정책 학습.

DQN과 같은 환경·같은 보상(문항마다 -1, γ = 1)·같은 평가를 쓴다.

정책 π(j | s):
  DQN의 QNet과 같은 "문항 특징 공유" 구조로 문항마다 점수(로짓)를 내고,
  고를 수 없는 문항(mask() == False)은 로짓을 -1e9로 두어 확률 0인 softmax를 만든다.
가치 V(s): 같은 상태 표현 obs(s)를 받는 작은 MLP (정책과 따로). 남은 문항 수(음수)를 예측.

학습 한 번(iteration):
  1) 현재 정책으로 에피소드 --batch_eps개를 굴려 (s, mask, j, log π_old(j|s), r)를 모은다.
  2) GAE(λ)로 이점 A_t, 가치 목표 R_t = A_t + V(s_t)를 계산한다 (γ = 1, 끝나면 V = 0).
  3) --epochs번 반복, 미니배치마다
       L = -min(ρ A, clip(ρ, 1-ε, 1+ε) A) + c_v (V(s) - R)^2 - c_e H(π(·|s)),  ρ = π/π_old
     를 줄인다. 정책과 가치는 각자 Adam.
평가는 dqn.evaluate와 같다(확률이 가장 큰 문항을 고르는 탐욕 정책, 응시자 1,000명 × θ 분포 3종).

사용법:
    py code/pg.py --constrained 1 --seed 0 --episodes 10000 --out results/rl_pg
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from baselines import sample_thetas  # noqa: E402
from cat_env import Bank, CATEpisode  # noqa: E402
import dqn  # noqa: E402
from dqn import H, TAU, UMAX, UMIN, QNet, evaluate, obs  # noqa: E402

VSCALE = 10.0   # 가치는 -30~0 범위라 10으로 나눠 학습 (출력에 다시 곱함)


class VNet(nn.Module):
    def __init__(self, dim, hid=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(),
                               nn.Linear(hid, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1) * VSCALE


def masked_logits(pi, s, m):
    return pi(s).masked_fill(~m, -1e9)


def rollout(pi, vf, bank, rng, args):
    """현재 정책으로 에피소드 여러 개를 굴려 한 덩어리로 돌려준다."""
    S, M, A, LP, R, V, DN, lens = [], [], [], [], [], [], [], []
    for _ in range(args.batch_eps):
        theta = sample_thetas(args.train_dist, 1, rng, bank)[0]
        ep = CATEpisode(bank, rng, theta=theta, tau=TAU, H=H,
                        constrained=bool(args.constrained), umin=UMIN, umax=UMAX)
        while not ep.done:
            s, m = obs(ep), ep.mask()
            with torch.no_grad():
                st, mt = torch.from_numpy(s)[None], torch.from_numpy(m)[None]
                logp = torch.log_softmax(masked_logits(pi, st, mt), -1)[0]
                v = float(vf(st)[0])
            p = logp.exp().numpy().astype(np.float64)
            p[~m] = 0.0
            j = int(rng.choice(len(p), p=p / p.sum()))
            r, done = ep.step(j)
            S.append(s); M.append(m); A.append(j); LP.append(float(logp[j]))
            R.append(r); V.append(v); DN.append(done)
        lens.append(ep.t)
    return (np.array(S), np.array(M), np.array(A), np.array(LP, np.float32),
            np.array(R, np.float32), np.array(V, np.float32), np.array(DN), lens)


def gae(R, V, DN, lam):
    """γ = 1. 에피소드 끝(DN)에서는 다음 가치 0."""
    T = len(R)
    adv = np.zeros(T, np.float32)
    run = 0.0
    for t in range(T - 1, -1, -1):
        nxt = 0.0 if DN[t] else V[t + 1]
        if DN[t]:
            run = 0.0
        delta = R[t] + nxt - V[t]
        run = delta + lam * run
        adv[t] = run
    return adv, adv + V


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    # 평가 응시자 seed. 본 실험은 dqn.py와 같은 12345. 튜닝은 다른 seed를 써서 최종 평가 집합을 보지 않는다.
    dqn.EVAL_SEED = args.eval_seed
    rng = np.random.default_rng(args.seed)
    bank = Bank(args.bank)
    D = len(obs(CATEpisode(bank, rng, theta=0.0)))
    pi, vf = QNet(bank), VNet(D)
    opt_pi = torch.optim.Adam(pi.parameters(), lr=args.lr)
    opt_v = torch.optim.Adam(vf.parameters(), lr=args.lr_v)

    curve, t0 = [], time.time()
    n_ep, next_eval = 0, args.eval_every
    while n_ep < args.episodes:
        S, M, A, LP, R, V, DN, lens = rollout(pi, vf, bank, rng, args)
        n_ep += len(lens)
        adv, ret = gae(R, V, DN, args.lam)
        S, M, A = torch.from_numpy(S), torch.from_numpy(M), torch.from_numpy(A)
        LP, ADV, RET = torch.from_numpy(LP), torch.from_numpy(adv), torch.from_numpy(ret)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        T = len(A)
        frac = n_ep / args.episodes
        ent_coef = args.ent * (1 - frac)          # 엔트로피 보너스는 점점 줄임
        for _ in range(args.epochs):
            perm = torch.randperm(T)
            for k in range(0, T, args.minibatch):
                ix = perm[k:k + args.minibatch]
                logits = masked_logits(pi, S[ix], M[ix])
                logp_all = torch.log_softmax(logits, -1)
                logp = logp_all.gather(1, A[ix, None]).squeeze(1)
                ratio = torch.exp(logp - LP[ix])
                s1 = ratio * ADV[ix]
                s2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * ADV[ix]
                p_all = logp_all.exp()
                ent = -(p_all * logp_all.masked_fill(~M[ix], 0.0)).sum(1).mean()
                loss_pi = -torch.min(s1, s2).mean() - ent_coef * ent
                opt_pi.zero_grad(); loss_pi.backward()
                nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
                opt_pi.step()
                loss_v = ((vf(S[ix]) - RET[ix]) / VSCALE).pow(2).mean()
                opt_v.zero_grad(); loss_v.backward()
                nn.utils.clip_grad_norm_(vf.parameters(), 1.0)
                opt_v.step()

        if n_ep >= next_eval:
            next_eval += args.eval_every
            s_eval = evaluate(pi, bank, bool(args.constrained), 'normal', args.curve_n)
            curve.append({'episode': n_ep, 'length': float(s_eval['length']),
                          'rmse': float(s_eval['rmse']), 'train_len': float(np.mean(lens)),
                          'ent': float(ent.detach()), 'sec': time.time() - t0})
            print(f"[ppo c{args.constrained} s{args.seed}] ep {n_ep:6d}  train len {np.mean(lens):.2f}  "
                  f"ent {float(ent.detach()):.2f}  eval len {s_eval['length']:.2f}  rmse {s_eval['rmse']:.3f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    final = {}
    for dist in ['normal', 'empirical', 'uniform']:
        sm = evaluate(pi, bank, bool(args.constrained), dist, 1000)
        final[dist] = {k: float(v) for k, v in sm.items() if k not in ('L', 'err')}
        final[dist]['L'] = sm['L'].tolist()
        final[dist]['err'] = sm['err'].tolist()
        print(f"  final {dist:9s} len {sm['length']:.2f}  reach {sm['reached']:.3f}  "
              f"rmse {sm['rmse']:.3f}", flush=True)
    tag = f"ppo_c{args.constrained}_s{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    torch.save({'pi': pi.state_dict(), 'v': vf.state_dict()}, os.path.join(args.out, tag + '.pt'))
    json.dump({'args': vars(args), 'curve': curve, 'final': final, 'sec': time.time() - t0},
              open(os.path.join(args.out, tag + '.json'), 'w'))


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('--bank', default='data/bank_g4s1.npz')
    pa.add_argument('--constrained', type=int, default=0)
    pa.add_argument('--seed', type=int, default=0)
    pa.add_argument('--episodes', type=int, default=10000)
    pa.add_argument('--train_dist', default='normal')
    pa.add_argument('--batch_eps', type=int, default=32)
    pa.add_argument('--epochs', type=int, default=4)
    pa.add_argument('--minibatch', type=int, default=128)
    pa.add_argument('--lr', type=float, default=3e-4)
    pa.add_argument('--lr_v', type=float, default=1e-3)
    pa.add_argument('--clip', type=float, default=0.2)
    pa.add_argument('--lam', type=float, default=0.95)
    pa.add_argument('--ent', type=float, default=0.01)
    pa.add_argument('--eval_every', type=int, default=1000)
    pa.add_argument('--curve_n', type=int, default=200)
    pa.add_argument('--threads', type=int, default=1)
    pa.add_argument('--eval_seed', type=int, default=12345)
    pa.add_argument('--out', default='results/rl_pg')
    train(pa.parse_args())
