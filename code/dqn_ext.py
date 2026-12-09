"""dqn.py 확장: Dueling 구조(--dueling 1)와 할인율(--gamma).

dqn.py는 고치지 않고, 그 QNet·obs·evaluate를 그대로 가져다 쓴다.
학습 루프는 dqn.py의 train을 복사하고 다음 두 군데만 바꿨다.
  1) --gamma : 타깃 y = r + γ·(1 − done)·nxt   (기본 1.0이면 dqn.py와 같음)
  2) --dueling 1 : Q(s, j) = V(s) + A(s, j) − mean_{j ∈ 고를 수 있는 문항} A(s, j)
       V(s)    : 상태 인코더 출력(64)에서 나오는 머리 (64 -> 1)
       A(s, j) : 기존 문항 점수 (dqn.QNet의 출력)
     평균은 그 상태에서 고를 수 있는 문항(mask)만으로 낸다.
     그래서 리플레이에 현재 상태의 마스크도 저장한다(dueling일 때만).
     행동 선택(argmax)은 V와 평균이 상수라 A의 argmax와 같다.

결과 JSON 형식, 평가 응시자(EVAL_SEED), curve, final은 dqn.py와 똑같다.

사용법:
    py code/dqn_ext.py --algo ddqn --dueling 1 --constrained 0 --seed 0 --episodes 10000 --threads 1 --out results/rl_ext/dueling_ddqn
    py code/dqn_ext.py --algo ddqn --gamma 0.95 --constrained 0 --seed 0 --episodes 10000 --threads 1 --out results/rl_ext/gamma095_ddqn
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
import dqn  # noqa: E402
from dqn import QNet, obs, evaluate, TAU, H, UMIN, UMAX  # noqa: E402
from baselines import sample_thetas  # noqa: E402
from cat_env import Bank, CATEpisode  # noqa: E402


class DuelingQNet(QNet):
    """QNet의 출력을 A(s, j)로 보고 V(s)를 더한 뒤, 고를 수 있는 문항의 A 평균을 뺀다."""

    def __init__(self, bank, hid=64):
        super().__init__(bank, hid)
        self.V = nn.Linear(hid, 1)            # 상태 인코더 출력 -> V(s)

    def forward(self, x, items=None, mask=None):
        """mask: (B, n) bool, 고를 수 있는 문항. None이면 모든 문항으로 평균
        (행동 선택용: argmax는 평균과 무관)."""
        A_all = super().forward(x)                                   # (B, n)
        v = self.V(self.enc(x)).squeeze(-1)                          # (B,)
        if mask is None:
            a_mean = A_all.mean(1)
        else:
            m = mask.float()
            a_mean = (A_all * m).sum(1) / m.sum(1).clamp(min=1.0)
        q_all = v[:, None] + A_all - a_mean[:, None]
        if items is None:
            return q_all
        return q_all.gather(1, items[:, None]).squeeze(1)


def greedy(net, ep):
    with torch.no_grad():
        q = net(torch.from_numpy(obs(ep))[None])[0].numpy()
    q[~ep.mask()] = -np.inf
    return int(np.argmax(q))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    bank = Bank(args.bank)
    Net = DuelingQNet if args.dueling else QNet
    net, tgt = Net(bank), Net(bank)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    duel = bool(args.dueling)

    D = len(obs(CATEpisode(bank, rng, theta=0.0)))
    cap = args.buffer
    S = np.zeros((cap, D), np.float32); S2 = np.zeros((cap, D), np.float32)
    A = np.zeros(cap, np.int64); R = np.zeros(cap, np.float32); DN = np.zeros(cap, np.float32)
    M2 = np.zeros((cap, bank.n), bool)
    M1 = np.zeros((cap, bank.n), bool) if duel else None      # 현재 상태 마스크 (dueling 평균용)
    ptr = size = 0
    steps = 0
    curve = []
    t0 = time.time()
    eps_end_ep = int(args.episodes * args.explore_frac)

    for e in range(args.episodes):
        eps_greedy = max(args.eps_min, 1 - (1 - args.eps_min) * e / max(eps_end_ep, 1))
        theta = sample_thetas(args.train_dist, 1, rng, bank)[0]
        ep = CATEpisode(bank, rng, theta=theta, tau=TAU, H=H,
                        constrained=bool(args.constrained), umin=UMIN, umax=UMAX)
        s = obs(ep)
        while not ep.done:
            m1 = ep.mask()
            if rng.random() < eps_greedy:
                j = int(rng.choice(np.flatnonzero(m1)))
            else:
                j = greedy(net, ep)
            r, done = ep.step(j)
            s2 = obs(ep)
            S[ptr], A[ptr], R[ptr], S2[ptr], DN[ptr] = s, j, r, s2, float(done)
            M2[ptr] = ep.mask() if not done else True
            if duel:
                M1[ptr] = m1
            ptr = (ptr + 1) % cap; size = min(size + 1, cap)
            s = s2
            steps += 1

            if size >= args.warmup and steps % args.update_every == 0:
                idx = rng.integers(0, size, args.batch)
                s_b, a_b = torch.from_numpy(S[idx]), torch.from_numpy(A[idx])
                r_b, d_b = torch.from_numpy(R[idx]), torch.from_numpy(DN[idx])
                s2_b, m2_b = torch.from_numpy(S2[idx]), torch.from_numpy(M2[idx])
                if duel:
                    q = net(s_b, a_b, mask=torch.from_numpy(M1[idx]))
                else:
                    q = net(s_b, a_b)
                with torch.no_grad():
                    if duel:
                        qt = tgt(s2_b, mask=m2_b).masked_fill(~m2_b, -1e9)
                    else:
                        qt = tgt(s2_b).masked_fill(~m2_b, -1e9)
                    if args.algo == 'ddqn':          # 고르는 건 온라인 망, 값은 타깃 망
                        qo = (net(s2_b, mask=m2_b) if duel else net(s2_b)).masked_fill(~m2_b, -1e9)
                        nxt = qt.gather(1, qo.argmax(1, keepdim=True)).squeeze(1)
                    else:                            # 기본 DQN: 타깃 망의 최댓값
                        nxt = qt.max(1).values
                    if args.gamma == 1.0:
                        y = r_b + (1 - d_b) * nxt    # dqn.py와 같은 식 (비트 단위로 같게)
                    else:
                        y = r_b + args.gamma * (1 - d_b) * nxt
                loss = nn.functional.smooth_l1_loss(q, y)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            if steps % args.target_every == 0:
                tgt.load_state_dict(net.state_dict())

        if (e + 1) % args.eval_every == 0:
            s_eval = evaluate(net, bank, bool(args.constrained), 'normal', args.curve_n)
            curve.append({'episode': e + 1, 'length': float(s_eval['length']),
                          'time_min': s_eval.get('time_min'),
                          'rmse': float(s_eval['rmse']), 'eps': eps_greedy, 'sec': time.time() - t0})
            print(f"[{args.algo} duel{args.dueling} g{args.gamma} c{args.constrained} s{args.seed}] ep {e + 1:6d}  "
                  f"eps {eps_greedy:.2f}  eval len {s_eval['length']:.2f}  "
                  f"rmse {s_eval['rmse']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    final = {}
    for dist in ['normal', 'empirical', 'uniform']:
        sm = evaluate(net, bank, bool(args.constrained), dist, 1000)
        final[dist] = {k: float(v) for k, v in sm.items() if k not in ('L', 'err')}
        final[dist]['L'] = sm['L'].tolist()
        final[dist]['err'] = sm['err'].tolist()
        print(f"  final {dist:9s} len {sm['length']:.2f}  reach {sm['reached']:.3f}  rmse {sm['rmse']:.3f}", flush=True)
    tag = f"{args.algo}_c{args.constrained}_s{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(args.out, tag + '.pt'))
    json.dump({'args': vars(args), 'curve': curve, 'final': final, 'sec': time.time() - t0},
              open(os.path.join(args.out, tag + '.json'), 'w'))


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('--bank', default='data/bank_g4s1.npz')
    pa.add_argument('--algo', choices=['dqn', 'ddqn'], default='ddqn')
    pa.add_argument('--constrained', type=int, default=0)
    pa.add_argument('--seed', type=int, default=0)
    pa.add_argument('--episodes', type=int, default=20000)
    pa.add_argument('--train_dist', default='normal')
    pa.add_argument('--lr', type=float, default=5e-4)
    pa.add_argument('--batch', type=int, default=64)
    pa.add_argument('--buffer', type=int, default=100000)
    pa.add_argument('--warmup', type=int, default=2000)
    pa.add_argument('--update_every', type=int, default=2)
    pa.add_argument('--target_every', type=int, default=1000)
    pa.add_argument('--explore_frac', type=float, default=0.4)
    pa.add_argument('--eps_min', type=float, default=0.05)
    pa.add_argument('--eval_every', type=int, default=1000)
    pa.add_argument('--curve_n', type=int, default=200)
    pa.add_argument('--threads', type=int, default=2)
    pa.add_argument('--out', default='results/rl_ext')
    pa.add_argument('--dueling', type=int, default=0)
    pa.add_argument('--gamma', type=float, default=1.0)
    train(pa.parse_args())
