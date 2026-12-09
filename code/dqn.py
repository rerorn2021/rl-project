"""3단계: DQN / double DQN으로 문항 선택 정책 학습.

Q(s, j) = "지금 상태에서 문항 j를 내고 그 뒤로 잘 고를 때의 누적 보상" (= -남은 문항 수).
보상은 문항마다 -1, 할인 없음(γ = 1), 최대 H문항.

네트워크 (문항 수가 500개라 문항마다 출력을 따로 두지 않고, 문항 특징을 공유 네트워크에 넣음):
  상태 인코더:  [사후분포 61칸, EAP, sd, t/H, 단원별 출제 수 6, 못 채운 단원 6] -> 64
  문항 점수:    [상태 64, 문항 특징 10] -> 64 -> 1
  문항 특징:    a, b, 현재 사후에서 맞힐 확률, EAP에서의 Fisher 정보, 단원 원핫 6

사용법:
    py code/dqn.py --algo ddqn --constrained 1 --seed 0 --episodes 20000 --out results/rl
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
from baselines import sample_thetas, summarize  # noqa: E402
from cat_env import GRID, Bank, CATEpisode  # noqa: E402
import time_cost as tc  # noqa: E402

EPC = CATEpisode     # --time_cost이면 tc.TimeEpisode (보상 = -풀이 시간)

TAU, H, UMIN, UMAX = 0.4, 30, 1, 5
EVAL_SEED = 12345


# ---------------- 상태 -> 텐서 ----------------
def obs(ep):
    """리플레이에 저장할 작은 상태 표현."""
    short = (ep.counts < ep.umin) if ep.constrained else np.zeros(ep.bk.n_units, bool)
    return np.concatenate([ep.post, [ep.mean, ep.sd, ep.t / ep.H],
                           ep.counts / ep.umax, short.astype(float)]).astype(np.float32)


class QNet(nn.Module):
    def __init__(self, bank, hid=64, cost=None):
        super().__init__()
        G, U = len(GRID), bank.n_units
        self.G, self.U = G, U
        self.register_buffer('P', torch.tensor(bank.P, dtype=torch.float32))          # (n, G)
        self.register_buffer('a', torch.tensor(bank.a, dtype=torch.float32))
        self.register_buffer('b', torch.tensor(bank.b, dtype=torch.float32))
        self.register_buffer('uoh', torch.tensor(bank.unit_onehot, dtype=torch.float32))  # (n, U)
        self.enc = nn.Sequential(nn.Linear(G + 3 + 2 * U, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
        # 첫 층 Linear([h, f]) = W_h h + W_f f 로 나눠 계산 (같은 식, 훨씬 빠름)
        self.Wh = nn.Linear(hid, hid)
        self.use_cost = cost is not None          # 시간 비용 실험: 문항 특징에 풀이 시간(분) 추가
        if self.use_cost:
            self.register_buffer('cost', torch.tensor(cost, dtype=torch.float32))
        self.Wf = nn.Linear(4 + U + int(self.use_cost), hid, bias=False)
        self.out = nn.Linear(hid, 1)

    def forward(self, x, items=None):
        """x: (B, D). items=None이면 모든 문항 (B, n), items=(B,)이면 그 문항만 (B,)."""
        post, mean = x[:, :self.G], x[:, self.G]
        h = self.Wh(self.enc(x))                                   # (B, hid)
        if items is None:
            P, a, b, uoh = self.P, self.a[None], self.b[None], self.uoh[None]
            p = post @ P.T                                         # (B, n) 맞힐 확률
        else:
            P, a, b, uoh = self.P[items], self.a[items][:, None], self.b[items][:, None], self.uoh[items][:, None]
            p = (post * P).sum(1, keepdim=True)                    # (B, 1)
        pm = torch.sigmoid(a * (mean[:, None] - b))
        info = a ** 2 * pm * (1 - pm)
        shape = p.shape
        parts = [a.expand(shape)[..., None], (b / 2).expand(shape)[..., None],
                 p[..., None], info[..., None], uoh.expand(*shape, self.U)]
        if self.use_cost:
            cst = self.cost[None] if items is None else self.cost[items][:, None]
            parts.append(cst.expand(shape)[..., None])
        feat = torch.cat(parts, -1)
        z = torch.relu(h[:, None, :] + self.Wf(feat))              # (B, k, hid)
        q = self.out(z).squeeze(-1)
        return q if items is None else q[:, 0]


def greedy(net, ep):
    with torch.no_grad():
        q = net(torch.from_numpy(obs(ep))[None])[0].numpy()
    q[~ep.mask()] = -np.inf
    return int(np.argmax(q))


# ---------------- 평가 ----------------
def evaluate(net, bank, constrained, dist='normal', n=1000):
    thetas = sample_thetas(dist, n, np.random.default_rng(EVAL_SEED), bank)
    eps = []
    for k, th in enumerate(thetas):
        ep = EPC(bank, np.random.default_rng([EVAL_SEED, k]), theta=th, tau=TAU, H=H,
                 constrained=constrained, umin=UMIN, umax=UMAX)
        while not ep.done:
            ep.step(greedy(net, ep))
        eps.append(ep)
    s = summarize(eps, thetas, bank.n)
    if EPC is not CATEpisode:
        s['time_min'] = float(np.mean([e.time for e in eps]))
    return s


# ---------------- 학습 ----------------
def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    global EPC
    bank = Bank(args.bank)
    cost = None
    if args.time_cost:
        tc.set_cost(np.load(args.time_file)); EPC = tc.TimeEpisode; cost = tc.COST
    net, tgt = QNet(bank, cost=cost), QNet(bank, cost=cost)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    D = len(obs(CATEpisode(bank, rng, theta=0.0)))
    cap = args.buffer
    S = np.zeros((cap, D), np.float32); S2 = np.zeros((cap, D), np.float32)
    A = np.zeros(cap, np.int64); R = np.zeros(cap, np.float32); DN = np.zeros(cap, np.float32)
    M2 = np.zeros((cap, bank.n), bool)
    ptr = size = 0
    steps = 0
    curve = []
    t0 = time.time()
    eps_end_ep = int(args.episodes * args.explore_frac)

    for e in range(args.episodes):
        eps_greedy = max(args.eps_min, 1 - (1 - args.eps_min) * e / max(eps_end_ep, 1))
        theta = sample_thetas(args.train_dist, 1, rng, bank)[0]
        ep = EPC(bank, rng, theta=theta, tau=TAU, H=H,
                        constrained=bool(args.constrained), umin=UMIN, umax=UMAX)
        s = obs(ep)
        while not ep.done:
            if rng.random() < eps_greedy:
                j = int(rng.choice(np.flatnonzero(ep.mask())))
            else:
                j = greedy(net, ep)
            r, done = ep.step(j)
            s2 = obs(ep)
            S[ptr], A[ptr], R[ptr], S2[ptr], DN[ptr] = s, j, r, s2, float(done)
            M2[ptr] = ep.mask() if not done else True
            ptr = (ptr + 1) % cap; size = min(size + 1, cap)
            s = s2
            steps += 1

            if size >= args.warmup and steps % args.update_every == 0:
                idx = rng.integers(0, size, args.batch)
                s_b, a_b = torch.from_numpy(S[idx]), torch.from_numpy(A[idx])
                r_b, d_b = torch.from_numpy(R[idx]), torch.from_numpy(DN[idx])
                s2_b, m2_b = torch.from_numpy(S2[idx]), torch.from_numpy(M2[idx])
                q = net(s_b, a_b)
                with torch.no_grad():
                    qt = tgt(s2_b).masked_fill(~m2_b, -1e9)
                    if args.algo == 'ddqn':          # 고르는 건 온라인 망, 값은 타깃 망
                        qo = net(s2_b).masked_fill(~m2_b, -1e9)
                        nxt = qt.gather(1, qo.argmax(1, keepdim=True)).squeeze(1)
                    else:                            # 기본 DQN: 타깃 망의 최댓값
                        nxt = qt.max(1).values
                    y = r_b + (1 - d_b) * nxt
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
            print(f"[{args.algo} c{args.constrained} s{args.seed}] ep {e + 1:6d}  eps {eps_greedy:.2f}  "
                  f"eval len {s_eval['length']:.2f}  time {s_eval.get('time_min', float('nan')):.2f}m  "
                  f"rmse {s_eval['rmse']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # 최종 평가: 기준선과 같은 응시자 1,000명 × θ 분포 3종
    final = {}
    for dist in ['normal', 'empirical', 'uniform']:
        sm = evaluate(net, bank, bool(args.constrained), dist, 1000)
        final[dist] = {k: float(v) for k, v in sm.items() if k not in ('L', 'err')}
        final[dist]['L'] = sm['L'].tolist()
        final[dist]['err'] = sm['err'].tolist()
        print(f"  final {dist:9s} len {sm['length']:.2f}  time {sm.get('time_min', float('nan')):.2f}m  "
              f"reach {sm['reached']:.3f}  rmse {sm['rmse']:.3f}", flush=True)
    tag = f"{args.algo}_c{args.constrained}_s{args.seed}" + ('_time' if args.time_cost else '')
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
    pa.add_argument('--out', default='results/rl')
    pa.add_argument('--time_cost', type=int, default=0)
    pa.add_argument('--time_file', default='data/item_time_g4s1.npy')
    train(pa.parse_args())
