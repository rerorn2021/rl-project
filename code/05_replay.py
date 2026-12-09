"""E3: Validation 학생(1학기 문항을 푼 220명)의 실제 응답을 재생해 평가한다.

- 각 학생은 자기가 실제로 푼 문항 중에서만 문제를 받는다.
- 응답은 가짜가 아니라 그 학생의 실제 정오답이다.
- 전체 응답을 다 써도 sd <= τ에 못 닿는 학생, 6단원을 다 풀지 않은 학생은 제외한다.
- 기준 실력 θ_ref = 그 학생의 전체 1학기 응답으로 구한 EAP (재보정 모수 사용).
- 보정에는 Train 학생만 썼으므로, 이 학생들은 모형이 처음 보는 학생이다.

사용법:
    py code/05_replay.py data results [results/rl/*.pt ...]
"""
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from baselines import RULES, RULES_CONSTRAINED  # noqa: E402
from cat_env import GRID, LOG_PRIOR, Bank, CATEpisode  # noqa: E402
from dqn import QNet, greedy  # noqa: E402

TAU, H, UMIN, UMAX = 0.4, 30, 1, 5


def load_learners(data_dir, bank):
    idx = {it: k for k, it in enumerate(bank.item)}
    out = {}
    for r in csv.DictReader(open(os.path.join(data_dir, 'g4_valid_resp.csv'), encoding='utf-8')):
        if r['item'] in idx:
            out.setdefault(r['learner'], {}).setdefault(idx[r['item']], int(r['correct']))  # 첫 응답만
    return out


def eap_all(bank, resp):
    lp = LOG_PRIOR.copy()
    for j, y in resp.items():
        lp += bank.logP[j] if y else bank.logQ[j]
    w = np.exp(lp - lp.max()); w /= w.sum()
    m = w @ GRID
    return float(m), float(np.sqrt(w @ (GRID - m) ** 2))


def run(bank, learners, ref, policy, constrained):
    L, err, reach = [], [], []
    for k, (lid, resp) in enumerate(sorted(learners.items())):
        ep = CATEpisode(bank, np.random.default_rng([777, k]), responses=resp, tau=TAU, H=H,
                        constrained=constrained, umin=UMIN, umax=UMAX)
        while not ep.done:
            ep.step(policy(ep))
        L.append(ep.t); err.append(ep.mean - ref[lid][0]); reach.append(ep.reached)
    L, err = np.array(L), np.array(err)
    return {'length': L.mean(), 'length_ci': 1.96 * L.std(ddof=1) / np.sqrt(len(L)),
            'reached': float(np.mean(reach)), 'rmse_vs_ref': float(np.sqrt((err ** 2).mean())),
            'L': L.tolist()}


def main():
    data_dir, res_dir = sys.argv[1], sys.argv[2]
    models = [p for a in sys.argv[3:] for p in glob.glob(a)]
    bank = Bank(os.path.join(data_dir, 'bank_g4s1.npz'))
    learners = load_learners(data_dir, bank)
    ref = {l: eap_all(bank, r) for l, r in learners.items()}
    # 전체 응답을 다 써도 목표 정밀도(sd <= τ)에 못 닿는 학생은 비교가 의미 없으므로 제외
    n_all = len(learners)
    learners = {l: r for l, r in learners.items() if ref[l][1] <= TAU}
    n_prec = len(learners)
    # 단원 조건을 걸려면 6단원 문항을 모두 받을 수 있어야 하므로, 6단원을 다 푼 학생만 쓴다
    # (조건 유무 모두 같은 학생 집합으로 비교)
    learners = {l: r for l, r in learners.items()
                if np.all(np.bincount(bank.unit[list(r)], minlength=bank.n_units) > 0)}
    print(f'전체 {n_all}명 -> 전체 응답으로 sd <= {TAU}: {n_prec}명 -> 6단원 모두 응답: {len(learners)}명 평가')
    n_resp = np.array([len(r) for r in learners.values()])
    print(f'Validation 학생 {len(learners)}명, 학생당 1학기 응답 중앙값 {np.median(n_resp):.0f} '
          f'(최소 {n_resp.min()}, 최대 {n_resp.max()}), 전체 응답 기준 sd 중앙값 '
          f'{np.median([ref[l][1] for l in learners]):.3f}')

    res = {}
    for constrained in [False, True]:
        rules = dict(RULES_CONSTRAINED if constrained else RULES)
        for p in models:
            tag = os.path.basename(p)[:-3]
            if f'_c{int(constrained)}_' not in tag:
                continue
            net = QNet(bank); net.load_state_dict(torch.load(p)); net.eval()
            rules[tag] = (lambda n: (lambda ep: greedy(n, ep)))(net)
        for name, pol in rules.items():
            s = run(bank, learners, ref, pol, constrained)
            res[f'c{int(constrained)}/{name}'] = s
            print(f"con={int(constrained)} {name:16s} len {s['length']:5.2f} ± {s['length_ci']:.2f}  "
                  f"reach {s['reached']:.3f}  rmse_vs_ref {s['rmse_vs_ref']:.3f}", flush=True)
    json.dump(res, open(os.path.join(res_dir, 'replay.json'), 'w'))


if __name__ == '__main__':
    main()
