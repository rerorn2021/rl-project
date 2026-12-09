"""double DQN 하이퍼파라미터 비교 정리 (τ = 0.4). 단원 조건 없음(c0)·있음(c1) 각각.

비교하는 설정 (c = 0 또는 1)
  기본     : results/rl/ddqn_c{c}_s*.json                      (1만 에피소드, 학습 학생 N(0,1))
  ep30k    : results/rl_ablation/c{c}_ep30k/ddqn_c{c}_s*.json   (3만 에피소드, 학습 학생 N(0,1))
  unif10k  : results/rl_ablation/c{c}_unif10k/ddqn_c{c}_s*.json (1만 에피소드, 학습 학생 U(-3,3))
기준선: results/baselines_sim.csv 의 τ = 0.4 (조건 없음: MFI·MEPV, 조건 있음: MFI-first 등).
θ 구간별 문항 수를 위해 기준 규칙(MFI / MFI-first)을 같은 U(-3,3) 평가 학생 1,000명에 다시 돌린다.

사용법:  py code/11_ablation_summary.py
출력:    results/ablation_summary.md, results/ablation_curve.png
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from baselines import RULES_CONSTRAINED, run_episode, sample_thetas  # noqa: E402
from cat_env import Bank  # noqa: E402

T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}
EVAL_SEED, TAU, H = 12345, 0.4, 30
DISTS = ['normal', 'empirical', 'uniform']
BINS = [(-3, -2), (-2, -1), (-1, 1), (1, 2), (2, 3)]
RULES = {0: ['MFI', 'MEPV'], 1: ['MFI-first', 'MEPV-first', 'MFI-late', 'MEPV-late']}
REF = {0: 'MFI', 1: 'MFI-first'}
COLORS = ['tab:gray', 'tab:blue', 'tab:orange']
NOTES = 'results/ablation_notes.md'   # 사람이 쓴 해석 (있으면 요약 끝에 붙임)


def settings(c):
    return [('기본 (1만, normal)', f'results/rl/ddqn_c{c}_s*.json'),
            ('학습량 3만 (normal)', f'results/rl_ablation/c{c}_ep30k/ddqn_c{c}_s*.json'),
            ('균등분포 학습 (1만, uniform)', f'results/rl_ablation/c{c}_unif10k/ddqn_c{c}_s*.json')]


def mean_ci(xs):
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return xs.mean(), float('nan')
    return xs.mean(), T95.get(len(xs), 1.96) * xs.std(ddof=1) / np.sqrt(len(xs))


def fmt(m, h, d=2):
    return f'{m:.{d}f}' if np.isnan(h) else f'{m:.{d}f} ± {h:.{d}f}'


def section(c, bank, th, ax):
    runs = {name: [json.load(open(p)) for p in sorted(glob.glob(g))] for name, g in settings(c)}
    base = {(r['dist'], r['rule']): r for r in
            csv.DictReader(open('results/baselines_sim.csv', encoding='utf-8'))
            if float(r['tau']) == TAU and (r['constrained'] == 'True') == bool(c)}
    ref = REF[c]
    L = [f"## 단원 조건 {'있음' if c else '없음'}", '',
         '### 평균 문항 수 (작을수록 좋음)', '',
         '| 방법 | seed 수 | N(0,1) | 실제분포 | U(-3,3) |', '|---|---:|---:|---:|---:|']
    for r in RULES[c]:
        L.append(f'| {r} | – | ' + ' | '.join(f"{float(base[(d, r)]['length']):.2f}" for d in DISTS) + ' |')
    for name, ds in runs.items():
        if not ds:
            L.append(f'| DDQN {name} | 0 | (미완료) | | |'); continue
        cells = [fmt(*mean_ci([d['final'][dist]['length'] for d in ds])) for dist in DISTS]
        L.append(f'| **DDQN {name}** | {len(ds)} | ' + ' | '.join(cells) + ' |')

    L += ['', '### 정확도·도달률 (seed 평균)', '',
          '| 방법 | 분포 | 도달률 | RMSE | BIAS |', '|---|---|---:|---:|---:|']
    for dist in ['normal', 'uniform']:
        r = base[(dist, ref)]
        L.append(f"| {ref} | {dist} | {float(r['reached']):.3f} | {float(r['rmse']):.3f} | {float(r['bias']):+.3f} |")
        for name, ds in runs.items():
            if ds:
                f = [d['final'][dist] for d in ds]
                L.append(f'| DDQN {name} | {dist} | {np.mean([x["reached"] for x in f]):.3f} | '
                         f'{np.mean([x["rmse"] for x in f]):.3f} | {np.mean([x["bias"] for x in f]):+.3f} |')

    rl = np.array([run_episode(bank, RULES_CONSTRAINED[ref], np.random.default_rng([EVAL_SEED, k]),
                               theta=t, tau=TAU, H=H, constrained=bool(c), umin=1, umax=5).t
                   for k, t in enumerate(th)], float)
    print(f'c{c} {ref} uniform 재실행 평균 {rl.mean():.3f} (csv {base[("uniform", ref)]["length"]})')
    sel = [(th >= lo) & ((th < hi) if hi < 3 else (th <= hi)) for lo, hi in BINS]
    L += ['', '### θ 구간별 평균 문항 수 (U(-3,3) 평가 학생 1,000명)', '',
          '| 방법 | ' + ' | '.join(f'[{lo}, {hi})' for lo, hi in BINS) + ' |',
          '|---|' + '---:|' * len(BINS),
          '| 학생 수 | ' + ' | '.join(str(int(s.sum())) for s in sel) + ' |',
          f'| {ref} | ' + ' | '.join(f'{rl[s].mean():.2f}' for s in sel) + ' |']
    for name, ds in runs.items():
        if ds:
            Ls = [np.array(d['final']['uniform']['L'], float) for d in ds]
            L.append(f'| DDQN {name} | ' + ' | '.join(fmt(*mean_ci([x[s].mean() for x in Ls])) for s in sel) + ' |')

    for (name, ds), col in zip(runs.items(), COLORS):
        if not ds:
            continue
        n = min(len(d['curve']) for d in ds)
        x = np.array([q['episode'] for q in ds[0]['curve'][:n]])
        Y = np.array([[q['length'] for q in d['curve'][:n]] for d in ds])
        m = Y.mean(0)
        ax.plot(x, m, '-o', ms=3, color=col, label=f'DDQN {name} (seed {len(ds)}개)')
        if len(ds) > 1:
            h = T95.get(len(ds), 1.96) * Y.std(0, ddof=1) / np.sqrt(len(ds))
            ax.fill_between(x, m - h, m + h, color=col, alpha=0.2)
    for r, ls in zip(RULES[c][:2], ['--', ':']):
        v = float(base[('normal', r)]['length'])
        ax.axhline(v, color='k', ls=ls, lw=1, label=f'{r} ({v:.2f})')
    ax.set_title(f"단원 조건 {'있음' if c else '없음'}")
    ax.set_xlabel('학습 에피소드'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    return L + ['']


def main():
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    bank = Bank('data/bank_g4s1.npz')
    th = sample_thetas('uniform', 1000, np.random.default_rng(EVAL_SEED), bank)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    L = ['# double DQN 하이퍼파라미터 비교 (τ = 0.4)', '',
         '- 평가: 같은 가짜 학생 1,000명 × θ 분포 3종 (기준선과 동일). 학습 곡선은 N(0,1) 200명으로 1,000 에피소드마다 평가.',
         '- RL 값은 학습 seed별 평균 ± 95% 신뢰구간 (t분포). 기존 규칙은 결정적이라 한 번 실행.',
         '- 바꾼 것 외 설정(lr 5e-4, batch 64, 탐색 비율 0.4 등)은 같다. '
         'ε 감소는 전체 에피소드의 40%에 걸치므로 3만 설정은 탐색 기간도 3배다.', '']
    for c, ax in zip([0, 1], axes):
        L += section(c, bank, th, ax)
    axes[0].set_ylabel('평균 문항 수 (N(0,1) 200명)')
    axes[0].set_ylim(6, 15)
    fig.suptitle('double DQN 학습 곡선: 학습량·학습 학생 분포 비교 (τ=0.4)')
    fig.tight_layout(); fig.savefig('results/ablation_curve.png', dpi=150)
    L += ['![학습 곡선](ablation_curve.png)', '']
    if os.path.exists(NOTES):
        L += ['', open(NOTES, encoding='utf-8').read()]
    open('results/ablation_summary.md', 'w', encoding='utf-8').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
