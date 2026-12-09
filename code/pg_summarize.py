"""정책 경사(PPO)와 DQN/DDQN, 기존 규칙(MFI-first, MFI)을 나란히 정리한다.

사용법:
    py code/pg_summarize.py results

입력:  results/rl/*.json, results/rl_pg/*.json, results/baselines_sim.csv
출력:  results/pg_summary.md, results/pg_curve.png
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}
NAME = {'dqn': 'DQN', 'ddqn': 'DDQN', 'ppo': 'PPO (정책 경사)'}
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False


def mean_ci(xs):
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return xs.mean(), float('nan')
    return xs.mean(), T95.get(len(xs), 1.96) * xs.std(ddof=1) / np.sqrt(len(xs))


def main():
    res = sys.argv[1]
    runs = defaultdict(list)                       # (algo, c) -> [json]
    for p in sorted(glob.glob(os.path.join(res, 'rl', '*.json'))):
        d = json.load(open(p))
        if d['args'].get('time_cost'):
            continue
        runs[(d['args']['algo'], d['args']['constrained'])].append(d)
    for p in sorted(glob.glob(os.path.join(res, 'rl_pg', 'ppo_c*_s*.json'))):
        d = json.load(open(p))
        runs[('ppo', d['args']['constrained'])].append(d)
    base = [r for r in csv.DictReader(open(os.path.join(res, 'baselines_sim.csv'), encoding='utf-8'))
            if float(r['tau']) == 0.4]
    cs = sorted({c for (_, c) in runs if ('ppo', c) in runs})          # 조건 없음(0) 먼저

    lines = ['# 정책 경사(PPO) vs 가치 기반(DQN, DDQN) vs 기존 규칙 (τ = 0.4, 가짜 학생 1,000명)', '',
             'RL은 학습 seed별 평균 ± 95% 신뢰구간 (t분포, seed 수 n). 기존 규칙은 결정적이라 한 번 실행.',
             '평가는 모두 같은 응시자(EVAL_SEED = 12345)이고 RL은 탐욕(가장 높은 점수/확률) 정책으로 평가.',
             '모든 RL은 1만 에피소드. **PPO는 4개 설정 중 하나를 고름(학습 seed 100, 평가 seed 777로, `pg_tuning.md`), '
             'DQN/DDQN은 고정 설정.**',
             '학습 시간은 다른 실험과 CPU를 나눠 쓴 벽시계 시간이라 대략적인 값.', '',
             'PPO 설정: 정책 = DQN의 QNet과 같은 구조(문항 특징 공유)로 문항별 로짓, 마스크 밖은 확률 0인 softmax. '
             '가치 = 상태 MLP(64-64, tanh). 에피소드 32개마다 GAE(λ=0.95, γ=1) 이점으로 클리핑(ε=0.2) 목적함수를 '
             '4 epoch × 미니배치 128로 갱신. 정책 lr 3e-3, 가치 lr 1e-3, 엔트로피 보너스 0, 기울기 노름 1.', '']
    for dist in ['normal', 'empirical', 'uniform']:
        lines += [f'## θ 분포: {dist}', '',
                  '| 단원 조건 | 방법 | 문항 수 | 도달률 | RMSE | 최대 노출률 | 학습 시간(분) |',
                  '|---|---|---:|---:|---:|---:|---:|']
        for c in cs:
            rules = ['MFI-first', 'MEPV-first'] if c else ['MFI', 'MEPV']
            for r in base:
                if r['dist'] == dist and (r['constrained'] == 'True') == bool(c) and r['rule'] in rules:
                    lines.append(f"| {'있음' if c else '없음'} | {r['rule']} | {float(r['length']):.2f} | "
                                 f"{float(r['reached']):.3f} | {float(r['rmse']):.3f} | "
                                 f"{float(r['max_exposure']):.2f} | - |")
            for algo in ['dqn', 'ddqn', 'ppo']:
                ds = runs.get((algo, c), [])
                if not ds:
                    continue
                f = [d['final'][dist] for d in ds]
                cell = {k: mean_ci([x[k] for x in f]) for k in ['length', 'reached', 'rmse', 'max_exposure']}
                sec = np.mean([d['sec'] for d in ds]) / 60
                lines.append(f"| {'있음' if c else '없음'} | **{NAME[algo]}** (n={len(ds)}) | "
                             f"**{cell['length'][0]:.2f} ± {cell['length'][1]:.2f}** | {cell['reached'][0]:.3f} | "
                             f"{cell['rmse'][0]:.3f} | {cell['max_exposure'][0]:.2f} | {sec:.0f} |")
        lines.append('')

    # 실제 학생 응답 재생: results/replay.json(기준선, DQN, DDQN) + results/rl_pg/replay_ppo.json(PPO)
    rp, rpp = os.path.join(res, 'replay.json'), os.path.join(res, 'rl_pg', 'replay_ppo.json')
    if os.path.exists(rp) and os.path.exists(rpp):
        rep = {**json.load(open(rp)), **{k: v for k, v in json.load(open(rpp)).items() if '/ppo_' in k}}
        lines += ['## 실제 학생 응답 재생 (Validation 65명)', '',
                  '`code/05_replay.py`와 같은 학생(전체 응답 sd ≤ 0.4, 6단원 모두 응답한 65명, 조건 유무 같은 집합). '
                  'PPO는 `code/05b_replay_pg.py`. RL은 seed 5개 평균 ± seed 간 95% CI, 기준선은 학생 간 95% CI.', '',
                  '| 단원 조건 | 방법 | 문항 수 | 도달률 | 전체응답 θ와의 RMSE |', '|---|---|---:|---:|---:|']
        for c in [0, 1]:
            for name in (['MFI', 'MEPV'] if c == 0 else ['MFI-first', 'MEPV-first']):
                v = rep[f'c{c}/{name}']
                lines.append(f"| {'있음' if c else '없음'} | {name} | {v['length']:.2f} ± {v['length_ci']:.2f} | "
                             f"{v['reached']:.3f} | {v['rmse_vs_ref']:.3f} |")
            for algo in ['dqn', 'ddqn', 'ppo']:
                vs = [v for k, v in rep.items() if k.startswith(f'c{c}/{algo}_c{c}_s')]
                if not vs:
                    continue
                m, ci = mean_ci([v['length'] for v in vs])
                lines.append(f"| {'있음' if c else '없음'} | **{NAME[algo]}** (n={len(vs)}) | **{m:.2f} ± {ci:.2f}** | "
                             f"{np.mean([v['reached'] for v in vs]):.3f} | {np.mean([v['rmse_vs_ref'] for v in vs]):.3f} |")
        lines += ['', '진단(단원 조건 있음, 같은 65명): 사후 sd가 처음 0.4 이하가 된 시점 / 그 뒤 단원을 채우느라 더 낸 문항 수 (`code/05c_replay_diag.py`).',
                  'MFI-first 8.12 / 0.02, DDQN s0 8.52 / 0.35, PPO s0 8.32 / 1.89, PPO s4 8.78 / 2.15. '
                  '같은 학생의 θ로 가짜 응답을 만들면(모든 문항 사용 가능) PPO도 6.8 / 0.05~0.08.',
                  '즉 PPO는 정밀도 자체는 비슷하게 빨리 얻지만 단원 채우기를 뒤로 미루는 정책을 배웠고, '
                  '학생이 실제로 푼 문항만 쓸 수 있는 재생에서는 남은 단원 문항이 적어 미룬 대가가 커진다.', '']

    # 학습 곡선: 평가 문항 수(normal, 200명) vs 에피소드, seed 평균 ± 범위
    fig, axes = plt.subplots(1, len(cs), figsize=(6 * len(cs), 4), squeeze=False)
    colors = {'dqn': '#1f77b4', 'ddqn': '#2ca02c', 'ppo': '#d62728'}
    for ax, c in zip(axes[0], cs):
        for algo in ['dqn', 'ddqn', 'ppo']:
            ds = runs.get((algo, c), [])
            if not ds:
                continue
            n = min(len(d['curve']) for d in ds)
            x = np.array([pt['episode'] for pt in ds[0]['curve'][:n]])
            y = np.array([[pt['length'] for pt in d['curve'][:n]] for d in ds])
            ax.plot(x, y.mean(0), '-o', ms=3, color=colors[algo], label=f'{NAME[algo]} (n={len(ds)})')
            ax.fill_between(x, y.min(0), y.max(0), color=colors[algo], alpha=0.15)
        rule = 'MFI-first' if c else 'MFI'
        for r in base:
            if r['dist'] == 'normal' and (r['constrained'] == 'True') == bool(c) and r['rule'] == rule:
                ax.axhline(float(r['length']), color='k', ls='--', lw=1, label=rule)
        ax.set_title(f"단원 조건 {'있음' if c else '없음'}")
        ax.set_xlabel('학습 에피소드'); ax.set_ylabel('평균 문항 수 (평가 200명, normal)')
        ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(res, 'pg_curve.png'), dpi=150)

    open(os.path.join(res, 'pg_summary.md'), 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
