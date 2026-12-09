"""확장 실험 정리: Dueling double DQN, γ=0.95 double DQN을 주 실험 DQN·DDQN과 나란히.

출력: results/ext_summary.md, results/ext_curve.png
사용법: py code/13_ext_summary.py
"""
import csv
import glob
import json
import os

import numpy as np

T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}
DISTS = ['normal', 'empirical', 'uniform']
DNAME = {'normal': 'N(0,1)', 'empirical': '실제분포', 'uniform': 'U(-3,3)'}
ROOT = os.path.join(os.path.dirname(__file__), '..')
R = os.path.join(ROOT, 'results')

# (표시 이름, 파일 패턴(c 자리 {c}), 색)
METHODS = [
    ('DQN (주 실험, γ=1)', 'rl/dqn_c{c}_s*.json', 'tab:gray'),
    ('DDQN (주 실험, γ=1)', 'rl/ddqn_c{c}_s*.json', 'tab:blue'),
    ('Dueling DDQN (γ=1)', 'rl_ext/dueling_ddqn/ddqn_c{c}_s*.json', 'tab:red'),
    ('DDQN γ=0.95', 'rl_ext/gamma095_ddqn/ddqn_c{c}_s*.json', 'tab:green'),
]
RULES = {0: 'MFI', 1: 'MFI-first'}


def mean_ci(xs):
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return xs.mean(), float('nan')
    return xs.mean(), T95.get(len(xs), 1.96) * xs.std(ddof=1) / np.sqrt(len(xs))


def fmt(m, h, d=2):
    return f'{m:.{d}f}' if np.isnan(h) else f'{m:.{d}f} ± {h:.{d}f}'


def load(pat, c):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, pat.format(c=c))))]


def baselines():
    out = {}
    for row in csv.DictReader(open(os.path.join(R, 'baselines_sim.csv'), encoding='utf-8')):
        if abs(float(row['tau']) - 0.4) < 1e-9:
            out[(row['dist'], row['constrained'] == 'True', row['rule'])] = row
    return out


def main():
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    base = baselines()
    L = ['# 확장 실험: Dueling DQN과 할인율 γ=0.95 (τ = 0.4)', '',
         '- 모두 double DQN 기준, 학습 1만 에피소드, seed 0~4, 나머지 하이퍼파라미터는 주 실험과 같음.',
         '- Dueling: Q(s,j) = V(s) + A(s,j) − mean_{고를 수 있는 j} A(s,j). V는 상태 인코더 출력의 머리, A는 기존 문항 점수.',
         '- γ=0.95: 타깃 y = r + 0.95·(1−done)·max Q. 주 실험은 γ=1.',
         '- 평가: 주 실험과 같은 가짜 학생 1,000명 × θ 분포 3종. 값은 seed별 평균 ± 95% 신뢰구간(t분포, seed 수 기준).',
         '- 짝지은 차이: 같은 seed의 주 실험 DDQN(`results/rl/ddqn_c*_s*.json`)과 뺀 값의 평균 ± 95% CI. CI가 0을 포함하지 않으면 차이가 있다고 봄.',
         '- 코드: `code/dqn_ext.py`(기본값에서 `dqn.py`와 결과가 비트 단위로 같음을 짧은 실행으로 확인), 실행은 중앙 스케줄러(`code/jobs.tsv`, `code/scheduler.py`).', '']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for c in [0, 1]:
        L += [f"## 단원 조건 {'있음' if c else '없음'}", '',
              '### 평균 문항 수 (작을수록 좋음)', '',
              '| 방법 | seed 수 | N(0,1) | 실제분포 | U(-3,3) |', '|---|---:|---:|---:|---:|']
        rule = RULES[c]
        if all((d, bool(c), rule) in base for d in DISTS):
            L.append(f'| {rule} (규칙) | – | ' + ' | '.join(
                f"{float(base[(d, bool(c), rule)]['length']):.2f}" for d in DISTS) + ' |')
        acc = ['', '### 정확도·도달률 (N(0,1), seed 평균 ± 95% CI)', '',
               '| 방법 | 도달률 | RMSE | BIAS | 쓴 문항 비율 |', '|---|---:|---:|---:|---:|']
        ax = axes[c]
        ref = {d['args']['seed']: d for d in load(METHODS[1][1], c)}      # 주 실험 DDQN, seed별
        pair = ['', '### 기존 DDQN과 seed별 짝지은 차이 (확장 − DDQN, 음수 = 문항 수 감소; 평균 ± 95% CI)', '',
                '| 방법 | 짝 수 | 문항 수 N(0,1) | 실제분포 | U(-3,3) | RMSE N(0,1) |', '|---|---:|---:|---:|---:|---:|']
        for name, pat, col in METHODS:
            ds = load(pat, c)
            if 'rl_ext' in pat and len(ds) < 5:
                st = '(실행 계획 없음)' if 'gamma' in pat and c == 1 else '(진행 중)'
                L.append(f'| {name} | {len(ds)}/5 | {st} | | |')
                pair.append(f'| {name} | – | {st} | | | |')
                continue
            if not ds:
                continue
            if 'rl_ext' in pat:
                pr = [(d, ref[d['args']['seed']]) for d in ds if d['args']['seed'] in ref]
                cells = [fmt(*mean_ci([x['final'][dd]['length'] - y['final'][dd]['length'] for x, y in pr]))
                         for dd in DISTS]
                cells.append(fmt(*mean_ci([x['final']['normal']['rmse'] - y['final']['normal']['rmse']
                                           for x, y in pr]), 3))
                pair.append(f'| {name} | {len(pr)} | ' + ' | '.join(cells) + ' |')
            L.append(f'| **{name}** | {len(ds)} | ' + ' | '.join(
                fmt(*mean_ci([d['final'][dd]['length'] for d in ds])) for dd in DISTS) + ' |')
            acc.append(f'| {name} | ' + ' | '.join(
                fmt(*mean_ci([d['final']['normal'][k] for d in ds]), 3)
                for k in ['reached', 'rmse', 'bias', 'items_used']) + ' |')
            n = min(len(d['curve']) for d in ds)
            x = np.array([q['episode'] for q in ds[0]['curve'][:n]])
            Y = np.array([[q['length'] for q in d['curve'][:n]] for d in ds])
            m = Y.mean(0)
            ax.plot(x, m, '-o', ms=3, color=col, label=f'{name} (seed {len(ds)}개)')
            if len(ds) > 1:
                h = T95.get(len(ds), 1.96) * Y.std(0, ddof=1) / np.sqrt(len(ds))
                ax.fill_between(x, m - h, m + h, color=col, alpha=0.15)
        if (('normal', bool(c), rule)) in base:
            v = float(base[('normal', bool(c), rule)]['length'])
            ax.axhline(v, color='k', ls='--', lw=1, label=f'{rule} ({v:.2f})')
        ax.set_title(f"단원 조건 {'있음' if c else '없음'}")
        ax.set_xlabel('학습 에피소드'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        L += pair + acc + ['']
    axes[0].set_ylabel('평균 문항 수 (N(0,1) 학생 200명)')
    fig.suptitle('학습 곡선: 주 실험 DQN·DDQN vs Dueling DDQN, γ=0.95 (음영 = seed 95% CI)')
    fig.tight_layout()
    fig.savefig(os.path.join(R, 'ext_curve.png'), dpi=150)
    open(os.path.join(R, 'ext_summary.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
