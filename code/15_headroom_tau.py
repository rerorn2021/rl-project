"""검사 길이에 따른 계획 여지 곡선 (학습 없음).

정밀도 기준 τ(종료 sd)를 바꿔 검사 길이를 바꾸고, 각 τ에서 rollout 계획이 MFI보다 몇 문항 짧은지 잰다.
설정은 08_lookahead.py의 단원 조건 없음 실행과 같다: 응시자 1,000명(normal, seed 12345, 응시자별 짝),
후보 상위 K=16개, 가상 진행 M=64번, H=30. τ만 바꾼다.

사용법
  계산 (응시자 구간 하나):  py code/15_headroom_tau.py run <tau> <k0> <k1>
      → results/headroom_tau/tau<tau>_<k0>_<k1>.json
  합치기:                    py code/15_headroom_tau.py merge
      → results/headroom_tau.md, results/headroom_tau.png
  τ=0.4는 08_lookahead.py 결과(results/lookahead_N1000_K16_M64.json)를 그대로 쓴다.
"""
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'results', 'headroom_tau')
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location('look', os.path.join(HERE, '08_lookahead.py'))
look = importlib.util.module_from_spec(spec); spec.loader.exec_module(look)
K, M, N = 16, 64, 1000


def run(tau, k0, k1):
    from baselines import sample_thetas
    from cat_env import Bank
    bank_path = os.path.join(ROOT, 'data', 'bank_g4s1.npz')
    look.BANK = Bank(bank_path); look.CFG = {'K': K, 'M': M}; look.TAU = tau
    thetas = sample_thetas('normal', 1000, np.random.default_rng(look.EVAL_SEED), look.BANK)[:N]
    res = {'tau': tau, 'k0': k0, 'k1': k1, 'K': K, 'M': M}
    for rule in ['base', 'rollout']:
        t0 = time.time()
        r = [look.run_one((k, thetas[k], False, rule)) for k in range(k0, k1)]
        res[rule] = {'L': [int(x[1]) for x in r], 'err': [float(x[2]) for x in r],
                     'reached': [bool(x[3]) for x in r], 'sec': time.time() - t0}
        print(f"tau {tau} [{k0},{k1}) {rule}: len {np.mean(res[rule]['L']):.3f} ({res[rule]['sec']:.0f}s)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f'tau{tau}_{k0}_{k1}.json'), 'w'))


def merge():
    rows = {}
    for f in glob.glob(os.path.join(OUT, 'tau*.json')):
        d = json.load(open(f))
        r = rows.setdefault(d['tau'], {'k': [], 'base': [], 'roll': [], 'rb': [], 'rr': [], 'eb': [], 'er': []})
        r['k'] += list(range(d['k0'], d['k1']))
        r['base'] += d['base']['L']; r['roll'] += d['rollout']['L']
        r['rb'] += d['base']['reached']; r['rr'] += d['rollout']['reached']
        r['eb'] += d['base']['err']; r['er'] += d['rollout']['err']
    table = []
    for tau, r in rows.items():
        n = len(r['k'])
        b, ro = np.array(r['base'], float), np.array(r['roll'], float)
        d = ro - b
        table.append(dict(tau=tau, n=n, base=b.mean(), roll=ro.mean(), diff=d.mean(),
                          ci=1.96 * d.std(ddof=1) / np.sqrt(n), rel=d.mean() / b.mean(),
                          reach_b=np.mean(r['rb']), reach_r=np.mean(r['rr']),
                          rmse_b=np.sqrt(np.mean(np.square(r['eb']))), rmse_r=np.sqrt(np.mean(np.square(r['er']))),
                          src='15_headroom_tau'))
    lk = os.path.join(ROOT, 'results', 'lookahead_N1000_K16_M64.json')
    if os.path.exists(lk) and 0.4 not in rows:
        R = json.load(open(lk))['results']
        b, ro = R['c0/base'], R['c0/rollout']
        table.append(dict(tau=0.4, n=1000, base=b['length'], roll=ro['length'], diff=ro['diff_vs_base'],
                          ci=ro['diff_ci'], rel=ro['diff_vs_base'] / b['length'], reach_b=b['reached'],
                          reach_r=ro['reached'], rmse_b=b['rmse'], rmse_r=ro['rmse'], src='08_lookahead'))
    table.sort(key=lambda x: -x['tau'])
    lines = ['# 검사 길이에 따른 계획 여지 (단원 조건 없음, 학습 없음)', '',
             '정밀도 기준 τ를 낮추면 검사가 길어진다. 각 τ에서 rollout 계획(후보 16개 × 가상 진행 64번)이 MFI보다 몇 문항 짧은지 '
             '응시자 1,000명(N(0,1), seed 12345, 응시자별 짝)으로 쟀다. 음수 = rollout이 더 짧음 = 계획으로 줄일 여지.', '',
             '| τ | 응시자 | MFI 길이 | rollout 길이 | 차이 [95% CI] | 상대 차이 | 도달률 MFI/rollout | RMSE MFI/rollout | 출처 |',
             '|---:|---:|---:|---:|---|---:|---|---|---|']
    for t in table:
        lines.append(f"| {t['tau']} | {t['n']} | {t['base']:.2f} | {t['roll']:.2f} | {t['diff']:+.3f} "
                     f"[{t['diff'] - t['ci']:+.3f}, {t['diff'] + t['ci']:+.3f}] | {100 * t['rel']:+.1f}% | "
                     f"{t['reach_b']:.3f}/{t['reach_r']:.3f} | {t['rmse_b']:.3f}/{t['rmse_r']:.3f} | {t['src']} |")
    incomplete = [t['tau'] for t in table if t['n'] < N]
    if incomplete:
        lines += ['', f'**아직 덜 끝난 τ: {incomplete}** (응시자 수가 1,000 미만인 행은 중간 결과)']
    open(os.path.join(ROOT, 'results', 'headroom_tau.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    x = [t['base'] for t in table]; y = [-t['diff'] for t in table]; e = [t['ci'] for t in table]
    ax.errorbar(x, y, yerr=e, fmt='o-', color='#2a6fbb', capsize=4)
    for t in table:
        ax.annotate(f"τ={t['tau']}", (t['base'], -t['diff']), textcoords='offset points', xytext=(6, -12), fontsize=9)
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_xlabel('MFI 평균 검사 길이 (문항)'); ax.set_ylabel('계획으로 줄인 문항 수 (MFI - rollout)')
    ax.set_title('검사가 길수록 계획 여지가 커지는가')
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'headroom_tau.png'), dpi=150)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    else:
        merge()
