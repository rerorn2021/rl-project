"""RL과 기존 규칙의 '문항 수 차이'에 대한 신뢰구간 (강의 10장: 두 평균이 아니라 차이의 구간으로 판단).

사용법 (작업 폴더에서):
    py code/13_diff_ci.py data/bank_g4s1.npz results

하는 일
1. 기존 규칙(MFI, MEPV, MFI-first, MEPV-first, MFI-late)을 03_baselines_sim.py와 같은 응시자
   (EVAL_SEED=12345, 응시자 k 난수 default_rng([12345, k]), 1,000명, τ=0.4, H=30)에 다시 돌려
   응시자별 문항 수 L을 얻는다. 평균이 results/baselines_sim.csv와 같은지 먼저 확인한다.
2. RL 결과 json(final[dist]['L'])을 다음 폴더에서 자동으로 모은다. 없으면 건너뛴다.
   results/rl, results/rl_pg, results/rl_tuned, results/rl_ablation/*
3. 차이 D[s, k] = L_RL(seed s, 응시자 k) - L_기준선(응시자 k) 에 대해
   - seed 수준: seed별 평균 차이(5개) -> t분포 95% CI, 부트스트랩 95% CI(1만 번)
   - 응시자 짝지은 차이: seed마다 응시자 평균 차이와 t 95% CI
   - 계층 부트스트랩: seed와 응시자를 각각 복원 재표본(응시자는 seed 사이에 같은 사람이므로
     한 번 뽑은 응시자 집합을 모든 seed에 함께 씀) -> 전체 95% CI(1만 번)
4. 실제 학생 65명 재생(results/replay.json, 그리고 있으면 results/rl_*/replay*.json)도 같은 방식.
5. 결과를 results/diff_ci.md에 쓴다.
"""
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

# t분포 0.975 분위수 (scipy 없이). 작은 자유도는 표값, 큰 자유도는 Cornish-Fisher 전개(오차 < 1e-4).
_T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060,
         9: 2.2622, 10: 2.2281, 11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
         16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860}


def t975(df):
    if df in _T975:
        return _T975[df]
    z = 1.959963984540054
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))

sys.path.insert(0, os.path.dirname(__file__))
from baselines import RULES, RULES_CONSTRAINED, run_episode, sample_thetas, summarize  # noqa: E402
from cat_env import Bank  # noqa: E402

N_EVAL, EVAL_SEED, H, TAU, UMIN, UMAX = 1000, 12345, 30, 0.4, 1, 5
DISTS = ['normal', 'empirical', 'uniform']
PAIRS = {0: ['MFI', 'MEPV'], 1: ['MFI-first', 'MEPV-first', 'MFI-late']}
B = 10_000
BOOT_SEED = 20261209
TAG = re.compile(r'^(?P<algo>[a-z]+)_c(?P<c>[01])_s(?P<s>\d+)$')


# ---------------- 기준선 다시 돌리기 ----------------
def baseline_L(bank, res_dir):
    ref = {}
    with open(os.path.join(res_dir, 'baselines_sim.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            ref[(r['dist'], float(r['tau']), r['constrained'] == 'True', r['rule'])] = float(r['length'])
    out = {}
    for dist in DISTS:
        thetas = sample_thetas(dist, N_EVAL, np.random.default_rng(EVAL_SEED), bank)
        for c, names in PAIRS.items():
            rules = RULES_CONSTRAINED if c else RULES
            for name in names:
                eps = [run_episode(bank, rules[name], np.random.default_rng([EVAL_SEED, k]), theta=th,
                                   tau=TAU, H=H, constrained=bool(c), umin=UMIN, umax=UMAX)
                       for k, th in enumerate(thetas)]
                L = summarize(eps, thetas, bank.n)['L'].astype(float)
                want = ref[(dist, TAU, bool(c), name)]
                ok = abs(round(L.mean(), 3) - want) < 1e-9
                print(f'baseline {dist:9s} c{c} {name:10s} mean {L.mean():.3f}  csv {want:.3f}  '
                      f'{"OK" if ok else "MISMATCH"}', flush=True)
                if not ok:
                    raise SystemExit('기준선 평균이 baselines_sim.csv와 다릅니다. 응시자/난수 규칙을 확인하세요.')
                out[(dist, c, name)] = L
    return out


# ---------------- RL 결과 모으기 ----------------
def collect_rl(res_dir):
    pats = [('rl', 'rl/*.json'), ('rl_pg', 'rl_pg/*.json'), ('rl_tuned', 'rl_tuned/*.json'),
            ('rl_ablation', 'rl_ablation/*/*.json')]
    runs = defaultdict(dict)   # (source, algo, c) -> {seed: final}
    for src, pat in pats:
        for p in sorted(glob.glob(os.path.join(res_dir, pat))):
            m = TAG.match(os.path.basename(p)[:-5])
            if not m:
                continue                      # _time 등 다른 실험은 제외
            try:
                d = json.load(open(p, encoding='utf-8'))
            except Exception as e:            # 다른 실행이 쓰는 중인 파일
                print(f'skip {p}: {e}'); continue
            a = d.get('args', {})
            if a.get('eval_seed', EVAL_SEED) != EVAL_SEED or a.get('time_cost'):
                print(f'skip {p}: 평가 응시자가 다름'); continue
            fin = d.get('final', {})
            if not all(len(fin.get(dist, {}).get('L', [])) == N_EVAL for dist in DISTS):
                print(f'skip {p}: 응시자별 L 없음'); continue
            label = src if src != 'rl_ablation' else f'rl_ablation/{os.path.basename(os.path.dirname(p))}'
            runs[(label, m['algo'], int(m['c']))][int(m['s'])] = fin
    return runs


def collect_replay(res_dir):
    """replay json -> {c: {'base': {name: L}, 'rl': {(source, algo): {seed: L}}}}"""
    files = [('rl', os.path.join(res_dir, 'replay.json'))]
    for p in sorted(glob.glob(os.path.join(res_dir, 'rl_*', '**', 'replay*.json'), recursive=True)):
        files.append((os.path.relpath(os.path.dirname(p), res_dir).replace('\\', '/'), p))
    out = {0: {'base': {}, 'rl': defaultdict(dict)}, 1: {'base': {}, 'rl': defaultdict(dict)}}
    for src, p in files:
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding='utf-8'))
        for key, v in d.items():
            cs, name = key.split('/', 1)
            c = int(cs[1])
            m = TAG.match(name)
            if m:
                out[c]['rl'][(src, m['algo'])][int(m['s'])] = np.array(v['L'], float)
            elif src == 'rl':
                out[c]['base'][name] = np.array(v['L'], float)
    return out


# ---------------- 구간 계산 ----------------
def t_ci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan
    h = t975(n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def analyze(D, rng):
    """D: (S, N) 차이 행렬. seed 수준, seed별 짝지은, 계층 부트스트랩 결과."""
    S, N = D.shape
    seed_means = D.mean(1)
    m, tlo, thi = t_ci(seed_means)
    bs = seed_means[rng.integers(0, S, (B, S))].mean(1)
    blo, bhi = np.percentile(bs, [2.5, 97.5])
    per_seed = [t_ci(D[s]) for s in range(S)]
    hb = np.empty(B)
    for b in range(B):
        si = rng.integers(0, S, S)
        ki = rng.integers(0, N, N)
        hb[b] = D[si][:, ki].mean()
    hlo, hhi = np.percentile(hb, [2.5, 97.5])
    return {'S': S, 'N': N, 'mean': m, 't': (tlo, thi), 'boot': (blo, bhi), 'hier': (hlo, hhi),
            'per_seed': per_seed, 'seed_means': seed_means}


def zero_in(lo, hi):
    return lo <= 0 <= hi


def verdict(r):
    lo, hi = r['hier']
    if zero_in(lo, hi):
        return '0 포함 (차이 불분명)'
    return 'RL이 더 적음' if hi < 0 else 'RL이 더 많음'


def fmt_ci(ci, d=2):
    return f'[{ci[0]:+.{d}f}, {ci[1]:+.{d}f}]' if not np.isnan(ci[0]) else '-'


def mark(ci):
    return '포함' if zero_in(*ci) else '제외'


# ---------------- 출력 ----------------
HEAD = ('| RL 결과 | 기준선 | seed 수 | 평균 차이 | seed t 95% CI | seed 부트스트랩 95% CI | '
        '계층 부트스트랩 95% CI | 0 포함? (t / 부트 / 계층) | seed별 짝지은 CI 중 0 포함 | 판단 |')
SEP = '|' + '---|' * 10


def row(label, base, r):
    k0 = sum(zero_in(lo, hi) for _, lo, hi in r['per_seed'])
    return (f"| {label} | {base} | {r['S']} | {r['mean']:+.2f} | {fmt_ci(r['t'])} | {fmt_ci(r['boot'])} | "
            f"{fmt_ci(r['hier'])} | {mark(r['t']) if r['S'] > 1 else '-'} / {mark(r['boot'])} / {mark(r['hier'])} | "
            f"{k0}/{r['S']} | {verdict(r)} |")


def detail_row(label, base, r):
    cells = ', '.join(f"s{i}: {m:+.2f} {fmt_ci((lo, hi))}" for i, (m, lo, hi) in enumerate(r['per_seed']))
    return f'| {label} | {base} | {cells} |'


def main():
    bank_path, res_dir = sys.argv[1], sys.argv[2]
    bank = Bank(bank_path)
    rng = np.random.default_rng(BOOT_SEED)

    runs = collect_rl(res_dir)
    print('RL 묶음:', {f'{k[0]}:{k[1]}_c{k[2]}': sorted(v) for k, v in runs.items()}, flush=True)
    base = baseline_L(bank, res_dir)

    sim = []   # (dist, c, label, basename, result)
    for (src, algo, c), seeds in sorted(runs.items(), key=lambda kv: (kv[0][2], kv[0][0] != 'rl', kv[0])):
        label = algo if src == 'rl' else f'{src}:{algo}'
        ss = sorted(seeds)
        for dist in DISTS:
            Lrl = np.array([seeds[s][dist]['L'] for s in ss], float)
            for bname in PAIRS[c]:
                D = Lrl - base[(dist, c, bname)][None]
                sim.append((dist, c, f'{label} (s{",".join(map(str, ss))})', bname, analyze(D, rng)))

    rep = collect_replay(res_dir)
    real = []
    for c in [0, 1]:
        for (src, algo), seeds in sorted(rep[c]['rl'].items(), key=lambda kv: (kv[0][0] != 'rl', kv[0])):
            label = algo if src == 'rl' else f'{src}:{algo}'
            ss = sorted(seeds)
            Lrl = np.stack([seeds[s] for s in ss])
            for bname in PAIRS[c]:
                if bname not in rep[c]['base']:
                    continue
                D = Lrl - rep[c]['base'][bname][None]
                real.append((c, f'{label} (s{",".join(map(str, ss))})', bname, analyze(D, rng)))

    # ---- 표 ----
    md = ['# RL − 기준선 문항 수 차이의 95% 신뢰구간', '',
          '차이 = L(RL) − L(기준선). 음수면 RL이 문항을 덜 씀. 같은 응시자끼리 짝지어 뺀 값이다.', '',
          f'- 가짜 학생: 응시자 {N_EVAL}명, EVAL_SEED={EVAL_SEED}, 응시자 k의 난수 `default_rng([{EVAL_SEED}, k])`, '
          f'τ={TAU}, H={H}, 단원 {UMIN}~{UMAX}. 기준선은 이 스크립트가 같은 응시자에 다시 돌렸고, '
          '평균이 `results/baselines_sim.csv`와 모두 같음을 확인했다.',
          '- 실제 학생: `results/replay.json`의 65명 (방법마다 같은 학생 순서).',
          '- **seed 수준**: seed별 평균 차이(seed 수만큼의 값)로 t분포 95% CI, 부트스트랩 95% CI(1만 번 재표본). '
          'seed가 5개뿐이라 부트스트랩 구간은 t 구간보다 좁게 나오는 경향이 있다(값 5개로는 꼬리를 못 봄).',
          '- **응시자 짝지은 차이**: seed마다 응시자별 차이의 평균과 t 95% CI(맨 아래 부록 표).',
          '- **계층 부트스트랩**: seed를 복원 재표본하고, 응시자를 복원 재표본(같은 응시자 집합을 뽑힌 모든 seed에 함께 사용)해 '
          '전체 평균 차이를 1만 번 다시 계산. seed 사이 흔들림과 응시자 표본 흔들림을 함께 반영한다. '
          '"판단" 열은 이 구간 기준.',
          f'- 부트스트랩 난수 seed {BOOT_SEED}.', '']

    for c in [0, 1]:
        md.append(f"## 가짜 학생 — 단원 조건 {'있음' if c else '없음'}")
        for dist in DISTS:
            rows = [x for x in sim if x[0] == dist and x[1] == c]
            if not rows:
                continue
            md += ['', f'### θ 분포: {dist}', '', HEAD, SEP]
            md += [row(lab, bn, r) for _, _, lab, bn, r in rows]
        md.append('')

    md.append('## 실제 학생 65명 재생 (τ=0.4)')
    for c in [0, 1]:
        rows = [x for x in real if x[0] == c]
        if rows:
            md += ['', f"### 단원 조건 {'있음' if c else '없음'}", '', HEAD, SEP]
            md += [row(lab, bn, r) for _, lab, bn, r in rows]
    md.append('')

    # ---- 보고서 문장 ----
    def pick(lst, **kw):
        for x in lst:
            if all(x[i] == v for i, v in kw.items()):
                return x[-1]
    md += ['## 보고서에 쓸 문장', '']
    sents = []
    for algo in ['dqn', 'ddqn']:
        r0 = next((x[-1] for x in sim if x[0] == 'normal' and x[1] == 0 and x[2].startswith(algo + ' ') and x[3] == 'MFI'), None)
        r1 = next((x[-1] for x in sim if x[0] == 'normal' and x[1] == 1 and x[2].startswith(algo + ' ') and x[3] == 'MFI-first'), None)
        q1 = next((x[-1] for x in real if x[0] == 1 and x[1].startswith(algo + ' ') and x[2] == 'MFI-first'), None)
        if r0 is not None and r1 is not None:
            sents.append((algo, r0, r1, q1))
    if sents:
        algo, r0, r1, q1 = sents[0]
        md.append(f'- 단원 조건이 없을 때 {algo.upper()}은 MFI보다 응시자당 평균 {r0["mean"]:+.2f}문항을 썼고, '
                  f'차이의 95% 신뢰구간(seed·응시자 계층 부트스트랩)은 {fmt_ci(r0["hier"])}로 '
                  f'{"0을 포함해 두 방법의 차이가 분명하지 않다" if zero_in(*r0["hier"]) else ("0보다 작아 RL이 더 짧다" if r0["hier"][1] < 0 else "0보다 커서 RL이 더 길다")}'
                  f'(정규분포 응시자 1,000명, seed {r0["S"]}개).')
        rl1 = next((x[-1] for x in sim if x[0] == 'normal' and x[1] == 1 and x[2].startswith(algo + ' ') and x[3] == 'MFI-late'), None)
        late = (f' 반면 MFI-late보다는 {rl1["mean"]:+.2f}문항(95% CI {fmt_ci(rl1["hier"])})'
                f'{"으로 차이가 분명하지 않다" if zero_in(*rl1["hier"]) else ("으로 더 짧다" if rl1["hier"][1] < 0 else "으로 더 길다")}.'
                if rl1 is not None else '')
        md.append(f'- 단원 조건이 있을 때 가장 짧은 기존 규칙인 MFI-first와 비교하면 차이는 {r1["mean"]:+.2f}문항, '
                  f'95% CI {fmt_ci(r1["hier"])}로 '
                  f'{"0을 포함한다" if zero_in(*r1["hier"]) else ("RL이 더 짧다" if r1["hier"][1] < 0 else "RL이 더 길다")}'
                  f'(seed 5개만 보는 t 구간 {fmt_ci(r1["t"])}).' + late)
        if q1 is not None:
            md.append(f'- 실제 학생 65명 재생에서도 MFI-first 대비 차이는 {q1["mean"]:+.2f}문항, '
                      f'95% CI {fmt_ci(q1["hier"])}로 '
                      f'{"0을 포함한다" if zero_in(*q1["hier"]) else ("RL이 더 짧다" if q1["hier"][1] < 0 else "RL이 더 길다")}.')
    md.append('')

    # ---- 부록 ----
    md += ['## 부록: seed별 응시자 짝지은 차이 (평균과 t 95% CI)', '']
    for c in [0, 1]:
        for dist in DISTS:
            rows = [x for x in sim if x[0] == dist and x[1] == c]
            if rows:
                md += [f"### 가짜 학생, 조건 {'있음' if c else '없음'}, {dist}", '',
                       '| RL 결과 | 기준선 | seed별 평균 차이 [95% CI] |', '|---|---|---|']
                md += [detail_row(lab, bn, r) for _, _, lab, bn, r in rows] + ['']
    for c in [0, 1]:
        rows = [x for x in real if x[0] == c]
        if rows:
            md += [f"### 실제 학생 65명, 조건 {'있음' if c else '없음'}", '',
                   '| RL 결과 | 기준선 | seed별 평균 차이 [95% CI] |', '|---|---|---|']
            md += [detail_row(lab, bn, r) for _, lab, bn, r in rows] + ['']

    md += ['## 다시 돌리기', '',
           '추가 실험 결과(`results/rl_pg/`, `results/rl_tuned/`, `results/rl_ablation/*/`의 '
           '`<algo>_c<0|1>_s<seed>.json`, 실제 학생은 `results/rl_*/replay*.json`)가 생기면 자동으로 표에 들어간다. '
           '평가 응시자가 다른 파일(eval_seed≠12345)이나 시간 비용 실험(`_time`)은 건너뛴다. 작업 폴더에서:', '',
           '```powershell', 'py code/13_diff_ci.py data/bank_g4s1.npz results', '```', '']

    out = os.path.join(res_dir, 'diff_ci.md')
    open(out, 'w', encoding='utf-8').write('\n'.join(md))
    print('wrote', out)


if __name__ == '__main__':
    main()
