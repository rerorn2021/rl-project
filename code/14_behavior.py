"""14: 학습된 RL 에이전트가 실제로 어떤 문항을 고르는지 분석 (학습 없음).

강의 10장 "Watch the agent": 리턴(검사 길이)만 보지 말고 행동을 직접 본다.

같은 응시자 1,000명 (θ ~ N(0,1), EVAL_SEED=12345, 응시자 k 난수 default_rng([12345, k]))에서
기존 규칙(MFI, MFI-first, MFI-late)과 RL(DQN·DDQN seed 0~4, 있으면 PPO·튜닝 DQN)의 검사를 기록하고
매 단계마다 "그 상태에서 MFI라면 무엇을 골랐을지"를 함께 계산한다.

사용법:
    py code/14_behavior.py            # 결과: results/behavior.md, results/behavior_*.png
"""
import glob
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from baselines import RULES_CONSTRAINED, cover_first, pick_mfi, sample_thetas  # noqa: E402
from cat_env import Bank, CATEpisode  # noqa: E402
from dqn import EVAL_SEED, H, TAU, UMAX, UMIN, QNet, greedy  # noqa: E402

torch.set_num_threads(1)
ROOT = os.path.join(os.path.dirname(__file__), '..')
RES = os.path.join(ROOT, 'results')
N = 1000
SEEDS = range(5)
MAXSTEP = 12          # 단계별 표·그림은 1~12번째 문항까지

pick_mfi_first = cover_first(pick_mfi)


def info_at(bk, theta):
    p = 1 / (1 + np.exp(-bk.a * (theta - bk.b)))
    return bk.a ** 2 * p * (1 - p)


def run(bank, policy, thetas, constrained):
    """정책으로 응시자 N명을 검사하며 단계별 기록을 남긴다."""
    steps = []      # (k, t, j, mfi_j, mfifirst_j, ratio, |b-θ̂|, a, sd)
    eps = []
    for k, th in enumerate(thetas):
        ep = CATEpisode(bank, np.random.default_rng([EVAL_SEED, k]), theta=th, tau=TAU, H=H,
                        constrained=constrained, umin=UMIN, umax=UMAX)
        unit_first = {}
        while not ep.done:
            m = ep.mask()
            inf = info_at(bank, ep.mean)
            inf_m = np.where(m, inf, -np.inf)
            mfi_j = int(np.argmax(inf_m))
            mf_j = pick_mfi_first(ep) if constrained else mfi_j
            j = policy(ep)
            steps.append((k, ep.t + 1, j, mfi_j, mf_j, inf[j] / inf_m.max(),
                          abs(bank.b[j] - ep.mean), bank.a[j], ep.sd))
            u = bank.unit[j]
            if u not in unit_first:
                unit_first[u] = ep.t + 1
            ep.step(j)
        ep.unit_first = unit_first
        eps.append(ep)
    S = np.array(steps, dtype=float)
    return {'S': S, 'eps': eps, 'L': np.array([e.t for e in eps])}


def per_step(S, col, agg=np.mean):
    t = S[:, 1].astype(int)
    return np.array([agg(S[t == s, col]) if (t == s).any() else np.nan for s in range(1, MAXSTEP + 1)])


def load_models(bank):
    """{(조건, 이름): [(seed 태그, 정책 함수), ...]}"""
    models, notes = {}, []
    for c in (0, 1):
        for algo in ('dqn', 'ddqn'):
            lst = []
            for s in SEEDS:
                p = os.path.join(RES, 'rl', f'{algo}_c{c}_s{s}.pt')
                net = QNet(bank); net.load_state_dict(torch.load(p, map_location='cpu')); net.eval()
                lst.append((f's{s}', net))
            models[(c, algo.upper())] = lst
    # 추가 모델: PPO (pg.py: {'pi': QNet state_dict, 'v': ...}), 튜닝 DQN (QNet state_dict)
    extra = [('PPO', 'rl_pg', 'ppo_c{c}_s*.pt', 'pi')]
    for d in sorted(glob.glob(os.path.join(RES, 'rl_tuned*'))):
        extra.append(('tuned-' + '{algo}', os.path.basename(d), '{algo}_c{c}_s*.pt', None))
    for name, sub, pat, key in extra:
        for c in (0, 1):
            algos = ('dqn', 'ddqn') if '{algo}' in pat else (None,)
            for algo in algos:
                files = sorted(glob.glob(os.path.join(RES, sub, pat.format(c=c, algo=algo))))
                files = [f for f in files if '_time' not in f]
                lst = []
                for f in files:
                    try:
                        sd = torch.load(f, map_location='cpu')
                        net = QNet(bank); net.load_state_dict(sd[key] if key else sd); net.eval()
                        lst.append((os.path.basename(f)[:-3].split('_')[-1], net))
                    except Exception as e:   # noqa: BLE001
                        notes.append(f'{f}: 불러오기 실패 ({type(e).__name__})')
                nm = name.format(algo=(algo or '').upper())
                if lst:
                    models[(c, nm)] = lst
                    notes.append(f'{sub}/{pat.format(c=c, algo=algo)}: {len(lst)}개 포함')
                else:
                    notes.append(f'{sub}/{pat.format(c=c, algo=algo)}: 파일 없음 → 건너뜀')
    return models, notes


def fmt(x, d=2):
    return '—' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'


def main():
    t0 = time.time()
    bank = Bank(os.path.join(ROOT, 'data', 'bank_g4s1.npz'))
    thetas = sample_thetas('normal', N, np.random.default_rng(EVAL_SEED), bank)
    models, notes = load_models(bank)
    uname = [str(u) for u in bank.unit_names]

    R = {}   # (c, 이름) -> [run 결과 (seed별)]
    for c in (0, 1):
        rules = ['MFI'] if c == 0 else ['MFI-first', 'MFI-late']
        for r in rules:
            R[(c, r)] = [('rule', run(bank, RULES_CONSTRAINED[r], thetas, bool(c)))]
            print(f'c{c} {r:10s} len {R[(c, r)][0][1]["L"].mean():.2f} ({time.time() - t0:.0f}s)', flush=True)
        for (cc, nm), lst in models.items():
            if cc != c:
                continue
            R[(c, nm)] = []
            for tag, net in lst:
                out = run(bank, lambda ep, net=net: greedy(net, ep), thetas, bool(c))
                R[(c, nm)].append((tag, out))
                print(f'c{c} {nm:10s} {tag} len {out["L"].mean():.2f} ({time.time() - t0:.0f}s)', flush=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']   # θ, − 는 DejaVu로
    plt.rcParams['axes.unicode_minus'] = False

    md = ['# 에이전트가 실제로 고르는 문항 (Watch the agent)', '',
          f'가짜 학생 1,000명 (θ ~ N(0,1), EVAL_SEED={EVAL_SEED}), τ = {TAU}, 최대 {H}문항. '
          '학습 없이 저장된 모델의 탐욕 정책을 그대로 돌렸다. 기존 규칙과 RL은 같은 응시자·같은 응답 난수를 쓴다.',
          '`code/14_behavior.py`로 다시 만든다.', '',
          '**용어.** θ̂ = 그 시점 사후 평균(EAP). 정보 = 2PL Fisher 정보 a²p(1−p)를 θ̂에서 계산. '
          '"MFI 일치" = RL이 고른 문항이 같은 상태에서 MFI가 고를 문항과 같은 비율. '
          '"정보 비율" = RL 문항의 정보 ÷ 그 시점 고를 수 있는 문항 중 최대 정보.', '']

    names0 = [k for k in R if k[0] == 0]
    names1 = [k for k in R if k[0] == 1]
    rl0 = [k for k in names0 if k[1] != 'MFI']
    rl1 = [k for k in names1 if k[1] not in ('MFI-first', 'MFI-late')]

    # ---------------- 0. 길이 확인 ----------------
    md += ['## 0. 검사 길이 (기존 결과와 같은지 확인)', '', '| 조건 | 방법 | seed별 평균 문항 수 | 평균 |', '|---|---|---|---:|']
    for k in names0 + names1:
        Ls = [o['L'].mean() for _, o in R[k]]
        md.append(f"| {'있음' if k[0] else '없음'} | {k[1]} | {', '.join(f'{x:.2f}' for x in Ls)} | {np.mean(Ls):.2f} |")
    md.append('')

    # ---------------- 1. MFI 일치율 ----------------
    def agree_tbl(keys, c):
        ref_col = 4 if c else 3
        ref = 'MFI-first' if c else 'MFI'
        lines = [f'| 방법 | 전체 | ' + ' | '.join(f'{s}번' for s in range(1, 11)) + ' |',
                 '|---|---:|' + '---:|' * 10]
        curves = {}
        for k in keys:
            per = np.array([per_step_agree(o['S'], ref_col) for _, o in R[k]])
            tot = np.mean([(o['S'][:, 2] == o['S'][:, ref_col]).mean() for _, o in R[k]])
            m = np.nanmean(per, 0)
            curves[k[1]] = per
            lines.append(f'| {k[1]} (n={len(R[k])}) | {tot:.2f} | ' + ' | '.join(fmt(x) for x in m[:10]) + ' |')
        return lines, curves, ref

    def ratio_tbl(keys):
        lines = ['| 방법 | 전체 평균 | 중앙값 | 90% 미만 비율 | ' + ' | '.join(f'{s}번' for s in range(1, 9)) + ' |',
                 '|---|---:|---:|---:|' + '---:|' * 8]
        curves = {}
        for k in keys:
            S = np.concatenate([o['S'] for _, o in R[k]])
            per = np.array([per_step(o['S'], 5) for _, o in R[k]])
            curves[k[1]] = per
            lines.append(f'| {k[1]} | {S[:, 5].mean() * 100:.1f}% | {np.median(S[:, 5]) * 100:.1f}% | '
                         f'{(S[:, 5] < 0.9).mean() * 100:.1f}% | '
                         + ' | '.join(f'{x * 100:.0f}%' for x in np.nanmean(per, 0)[:8]) + ' |')
        return lines, curves

    md += ['## 1. MFI와 같은 문항을 고르는가', '',
           'RL 경로를 그대로 따라가며, 매 시점의 사후에서 기준 규칙이 고를 문항과 비교했다. '
           '단계별 값은 그 단계까지 검사가 이어진 응시자 기준, seed 평균.', '']
    md += ['### 조건 없음 (기준: MFI)', '']
    l, agree0, _ = agree_tbl(rl0, 0); md += l + ['']
    l, ratio0 = ratio_tbl(rl0); md += ['정보 비율 (RL 문항 정보 ÷ 그 시점 최대 정보):', ''] + l + ['']
    md += ['### 단원 조건 있음 (기준: MFI-first)', '']
    l, agree1, _ = agree_tbl(rl1, 1); md += l + ['']
    md += ['단원 무시 MFI(마스크 안 최대 정보)와의 일치율: ' + ', '.join(
        f"{k[1]} {np.mean([(o['S'][:, 2] == o['S'][:, 3]).mean() for _, o in R[k]]):.2f}" for k in rl1), '']
    l, ratio1 = ratio_tbl(rl1 + [(1, 'MFI-first'), (1, 'MFI-late')])
    md += ['정보 비율 (분모 = 환경 마스크 안 최대 정보. MFI-first도 단원을 먼저 채우느라 100%가 아님):', ''] + l + ['']

    # 그림 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(1, MAXSTEP + 1)
    for c, (ag, ra, ax) in enumerate([(agree0, ratio0, axes[0]), (agree1, ratio1, axes[1])]):
        for nm, per in ag.items():
            ax.plot(x, np.nanmean(per, 0), 'o-', label=f'{nm} 일치율')
        for nm, per in ra.items():
            if nm in ('MFI-first', 'MFI-late'):
                continue
            ax.plot(x, np.nanmean(per, 0), 's--', alpha=0.7, label=f'{nm} 정보 비율')
        ax.set_ylim(0, 1.05); ax.set_xlabel('몇 번째 문항'); ax.grid(alpha=0.3)
        ax.set_title('조건 없음 (기준 MFI)' if c == 0 else '단원 조건 (기준 MFI-first)')
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RES, 'behavior_agree.png'), dpi=130); plt.close(fig)

    # ---------------- 2. 첫 문항, 노출률 1 ----------------
    def item_desc(j):
        return f'{bank.item[j]} ({uname[bank.unit[j]]}, a={bank.a[j]:.2f}, b={bank.b[j]:+.2f})'

    md += ['## 2. 첫 문항과 모든 응시자가 받는 문항', '',
           '첫 문항은 사전분포가 모두 같으므로 정책마다 하나로 정해진다.', '',
           '| 조건 | 방법 | seed | 첫 문항 | 둘째 문항 (정답 시 / 오답 시) | 노출률 1인 문항 |', '|---|---|---|---|---|---|']
    for k in names0 + names1:
        for tag, o in R[k]:
            firsts = {e.items[0] for e in o['eps']}
            j1 = firsts.pop() if len(firsts) == 1 else None
            sec = {}
            for e in o['eps']:
                if e.t >= 2:
                    sec.setdefault(e.ys[0], Counter())[e.items[1]] += 1
            s2 = ' / '.join(str(bank.item[sec[y].most_common(1)[0][0]]) if y in sec else '—' for y in (1, 0))
            cnt = np.zeros(bank.n)
            for e in o['eps']:
                cnt[e.items] += 1
            ex1 = [str(bank.item[j]) for j in np.flatnonzero(cnt == N)]
            md.append(f"| {'있음' if k[0] else '없음'} | {k[1]} | {tag} | "
                      f"{item_desc(j1) if j1 is not None else '여러 개'} | {s2} | {', '.join(ex1) or '없음'} |")
    md.append('')
    # 노출률 상위
    md += ['노출률 상위 5문항 (seed 합산):', '']
    for k in names0 + names1:
        cnt = Counter()
        for _, o in R[k]:
            for e in o['eps']:
                cnt.update(e.items)
        tot = N * len(R[k])
        md.append(f"- {'있음' if k[0] else '없음'} {k[1]}: " + ', '.join(
            f'{bank.item[j]}({uname[bank.unit[j]]}) {v / tot:.2f}' for j, v in cnt.most_common(5)))
    md.append('')

    # ---------------- 3. 고른 문항 특성 ----------------
    md += ['## 3. 고른 문항의 난이도 차이 |b − θ̂|와 변별도 a', '',
           '값이 작을수록 현재 추정 실력에 딱 맞는 문항. seed 평균.', '']
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for c, keys in enumerate([names0, names1]):
        md += [f"### {'조건 없음' if c == 0 else '단원 조건 있음'}", '',
               '| 방법 | 전체 |b−θ̂| | 전체 a | ' + ' | '.join(f'{s}번 |b−θ̂| / a' for s in range(1, 7)) + ' |',
               '|---|---:|---:|' + '---:|' * 6]
        for k in keys:
            S = np.concatenate([o['S'] for _, o in R[k]])
            db = np.nanmean([per_step(o['S'], 6) for _, o in R[k]], 0)
            aa = np.nanmean([per_step(o['S'], 7) for _, o in R[k]], 0)
            md.append(f'| {k[1]} | {S[:, 6].mean():.2f} | {S[:, 7].mean():.2f} | '
                      + ' | '.join(f'{db[s]:.2f} / {aa[s]:.2f}' for s in range(6)) + ' |')
            axes[0, c].plot(x, db, 'o-', label=k[1]); axes[1, c].plot(x, aa, 'o-', label=k[1])
        md.append('')
        axes[0, c].set_title(('조건 없음' if c == 0 else '단원 조건') + ': |b − θ̂|')
        axes[1, c].set_title(('조건 없음' if c == 0 else '단원 조건') + ': 변별도 a')
        for ax in axes[:, c]:
            ax.set_xlabel('몇 번째 문항'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    md.append(f'참고: 은행 전체 평균 a = {bank.a.mean():.2f}, 최대 a = {bank.a.max():.2f}.')
    md.append('')
    fig.tight_layout(); fig.savefig(os.path.join(RES, 'behavior_items.png'), dpi=130); plt.close(fig)

    # ---------------- 4. 단원 채우기 ----------------
    md += ['## 4. 단원 조건: 언제, 어떤 순서로 6단원을 채우는가', '',
           '| 방법 | 6단원 다 채운 시점 (평균) | 중앙값 | 첫 6문항이 모두 다른 단원 | 다 채운 뒤 추가 문항 수 (평균) | 가장 흔한 단원 순서 (비율) |',
           '|---|---:|---:|---:|---:|---|']
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.arange(1, 16)
    for k in names1:
        full, extra, order, six = [], [], Counter(), []
        for _, o in R[k]:
            for e in o['eps']:
                f = max(e.unit_first.values()) if len(e.unit_first) == bank.n_units else np.nan
                full.append(f); extra.append(e.t - f)
                order[tuple(sorted(e.unit_first, key=e.unit_first.get))] += 1
                six.append(len(set(bank.unit[e.items[:6]])) == 6)
        full = np.array(full, float)
        top, cnt = order.most_common(1)[0]
        tot = sum(order.values())
        md.append(f'| {k[1]} | {np.nanmean(full):.2f} | {np.nanmedian(full):.0f} | {np.mean(six):.2f} | '
                  f'{np.nanmean(extra):.2f} | {"→".join(str(u + 1) for u in top)} ({cnt / tot:.2f}) |')
        ax.plot(xs, [(full <= s).mean() for s in xs], 'o-', ms=3, label=k[1])
    md += ['', '단원 번호: ' + ', '.join(f'{i + 1}={n}' for i, n in enumerate(uname)), '']
    ax.set_xlabel('몇 번째 문항까지'); ax.set_ylabel('6단원을 다 채운 응시자 비율'); ax.grid(alpha=0.3)
    ax.legend(fontsize=8); ax.set_title('단원 조건: 6단원을 채우는 시점')
    fig.tight_layout(); fig.savefig(os.path.join(RES, 'behavior_units.png'), dpi=130); plt.close(fig)

    # 단원별 첫 등장 시점
    md += ['단원별 처음 나오는 시점 (평균 몇 번째 문항):', '',
           '| 방법 | ' + ' | '.join(f'{i + 1}' for i in range(bank.n_units)) + ' |', '|---|' + '---:|' * bank.n_units]
    for k in names1:
        v = np.zeros(bank.n_units); n = 0
        for _, o in R[k]:
            for e in o['eps']:
                if len(e.unit_first) == bank.n_units:
                    v += [e.unit_first[u] for u in range(bank.n_units)]; n += 1
        md.append(f'| {k[1]} | ' + ' | '.join(f'{x:.1f}' for x in v / n) + ' |')
    md.append('')

    # ---------------- 5. RL이 길어지는 응시자 ----------------
    md += ['## 5. RL이 MFI보다 길어지는 응시자는 누구인가', '',
           '같은 응시자 k에서 RL 문항 수 − 기준 규칙 문항 수. θ 구간별 평균 (seed 평균).', '']
    bins = [-np.inf, -2, -1, -0.5, 0, 0.5, 1, 2, np.inf]
    blab = ['θ<−2', '−2~−1', '−1~−0.5', '−0.5~0', '0~0.5', '0.5~1', '1~2', 'θ≥2']
    bi = np.digitize(thetas, bins[1:-1])
    ncount = np.bincount(bi, minlength=len(blab))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for c, (keys, ref) in enumerate([(rl0, (0, 'MFI')), (rl1, (1, 'MFI-first'))]):
        Lref = R[ref][0][1]['L']
        md += [f"### {'조건 없음 (기준 MFI)' if c == 0 else '단원 조건 (기준 MFI-first)'}", '',
               f'기준 규칙 평균 {Lref.mean():.2f}문항.', '',
               '| 방법 | 길어진 비율 | 짧아진 비율 | 같음 | 길어진 응시자 |θ| 평균 | 전체 |θ| 평균 | '
               + ' | '.join(f'{b} (n={n})' for b, n in zip(blab, ncount)) + ' |',
               '|---|---:|---:|---:|---:|---:|' + '---:|' * len(blab)]
        for k in keys:
            D = np.array([o['L'] - Lref for _, o in R[k]])        # (seed, N)
            longer = D > 0
            th_long = np.concatenate([np.abs(thetas[l]) for l in longer])
            bm = [np.mean(D[:, bi == b]) if ncount[b] else np.nan for b in range(len(blab))]
            md.append(f'| {k[1]} | {longer.mean():.2f} | {(D < 0).mean():.2f} | {(D == 0).mean():.2f} | '
                      f'{th_long.mean():.2f} | {np.abs(thetas).mean():.2f} | '
                      + ' | '.join(f'{v:+.2f}' for v in bm) + ' |')
            axes[c].plot(range(len(blab)), bm, 'o-', label=k[1])
        md.append('')
        axes[c].axhline(0, color='gray', lw=0.8)
        axes[c].set_xticks(range(len(blab))); axes[c].set_xticklabels(blab, fontsize=8)
        axes[c].set_xlabel('응시자 실력 θ'); axes[c].set_ylabel(f'RL − {ref[1]} 문항 수')
        axes[c].set_title('조건 없음' if c == 0 else '단원 조건'); axes[c].grid(alpha=0.3); axes[c].legend(fontsize=8)
    # 기준 규칙 자체의 θ별 길이
    md += ['기준 규칙의 θ 구간별 평균 문항 수 (참고):', '',
           '| 규칙 | ' + ' | '.join(blab) + ' |', '|---|' + '---:|' * len(blab)]
    for ref in [(0, 'MFI'), (1, 'MFI-first')]:
        L = R[ref][0][1]['L']
        md.append(f'| {ref[1]} | ' + ' | '.join(fmt(L[bi == b].mean()) if ncount[b] else '—' for b in range(len(blab))) + ' |')
    md.append('')
    # θ 구간별 고른 문항 특성 (왜 높은 θ에서 길어지는가)
    md += ['θ 구간별 고른 문항: 정보 비율 / |b − θ̂| / a (seed·단계 합산 평균):', '',
           '| 조건 | 방법 | ' + ' | '.join(blab) + ' |', '|---|---|' + '---|' * len(blab)]
    for k in names0 + names1:
        S = np.concatenate([o['S'] for _, o in R[k]])
        sb = bi[S[:, 0].astype(int)]
        cells = []
        for b in range(len(blab)):
            z = S[sb == b]
            cells.append(f'{z[:, 5].mean() * 100:.0f}% / {z[:, 6].mean():.2f} / {z[:, 7].mean():.2f}' if len(z) else '—')
        md.append(f"| {'있음' if k[0] else '없음'} | {k[1]} | " + ' | '.join(cells) + ' |')
    md += ['', f'은행 난이도 분포: b > 1인 문항 {(bank.b > 1).sum()}개 (그중 a > 1.5: {((bank.b > 1) & (bank.a > 1.5)).sum()}개), '
           f'b > 2인 문항 {(bank.b > 2).sum()}개, b < −1인 문항 {(bank.b < -1).sum()}개 (전체 {bank.n}개).', '']
    fig.tight_layout(); fig.savefig(os.path.join(RES, 'behavior_theta.png'), dpi=130); plt.close(fig)

    md += ['## 추가 모델', ''] + [f'- {n}' for n in notes] + ['']
    md += ['## 그림', '', '- `behavior_agree.png`: 단계별 MFI 일치율과 정보 비율',
           '- `behavior_items.png`: 단계별 |b − θ̂|와 a', '- `behavior_units.png`: 6단원을 채운 응시자 비율',
           '- `behavior_theta.png`: θ 구간별 RL − 기준 규칙 문항 수', '',
           '<!-- SUMMARY -->', '']
    # <!-- SUMMARY --> 아래의 손으로 쓴 요약은 다시 실행해도 보존한다
    out = os.path.join(RES, 'behavior.md')
    tail = ''
    if os.path.exists(out):
        prev = open(out, encoding='utf-8').read()
        if '<!-- SUMMARY -->' in prev:
            tail = prev.split('<!-- SUMMARY -->', 1)[1].lstrip('\n')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + tail)
    print(f'done ({time.time() - t0:.0f}s)')


def per_step_agree(S, ref_col):
    t = S[:, 1].astype(int)
    eq = (S[:, 2] == S[:, ref_col]).astype(float)
    return np.array([eq[t == s].mean() if (t == s).any() else np.nan for s in range(1, MAXSTEP + 1)])


if __name__ == '__main__':
    main()
