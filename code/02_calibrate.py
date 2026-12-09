"""1단계-b: Train 학생 응답만으로 초4 1학기 문항은행을 2PL로 다시 보정한다.

모형: P(정답) = sigmoid(a_j * (theta_i - b_j))
추정: joint MAP. 사전분포 theta ~ N(0,1), log a ~ N(0, 0.5^2), b ~ N(0, 2^2).

사용법:
    py code/02_calibrate.py data results

출력:
    data/bank_g4s1.npz       item, a, b, unit(정수), unit_names, theta_train
    results/calib_report.txt 점검 결과
    results/calib.png        모수 분포, 제공 모수와 비교
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import torch

SEED = 0
MIN_RESP = 50          # 응답이 이보다 적은 문항은 제외
GRID = np.linspace(-4, 4, 61)


def load(data_dir):
    items = [r for r in csv.DictReader(open(os.path.join(data_dir, 'g4_items.csv'), encoding='utf-8'))
             if r['semester'].endswith('1학기')]
    meta = {r['item']: r for r in items}

    def resp(name):
        out = [r for r in csv.DictReader(open(os.path.join(data_dir, name), encoding='utf-8'))
               if r['item'] in meta]
        return out
    return meta, resp('g4_train_resp.csv'), resp('g4_valid_resp.csv')


def fit_2pl(L, I, y, n_l, n_i, steps=3000):
    torch.manual_seed(SEED)
    L, I = torch.tensor(L), torch.tensor(I)
    y = torch.tensor(y, dtype=torch.float32)
    theta = torch.zeros(n_l, requires_grad=True)
    loga = torch.zeros(n_i, requires_grad=True)
    b = torch.zeros(n_i, requires_grad=True)
    opt = torch.optim.Adam([theta, loga, b], lr=0.05)
    for step in range(steps):
        opt.zero_grad()
        logit = loga.exp()[I] * (theta[L] - b[I])
        nll = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction='sum')
        prior = 0.5 * (theta ** 2).sum() + 0.5 * (loga / 0.5).pow(2).sum() + 0.5 * (b / 2).pow(2).sum()
        loss = nll + prior
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            print(f'  step {step:5d}  loss/resp {loss.item() / len(y):.4f}')
    th, a, bb = theta.detach().numpy(), loga.exp().detach().numpy(), b.detach().numpy()
    # 척도 고정: Train 학생 theta 평균 0, 표준편차 1
    m, s = th.mean(), th.std()
    return (th - m) / s, a * s, (bb - m) / s


def eap(a, b, c, y):
    """격자 사후로 theta EAP. a,b,c는 응답한 문항의 모수 배열."""
    p = c[:, None] + (1 - c[:, None]) / (1 + np.exp(-a[:, None] * (GRID[None] - b[:, None])))
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = (y[:, None] * np.log(p) + (1 - y[:, None]) * np.log(1 - p)).sum(0) - GRID ** 2 / 2
    w = np.exp(ll - ll.max())
    return (w * GRID).sum() / w.sum()


def auc(score, y):
    order = np.argsort(score)
    r = np.empty(len(score)); r[order] = np.arange(1, len(score) + 1)
    # 동점 처리
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        r[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def split_half_auc(valid, params, rng):
    """Validation 학생마다 응답을 반으로 나눠, 앞 절반으로 theta를 추정하고 뒤 절반을 예측."""
    by_l = defaultdict(list)
    for r in valid:
        by_l[r['learner']].append((r['item'], int(r['correct'])))
    scores = {k: [] for k in params}
    ys = []
    for lid, rs in by_l.items():
        if len(rs) < 4:
            continue
        idx = rng.permutation(len(rs))
        A, B = [rs[i] for i in idx[:len(rs) // 2]], [rs[i] for i in idx[len(rs) // 2:]]
        ys += [yy for _, yy in B]
        for k, (a, b, c) in params.items():
            ia = [it for it, _ in A]
            th = eap(np.array([a[i] for i in ia]), np.array([b[i] for i in ia]),
                     np.array([c[i] for i in ia]), np.array([yy for _, yy in A], float))
            for it, _ in B:
                scores[k].append(c[it] + (1 - c[it]) / (1 + np.exp(-a[it] * (th - b[it]))))
    ys = np.array(ys)
    return {k: auc(np.array(v), ys) for k, v in scores.items()}, len(ys)


def main():
    data_dir, res_dir = sys.argv[1], sys.argv[2]
    os.makedirs(res_dir, exist_ok=True)
    meta, train, valid = load(data_dir)

    cnt = defaultdict(int)
    for r in train:
        cnt[r['item']] += 1
    items = sorted(i for i in meta if cnt[i] >= MIN_RESP)
    dropped = sorted(i for i in meta if cnt[i] < MIN_RESP)
    i_idx = {it: k for k, it in enumerate(items)}
    train = [r for r in train if r['item'] in i_idx]
    learners = sorted({r['learner'] for r in train})
    l_idx = {l: k for k, l in enumerate(learners)}
    L = np.array([l_idx[r['learner']] for r in train])
    I = np.array([i_idx[r['item']] for r in train])
    y = np.array([int(r['correct']) for r in train], np.float32)
    print(f'items {len(items)} (dropped {len(dropped)}), learners {len(learners)}, responses {len(y)}')

    theta, a, b = fit_2pl(L, I, y, len(learners), len(items))

    unit_names = sorted({meta[i]['unit'] for i in items})
    unit = np.array([unit_names.index(meta[i]['unit']) for i in items])
    np.savez(os.path.join(data_dir, 'bank_g4s1.npz'), item=np.array(items), a=a, b=b,
             unit=unit, unit_names=np.array(unit_names), theta_train=theta)

    # ---- 점검 ----
    rep = []
    w = rep.append
    w(f'문항 {len(items)}개 (응답 {MIN_RESP}건 미만 {len(dropped)}개 제외), Train 학생 {len(learners)}명, 응답 {len(y)}건')
    w(f'정답률 {y.mean():.3f}')
    w(f'a: 중앙값 {np.median(a):.2f}, 범위 {a.min():.2f}~{a.max():.2f}')
    w(f'b: 중앙값 {np.median(b):.2f}, 범위 {b.min():.2f}~{b.max():.2f}')
    ext = (a > 4) | (np.abs(b) > 4)
    a_p = np.array([float(meta[i]['a_prov']) for i in items])
    b_p = np.array([float(meta[i]['b_prov']) for i in items])
    c_p = np.array([float(meta[i]['c_prov']) for i in items])
    ext_p = (a_p > 4) | (np.abs(b_p) > 4)
    w(f'이상 모수(a>4 또는 |b|>4): 우리 {ext.sum()}개 ({ext.mean():.1%}), 제공 {ext_p.sum()}개 ({ext_p.mean():.1%})')
    w(f'제공 모수와의 상관: a {np.corrcoef(a, a_p)[0, 1]:.2f}, b {np.corrcoef(b, b_p)[0, 1]:.2f}')
    w('단원별 문항 수: ' + ', '.join(f'{n} {int((unit == k).sum())}' for k, n in enumerate(unit_names)))

    # 예측력: Validation 학생 응답을 반으로 나눠 앞 절반으로 theta 추정, 뒤 절반 예측
    valid = [r for r in valid if r['item'] in i_idx]
    ours = ({it: a[k] for it, k in i_idx.items()}, {it: b[k] for it, k in i_idx.items()},
            {it: 0.0 for it in items})
    prov = ({it: min(float(meta[it]['a_prov']), 10.0) for it in items},
            {it: float(meta[it]['b_prov']) for it in items},
            {it: float(meta[it]['c_prov']) for it in items})
    pval = {it: 0.0 for it in items}
    # 정답률만 쓰는 기준: 문항 정답률(Train)
    corr = defaultdict(list)
    for r in train:
        corr[r['item']].append(int(r['correct']))
    for it in items:
        pval[it] = np.mean(corr[it])
    # 정답률 기준은 theta와 무관 → a=0에 가까운 꼴 대신 직접 계산
    aucs, n = split_half_auc(valid, {'ours': ours, 'provided': prov}, np.random.default_rng(SEED))
    yv, sv = [], []
    for r in valid:
        yv.append(int(r['correct'])); sv.append(pval[r['item']])
    aucs['item p-value only'] = auc(np.array(sv), np.array(yv))
    w(f'Validation 예측 AUC (학생 {len({r["learner"] for r in valid})}명, 예측 응답 {n}건):')
    for k, v in aucs.items():
        w(f'  {k:18s} {v:.3f}')

    # 1차원 가정 점검: 단원별 정답률 상관 (두 단원 모두 5문항 이상 푼 Train 학생)
    per = defaultdict(lambda: defaultdict(list))
    for r in train:
        per[r['learner']][meta[r['item']]['unit']].append(int(r['correct']))
    w('단원별 정답률 상관 (두 단원 모두 5문항 이상 응답한 Train 학생):')
    for i1 in range(len(unit_names)):
        row = []
        for i2 in range(len(unit_names)):
            u1, u2 = unit_names[i1], unit_names[i2]
            xs = [(np.mean(d[u1]), np.mean(d[u2])) for d in per.values()
                  if len(d[u1]) >= 5 and len(d[u2]) >= 5]
            row.append(f'{np.corrcoef(*zip(*xs))[0, 1]:.2f}({len(xs)})' if len(xs) > 10 and i1 != i2 else '   -    ')
        w(f'  {unit_names[i1]:10s} ' + ' '.join(row))

    txt = '\n'.join(rep)
    print(txt)
    open(os.path.join(res_dir, 'calib_report.txt'), 'w', encoding='utf-8').write(txt + '\n')

    # ---- 그림 ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    ax[0].hist(a, 40, color='#4C72B0'); ax[0].set_title('변별도 a (Train 재보정)')
    ax[1].hist(b, 40, color='#4C72B0'); ax[1].set_title('난이도 b (Train 재보정)')
    ax[2].hist(theta, 40, color='#55A868'); ax[2].set_title('Train 학생 θ')
    ax[3].scatter(b_p, b, s=6, alpha=0.5); ax[3].set_xlim(-6, 6)
    ax[3].set_xlabel('제공 b (시험지별)'); ax[3].set_ylabel('재보정 b'); ax[3].set_title('제공 vs 재보정 난이도')
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, 'calib.png'), dpi=130)


if __name__ == '__main__':
    main()
