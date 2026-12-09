"""지역 독립성 점검: 같은 시험지·같은 지식태그 문항끼리 서로 비슷한가?

1) Yen의 Q3: Train 응답의 잔차 r = y - P(θ̂) 를 문항 쌍마다 상관.
   쌍 분류: ① 같은 시험지 ② 같은 태그(다른 시험지) ③ 같은 단원(다른 태그) ④ 다른 단원.
   기준값: (a) 이론값 -1/(n-1) 평균, (b) 전체 Q3 평균,
          (c) 모수적 붓스트랩 — 적합한 2PL에서 같은 응답 패턴으로 가짜 응답을 뽑아
              똑같이 재보정(02_calibrate.fit_2pl)한 뒤 Q3를 다시 계산 (독립일 때의 분포).
2) 방법별 비슷한 문항 반복: 가짜 학생(03과 같은 1,000명)과 실제 학생 재생(05와 같은 65명)에서
   한 검사 안의 같은 시험지 쌍 / 같은 태그 쌍 수.
3) 영향 크기: (a) 샌드위치 근사 — 쌍 상관 ρ가 있을 때 점수함수 분산이 커지는 비율
   1 + 2 Σ_pairs a_i a_j ρ sqrt(PQ_i PQ_j) / Σ a² PQ  →  실제 sd ≈ 보고 sd × sqrt(비율).
   ρ는 범주별 초과 Q3(관측 평균 - 붓스트랩 평균).
   (b) 실제 학생: 오차² 대 (sd_CAT² - sd_ref²) 비율을 같은 태그 쌍 유무로 나눠 비교.

사용법:
    py code/12_local_dependence.py data results results/rl/*.pt
출력: results/local_dependence.json, 표준출력 (보고서는 results/local_dependence.md에 손으로 정리)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import csv  # noqa: E402
import glob  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from baselines import RULES, RULES_CONSTRAINED, sample_thetas  # noqa: E402
from cat_env import Bank, CATEpisode  # noqa: E402
from dqn import QNet, greedy  # noqa: E402


def load_mod(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


cal = load_mod('calib02', '02_calibrate.py')
rep = load_mod('replay05', '05_replay.py')

MIN_N = 30
N_BOOT = 5
N_EVAL, EVAL_SEED, TAU, H, UMIN, UMAX = 1000, 12345, 0.4, 30, 1, 5
CATS = ['same_test', 'same_tag', 'same_unit', 'diff_unit']
CAT_KO = {'same_test': '① 같은 시험지', 'same_tag': '② 같은 태그(다른 시험지)',
          'same_unit': '③ 같은 단원(다른 태그)', 'diff_unit': '④ 다른 단원'}


# ---------------------------------------------------------------- 1. Q3
def q3_matrix(R, M):
    """R: 잔차 (N, J) (결측 0), M: 응답 여부 (N, J). 쌍별 Pearson (pairwise complete)."""
    M = M.astype(np.float64); R = R * M
    n = M.T @ M
    sx = R.T @ M                  # sx[i,j] = Σ_{both} r_i
    sxx = (R ** 2).T @ M
    sxy = R.T @ R
    sy = sx.T; syy = sxx.T
    with np.errstate(invalid='ignore', divide='ignore'):
        cov = sxy - sx * sy / n
        vx = sxx - sx ** 2 / n
        vy = syy - sy ** 2 / n
        q = cov / np.sqrt(vx * vy)
    return q, n


def residuals(Y, M, theta, a, b):
    P = 1 / (1 + np.exp(-a[None] * (theta[:, None] - b[None])))
    return np.where(M, Y - P, 0.0)


def summarize_q3(q, n, cat, mask_pairs):
    out = {}
    allv = q[mask_pairs]
    out['all'] = {'pairs': int(mask_pairs.sum()), 'mean': float(allv.mean()), 'median': float(np.median(allv)),
                  'ge02': float((allv >= 0.2).mean()), 'ref_1_over_n': float((-1 / (n[mask_pairs] - 1)).mean())}
    for c in CATS:
        mm = mask_pairs & (cat == c)
        v = q[mm]
        out[c] = {'pairs': int(mm.sum()), 'mean': float(v.mean()) if len(v) else None,
                  'median': float(np.median(v)) if len(v) else None,
                  'ge02': float((v >= 0.2).mean()) if len(v) else None,
                  'ref_1_over_n': float((-1 / (n[mm] - 1)).mean()) if len(v) else None,
                  'n_median': float(np.median(n[mm])) if len(v) else None}
    return out


# ---------------------------------------------------------------- 2. 쌍 세기
def pair_counts(items, test, tag):
    it = np.asarray(items)
    if len(it) < 2:
        return 0, 0, 0
    iu = np.triu_indices(len(it), 1)
    st = test[it][:, None] == test[it][None]
    sg = tag[it][:, None] == tag[it][None]
    st, sg = st[iu], sg[iu]
    return int(st.sum()), int(sg.sum()), int((sg & ~st).sum())


def inflation(ep_items, theta_hat, bk, rho_mat):
    """샌드위치 근사의 분산 비율 (점수함수 분산 / Fisher 정보)."""
    it = np.asarray(ep_items)
    a = bk.a[it]; p = 1 / (1 + np.exp(-a * (theta_hat - bk.b[it])))
    s = a * np.sqrt(p * (1 - p))
    info = (s ** 2).sum()
    R = rho_mat[np.ix_(it, it)]
    extra = s @ np.triu(R, 1) @ s
    return 1 + 2 * extra / info


def main():
    data_dir, res_dir = sys.argv[1], sys.argv[2]
    models = sorted(p for a in sys.argv[3:] for p in glob.glob(a))
    t0 = time.time()
    bk = Bank(os.path.join(data_dir, 'bank_g4s1.npz'))
    J = bk.n
    meta = {r['item']: r for r in csv.DictReader(open(os.path.join(data_dir, 'g4_items.csv'), encoding='utf-8'))}
    test = np.array([meta[i]['test'] for i in bk.item])
    tag = np.array([meta[i]['tag'] for i in bk.item])
    unit = bk.unit
    i_idx = {it: k for k, it in enumerate(bk.item)}

    # Train 응답 (02와 같은 학생 순서 = sorted)
    rows = [r for r in csv.DictReader(open(os.path.join(data_dir, 'g4_train_resp.csv'), encoding='utf-8'))
            if r['item'] in i_idx]
    learners = sorted({r['learner'] for r in rows})
    assert len(learners) == len(bk.theta_train), (len(learners), len(bk.theta_train))
    l_idx = {l: k for k, l in enumerate(learners)}
    N = len(learners)
    Y = np.zeros((N, J)); M = np.zeros((N, J), bool)
    n_rows, n_rep = len(rows), 0
    for r in rows:                                   # 첫 응답만 (재응답은 Q3에서 제외)
        i, j = l_idx[r['learner']], i_idx[r['item']]
        if M[i, j]:
            n_rep += 1; continue
        M[i, j] = True; Y[i, j] = int(r['correct'])
    print(f'Train {N}명, 응답 {n_rows}건 (첫 응답 {M.sum()}건, 재응답 {n_rep}건 제외)')

    # 쌍 범주
    st = test[:, None] == test[None]
    sg = tag[:, None] == tag[None]
    su = unit[:, None] == unit[None]
    cat = np.full((J, J), 'diff_unit', dtype=object)
    cat[su] = 'same_unit'
    cat[sg] = 'same_tag'
    cat[st] = 'same_test'
    up = np.triu(np.ones((J, J), bool), 1)
    print('범주 내 같은 태그&다른 단원 쌍:', int((sg & ~su & up).sum()))

    q, n = q3_matrix(residuals(Y, M, bk.theta_train, bk.a, bk.b), M)
    pairs = up & (n >= MIN_N) & np.isfinite(q)
    obs = summarize_q3(q, n, cat, pairs)
    tot_pairs_by_cat = {c: int((up & (cat == c)).sum()) for c in CATS}
    print(f'Q3 계산 ({time.time() - t0:.0f}s)')
    for k, v in obs.items():
        print(f'  {k:10s} {v}')

    # 모수적 붓스트랩 (독립 2PL에서 같은 패턴, 재보정 후 Q3)
    Li, Ii = np.nonzero(M)
    boot = []
    for r_ in range(N_BOOT):
        rng = np.random.default_rng([2024, r_])
        p = 1 / (1 + np.exp(-bk.a[Ii] * (bk.theta_train[Li] - bk.b[Ii])))
        ys = (rng.random(len(p)) < p).astype(np.float32)
        th_s, a_s, b_s = cal.fit_2pl(Li, Ii, ys, N, J, steps=3000)
        Ys = np.zeros((N, J)); Ys[Li, Ii] = ys
        qs, _ = q3_matrix(residuals(Ys, M, th_s, a_s, b_s), M)
        boot.append(summarize_q3(qs, n, cat, pairs & np.isfinite(qs)))
        print(f'  boot {r_}: all mean {boot[-1]["all"]["mean"]:+.4f}  same_test {boot[-1]["same_test"]["mean"]:+.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
    boot_mean = {k: {m: float(np.mean([b[k][m] for b in boot])) for m in ['mean', 'median', 'ge02']}
                 for k in ['all'] + CATS}
    boot_sd = {k: {m: float(np.std([b[k][m] for b in boot], ddof=1)) for m in ['mean', 'ge02']}
               for k in ['all'] + CATS}
    excess = {c: obs[c]['mean'] - boot_mean[c]['mean'] for c in CATS}
    print('초과 Q3 (관측 - 붓스트랩):', {c: round(v, 4) for c, v in excess.items()})

    # 쌍마다 초과 상관 (범주 평균) 행렬
    rho = np.zeros((J, J))
    for c in CATS:
        rho[cat == c] = max(excess[c], 0.0) if c != 'diff_unit' else 0.0
    np.fill_diagonal(rho, 0.0)

    # ------------------------------------------------------------ 2. 방법별 쌍 수
    def policies(constrained):
        base = RULES_CONSTRAINED if constrained else RULES
        names = ['Random', 'MFI', 'MEPV'] + (['MFI-first'] if constrained else [])
        pol = {nm: base[nm] for nm in names}
        for pth in models:
            tg = os.path.basename(pth)[:-3]
            if f'_c{int(constrained)}_' not in tg or not (tg.startswith('dqn_') or tg.startswith('ddqn_')):
                continue
            net = QNet(bk); net.load_state_dict(torch.load(pth)); net.eval()
            pol[tg] = (lambda nt: (lambda ep: greedy(nt, ep)))(net)
        return pol

    def ep_record(ep, extra=None):
        a_, b_, c_ = pair_counts(ep.items, test, tag)
        d = {'L': ep.t, 'test_pairs': a_, 'tag_pairs': b_, 'tag_pairs_difftest': c_,
             'infl': float(inflation(ep.items, ep.mean, bk, rho)), 'mean': ep.mean, 'sd': ep.sd}
        if extra:
            d.update(extra)
        return d

    res_sim, res_rep = {}, {}
    thetas = sample_thetas('normal', N_EVAL, np.random.default_rng(EVAL_SEED), bk)
    learners_v = rep.load_learners(data_dir, bk)
    ref = {l: rep.eap_all(bk, r) for l, r in learners_v.items()}
    learners_v = {l: r for l, r in learners_v.items() if ref[l][1] <= TAU}
    learners_v = {l: r for l, r in learners_v.items()
                  if np.all(np.bincount(bk.unit[list(r)], minlength=bk.n_units) > 0)}
    print(f'재생 학생 {len(learners_v)}명')
    for constrained in [False, True]:
        for name, pol in policies(constrained).items():
            key = f'c{int(constrained)}/{name}'
            recs = []
            for k, th in enumerate(thetas):
                ep = CATEpisode(bk, np.random.default_rng([EVAL_SEED, k]), theta=th, tau=TAU, H=H,
                                constrained=constrained, umin=UMIN, umax=UMAX)
                while not ep.done:
                    ep.step(pol(ep))
                recs.append(ep_record(ep, {'err': ep.mean - th}))
            res_sim[key] = recs
            recs = []
            for k, (lid, resp) in enumerate(sorted(learners_v.items())):
                ep = CATEpisode(bk, np.random.default_rng([777, k]), responses=resp, tau=TAU, H=H,
                                constrained=constrained, umin=UMIN, umax=UMAX)
                while not ep.done:
                    ep.step(pol(ep))
                recs.append(ep_record(ep, {'err': ep.mean - ref[lid][0], 'sd_ref': ref[lid][1],
                                           'n_avail': len(resp)}))
            res_rep[key] = recs
            f = lambda rs, k_: np.mean([r[k_] for r in rs])  # noqa: E731
            print(f'{key:16s} sim: L {f(res_sim[key], "L"):5.2f} test {f(res_sim[key], "test_pairs"):.3f} '
                  f'tag {f(res_sim[key], "tag_pairs"):.3f} infl {f(res_sim[key], "infl"):.3f} | '
                  f'rep: L {f(res_rep[key], "L"):5.2f} test {f(res_rep[key], "test_pairs"):.3f} '
                  f'tag {f(res_rep[key], "tag_pairs"):.3f} infl {f(res_rep[key], "infl"):.3f} '
                  f'({time.time() - t0:.0f}s)', flush=True)

    # 재생에서 무작위로 문항을 고를 때 기대 쌍 수 (학생마다 풀 수 있는 문항 집합 기준, 해석용)
    out = {'n_train': N, 'n_resp_rows': n_rows, 'n_first': int(M.sum()), 'n_repeat_dropped': n_rep,
           'min_n': MIN_N, 'n_boot': N_BOOT, 'total_pairs_by_cat': tot_pairs_by_cat,
           'q3_obs': obs, 'q3_boot_mean': boot_mean, 'q3_boot_sd': boot_sd, 'q3_boot': boot,
           'excess': excess, 'sim': res_sim, 'replay': res_rep}
    json.dump(out, open(os.path.join(res_dir, 'local_dependence.json'), 'w'), ensure_ascii=False)
    print(f'완료 ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
