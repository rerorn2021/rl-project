"""2단계: 가짜 학생으로 기존 규칙 3종 평가 (E1 기준선, E2 기준선).

사용법:
    py code/03_baselines_sim.py data/bank_g4s1.npz results

평가 응시자 1,000명 × θ 분포 3종 × τ 3종 × 단원 조건 유무.
응시자 θ와 응답 난수는 seed로 고정해, 모든 규칙이 같은 응시자를 만난다.
"""
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from baselines import RULES, RULES_CONSTRAINED, run_episode, sample_thetas, summarize  # noqa: E402
from cat_env import Bank  # noqa: E402

N_EVAL = 1000
EVAL_SEED = 12345
H = 30
UMIN, UMAX = 1, 5


def main():
    bank_path, res_dir = sys.argv[1], sys.argv[2]
    os.makedirs(res_dir, exist_ok=True)
    bank = Bank(bank_path)
    rows = []
    for dist in ['normal', 'empirical', 'uniform']:
        thetas = sample_thetas(dist, N_EVAL, np.random.default_rng(EVAL_SEED), bank)
        for tau in [0.35, 0.4, 0.45]:
            for constrained in [False, True]:
                for name, rule in (RULES_CONSTRAINED if constrained else RULES).items():
                    t0 = time.time()
                    eps = []
                    for k, th in enumerate(thetas):
                        rng = np.random.default_rng([EVAL_SEED, k])   # 응시자별 고정 난수
                        eps.append(run_episode(bank, rule, rng, theta=th, tau=tau, H=H,
                                               constrained=constrained, umin=UMIN, umax=UMAX))
                    s = summarize(eps, thetas, bank.n)
                    rows.append({'dist': dist, 'tau': tau, 'constrained': constrained, 'rule': name,
                                 **{k: round(float(v), 4) for k, v in s.items() if k not in ('L', 'err')}})
                    print(f"{dist:9s} tau={tau} con={int(constrained)} {name:6s} "
                          f"len {s['length']:5.2f}  reach {s['reached']:.3f}  rmse {s['rmse']:.3f}  "
                          f"bias {s['bias']:+.3f}  maxexp {s['max_exposure']:.2f}  "
                          f"overlap {s['overlap']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(res_dir, 'baselines_sim.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
