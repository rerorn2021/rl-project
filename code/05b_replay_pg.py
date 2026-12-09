"""E3 보충: 실제 학생 응답 재생에 PPO(정책 경사, code/pg.py) 정책을 넣는다.

code/05_replay.py와 똑같은 학생 필터·기준 θ·재생 함수를 그대로 가져다 쓴다(그 파일은 고치지 않음).
  Valid 학생 → 전체 응답으로 sd <= 0.4 → 6단원 모두 응답한 학생 (조건 유무 모두 같은 집합)
PPO는 탐욕 정책(확률이 가장 큰 문항 = 로짓 최대)으로 평가. pg.py 저장 형식 {'pi': QNet state_dict, 'v': ...}.
기준선(Random, MFI, ...)도 같이 돌려 results/replay.json과 값이 같은지 확인한다.

사용법:
    py code/05b_replay_pg.py data results
출력:  results/rl_pg/replay_ppo.json (형식은 results/replay.json과 같음)
"""
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location('replay05', os.path.join(HERE, '05_replay.py'))
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
from baselines import RULES, RULES_CONSTRAINED  # noqa: E402
from cat_env import Bank  # noqa: E402
from dqn import QNet, greedy  # noqa: E402


def main():
    data_dir, res_dir = sys.argv[1], sys.argv[2]
    bank = Bank(os.path.join(data_dir, 'bank_g4s1.npz'))
    learners = R.load_learners(data_dir, bank)
    ref = {l: R.eap_all(bank, r) for l, r in learners.items()}
    learners = {l: r for l, r in learners.items() if ref[l][1] <= R.TAU}
    learners = {l: r for l, r in learners.items()
                if np.all(np.bincount(bank.unit[list(r)], minlength=bank.n_units) > 0)}
    print(f'평가 학생 {len(learners)}명')

    old = json.load(open(os.path.join(res_dir, 'replay.json')))
    res = {}
    for constrained in [False, True]:
        c = int(constrained)
        rules = dict(RULES_CONSTRAINED if constrained else RULES)
        for p in sorted(glob.glob(os.path.join(res_dir, 'rl_pg', f'ppo_c{c}_s*.pt'))):
            net = QNet(bank); net.load_state_dict(torch.load(p, map_location='cpu')['pi']); net.eval()
            rules[os.path.basename(p)[:-3]] = (lambda n: (lambda ep: greedy(n, ep)))(net)
        for name, pol in rules.items():
            s = R.run(bank, learners, ref, pol, constrained)
            key = f'c{c}/{name}'
            res[key] = s
            chk = ''
            if key in old:
                chk = '  (replay.json과 같음)' if old[key]['L'] == s['L'] else '  (!! replay.json과 다름)'
            print(f"con={c} {name:16s} len {s['length']:5.2f} ± {s['length_ci']:.2f}  "
                  f"reach {s['reached']:.3f}  rmse_vs_ref {s['rmse_vs_ref']:.3f}{chk}", flush=True)
    json.dump(res, open(os.path.join(res_dir, 'rl_pg', 'replay_ppo.json'), 'w'))


if __name__ == '__main__':
    main()
