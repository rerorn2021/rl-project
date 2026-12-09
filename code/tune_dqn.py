"""DQN/double DQN 튜닝용 실행기. code/dqn.py는 그대로 두고, 평가 응시자 seed만 바꿔서 학습한다.

dqn.py의 evaluate()는 EVAL_SEED(=12345, 최종 평가 집합)가 고정이라, 여기서 모듈 변수를
--eval_seed(기본 777)로 바꾼 뒤 dqn.train()을 부른다. 그래서 학습 곡선과 마지막 평가(1,000명 × 분포 3종)가
모두 777 응시자로 계산되고, 최종 평가 집합 12345는 한 번도 쓰지 않는다. (pg.py의 --eval_seed와 같은 방식)
나머지 인자와 기본값은 dqn.py와 같다.

사용법:
    py code/tune_dqn.py --algo ddqn --constrained 0 --seed 100 --episodes 2000 --lr 1e-3 --out results/rl_dqn_tune/C
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import dqn  # noqa: E402

if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('--eval_seed', type=int, default=777)
    pa.add_argument('--bank', default='data/bank_g4s1.npz')
    pa.add_argument('--algo', choices=['dqn', 'ddqn'], default='ddqn')
    pa.add_argument('--constrained', type=int, default=0)
    pa.add_argument('--seed', type=int, default=100)
    pa.add_argument('--episodes', type=int, default=2000)
    pa.add_argument('--train_dist', default='normal')
    pa.add_argument('--lr', type=float, default=5e-4)
    pa.add_argument('--batch', type=int, default=64)
    pa.add_argument('--buffer', type=int, default=100000)
    pa.add_argument('--warmup', type=int, default=2000)
    pa.add_argument('--update_every', type=int, default=2)
    pa.add_argument('--target_every', type=int, default=1000)
    pa.add_argument('--explore_frac', type=float, default=0.4)
    pa.add_argument('--eps_min', type=float, default=0.05)
    pa.add_argument('--eval_every', type=int, default=200)
    pa.add_argument('--curve_n', type=int, default=200)
    pa.add_argument('--threads', type=int, default=1)
    pa.add_argument('--out', default='results/rl_dqn_tune')
    pa.add_argument('--time_cost', type=int, default=0)
    pa.add_argument('--time_file', default='data/item_time_g4s1.npy')
    args = pa.parse_args()
    assert args.eval_seed != 12345, '최종 평가 집합(12345)은 튜닝에 쓰지 않는다'
    dqn.EVAL_SEED = args.eval_seed
    dqn.train(args)
