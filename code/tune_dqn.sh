#!/bin/bash
# double DQN 하이퍼파라미터 튜닝 (조건 없음). PPO 튜닝(code/tune_pg.sh)과 같은 규칙:
# 후보 4개, 학습 seed 100, 2,000 에피소드, 각 1번, 평가 응시자 seed 777(최종 평가 12345와 겹치지 않음).
# 고르는 기준: 777 응시자 1,000명(normal) 평균 문항 수. 끝난 후보는 건너뜀(이어하기).
cd "$(dirname "$0")/.."
mkdir -p results/rl_dqn_tune
printf '%s\n' "A --lr 1e-4" "B --lr 5e-4" "C --lr 1e-3" "D --lr 3e-3" |
 while read name rest; do [ -f results/rl_dqn_tune/$name/ddqn_c0_s100.json ] || echo "$name $rest"; done |
 xargs -P 3 -L 1 bash -c 'PYTHONIOENCODING=utf-8 py code/tune_dqn.py --algo ddqn --constrained 0 --seed 100 --eval_seed 777 --episodes 2000 --eval_every 200 --curve_n 200 --threads 1 "$@" --out results/rl_dqn_tune/$0 > results/rl_dqn_tune/$0.log 2>&1'
echo TUNE DONE
