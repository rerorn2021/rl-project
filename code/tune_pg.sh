#!/bin/bash
# PPO 하이퍼파라미터 튜닝 (조건 없음). 본 실험 seed(0~4)·최종 평가 응시자(12345)와 겹치지 않게
# 학습 seed 100, 평가 응시자 seed 777로 2,000 에피소드씩. 고르는 기준: 777 응시자 1,000명(normal) 평균 문항 수.
cd "$(dirname "$0")/.."
mkdir -p results/rl_pg_tune
printf '%s\n' "A --lr 3e-4 --ent 0.01" "B --lr 1e-3 --ent 0.01" "C --lr 1e-3 --ent 0" "D --lr 3e-3 --ent 0" "E --lr 1e-2 --ent 0" |
 while read name rest; do [ -f results/rl_pg_tune/$name/ppo_c0_s100.json ] || echo "$name $rest"; done |
 xargs -P 3 -L 1 bash -c 'PYTHONIOENCODING=utf-8 py code/pg.py --constrained 0 --seed 100 --eval_seed 777 --episodes 2000 --eval_every 320 --curve_n 200 "$@" --out results/rl_pg_tune/$0 > results/rl_pg_tune/$0.log 2>&1'
echo TUNE DONE
