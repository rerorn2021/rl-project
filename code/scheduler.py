"""중앙 학습 스케줄러: 모든 학습 실행을 대기열 하나로 관리하고, 코어가 비면 다음 실행을 띄운다.

- 대기열: code/jobs.tsv  (한 줄 = 우선순위 \t 결과json \t 로그 \t py 뒤 인자)
  새 실행은 이 파일에 줄을 추가하면 된다.
- 매 주기: 실행 중인 python.exe 수를 세고(분석 스크립트 포함), MAX_PY보다 적으면
  우선순위가 가장 높은(숫자가 작은) 대기 실행을 하나 띄운다.
- 건너뛰는 조건: 결과 json이 이미 있음 / 같은 명령이 이미 실행 중 / 이미 두 번 실패.
- 학습 프로세스는 스케줄러와 독립이라, 스케줄러를 멈춰도 학습은 계속된다.
- 상태 기록: results/scheduler_state.json, 로그: results/scheduler.log

사용법 (백그라운드):  py code/scheduler.py
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUEUE = os.path.join(ROOT, 'code', 'jobs.tsv')
STATE = os.path.join(ROOT, 'results', 'scheduler_state.json')
LOG = os.path.join(ROOT, 'results', 'scheduler.log')
MAX_PY = 16          # 논리 코어 16개. 스케줄러 자신(거의 쉼)과 분석 스크립트도 포함해서 센다
POLL = 20
GRACE = 60           # 띄운 직후 프로세스 목록에 잡히기 전까지 중복 실행 방지


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def python_cmdlines():
    out = subprocess.run(
        ['powershell', '-NoProfile', '-Command',
         "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
        capture_output=True, text=True, encoding='utf-8', errors='replace').stdout
    return [l.strip() for l in out.splitlines() if l.strip()]


def read_queue():
    jobs = []
    if not os.path.exists(QUEUE):
        return jobs
    for k, line in enumerate(open(QUEUE, encoding='utf-8')):
        line = line.rstrip('\n')
        if not line.strip() or line.startswith('#'):
            continue
        pr, done, logp, args = line.split('\t')
        jobs.append({'order': k, 'prio': float(pr), 'done': done, 'log': logp, 'args': args})
    jobs.sort(key=lambda j: (j['prio'], j['order']))
    return jobs


def main():
    state = json.load(open(STATE)) if os.path.exists(STATE) else {'launched': {}, 'fail': {}}
    log('scheduler start')
    while True:
        cmds = python_cmdlines()
        n_py = len(cmds)
        jobs = read_queue()
        now = time.time()
        pending = []
        for j in jobs:
            key = j['args']
            if os.path.exists(os.path.join(ROOT, j['done'])):
                continue
            running = any(key in c for c in cmds)
            if running:
                continue
            t0 = state['launched'].get(key)
            if t0 and now - t0 < GRACE:
                continue
            if t0 and not running:                       # 띄웠는데 결과 없이 끝남 = 실패
                state['fail'][key] = state['fail'].get(key, 0) + 1
                state['launched'].pop(key)
                log(f'FAILED ({state["fail"][key]}x): {key}  (log: {j["log"]})')
            if state['fail'].get(key, 0) >= 2:
                continue
            pending.append(j)
        free = MAX_PY - n_py
        for j in pending[:max(free, 0)]:
            os.makedirs(os.path.dirname(os.path.join(ROOT, j['log'])), exist_ok=True)
            env = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            with open(os.path.join(ROOT, j['log']), 'w', encoding='utf-8') as lf:
                subprocess.Popen(['py'] + j['args'].split(), cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                                 env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            state['launched'][j['args']] = now
            log(f'launch [p{j["prio"]:g}] {j["args"]}   (python {n_py}/{MAX_PY})')
            n_py += 1
        json.dump(state, open(STATE, 'w'))
        if not pending and not any(k in c for c in cmds for k in state['launched']):
            remaining = [j for j in jobs if not os.path.exists(os.path.join(ROOT, j['done']))
                         and state['fail'].get(j['args'], 0) < 2]
            if not remaining:
                log('queue empty, all jobs done')
        time.sleep(POLL)


if __name__ == '__main__':
    main()
