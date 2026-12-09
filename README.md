# 초4 수학 적응형 시험에서 강화학습 문항 선택은 MFI보다 나은가? — DQN / double DQN / PPO 실제 데이터 검증

CSEG516 강화학습개론 · 1인 프로젝트 · 학번 `[학번]` · 이름 `[이름]`
GitHub: https://github.com/rerorn2021/rl-project
보고서(PPT): [report/RL_CAT_final.pptx](report/RL_CAT_final.pptx) · [report/RL_CAT_final.pdf](report/RL_CAT_final.pdf)

## 목차
1. [한 줄 요약](#1-한-줄-요약)
2. [연구 질문](#2-연구-질문)
3. [폴더 구조](#3-폴더-구조)
4. [환경](#4-환경)
5. [데이터 받는 법](#5-데이터-받는-법)
6. [실행 순서](#6-실행-순서)
7. [결과 재현 방법](#7-결과-재현-방법)
8. [주요 결과](#8-주요-결과)
9. [왜 RL이 이기지 못했나: 원인 분석](#9-왜-rl이-이기지-못했나-원인-분석)
10. [논의: Li 등과 결과가 다른 이유](#10-논의-li-등과-결과가-다른-이유)
11. [비교의 공정성: 하이퍼파라미터 튜닝](#11-비교의-공정성-하이퍼파라미터-튜닝)
12. [학습된 모델 (다운로드)](#12-학습된-모델-다운로드)
13. [한계](#13-한계)
14. [보고서](#14-보고서)
15. [참고문헌](#15-참고문헌)

---

## 1. 한 줄 요약

AI-Hub「수학분야 학습자 역량 측정 데이터」초등 4학년 1학기(500문항)로 문항은행을 2PL로 다시 보정하고, 적응형 시험(CAT)의 문항 선택을 **DQN / double DQN / PPO**로 학습해 표준 공식(**MFI**)과 **목표 정밀도(사후 sd ≤ 0.4)까지 필요한 문항 수**로 비교했다.

**핵심 결과: RL은 MFI보다 짧은 시험을 만들지 못했다.** PPO는 MFI와 같았고(구별되지 않음), DQN은 약 +0.5문항 길었다. 이는 RL이 못 배워서가 아니다. **이길 여지가 거의 없었기 때문**이다. 미리 내다보는 계획(rollout)으로도 MFI보다 0.18문항(약 3%)만 줄었고, 학습량·학습 분포·네트워크 구조·할인율을 바꿔도 달라지지 않았으며, 검사를 길게 해도 여지가 커지지 않았다.

## 2. 연구 질문

Li et al. (2025)은 RL로 문항을 고르면 기존 규칙보다 문항이 줄어든다고 보고했다. 이 프로젝트는 새 방법을 제안하지 않고, 그 보고를 **실제 데이터로 확인**한다.

| | 질문 |
|---|---|
| Q1 | 초4 수학 적응형 시험에서 RL로 다음 문제를 고르면 공식(MFI)보다 **적은 문제로 같은 정확도**에 도달하는가? |
| Q2 | **가짜 학생으로 학습한 정책이 실제 학생(보정에 쓰지 않은 Validation)의 응답에서도 유지되는가?** |
| 논의 | Li 등과 결과가 다르다면 이유는 무엇인가? 이 데이터가 1차원·짧은 검사(약 6문항)라는 점이 원인으로 보인다(10절). |

평가 원칙: 추정에 쓰지 않은 학생으로 평가, seed 5개 반복과 95% 신뢰구간, 같은 응시자로 짝지어 비교.

## 3. 폴더 구조

```
.
├── code/
│   ├── 01_extract.py        AI-Hub zip → 초4 응답·문항 CSV
│   ├── 02_calibrate.py      Train 응답으로 1학기 500문항 2PL 재보정
│   ├── 03_baselines_sim.py  가짜 학생으로 기존 규칙(Random, MFI, MEPV) 평가
│   ├── cat_env.py           CAT 환경 (격자 사후분포, 종료 조건)
│   ├── baselines.py         기존 규칙, 평가 함수
│   ├── dqn.py               DQN / double DQN 학습 (--algo dqn|ddqn)
│   ├── dqn_ext.py           Dueling DQN, 할인율 γ 변경
│   ├── pg.py                PPO(정책 경사) 학습
│   ├── scheduler.py, jobs.tsv   추가 실험용 중앙 학습 스케줄러와 대기열
│   ├── tune_dqn.py, tune_dqn.sh, tune_pg.sh   하이퍼파라미터 튜닝
│   ├── 05_replay.py, 05b_replay_pg.py   실제 학생 응답 재생 평가 (DQN·DDQN / PPO)
│   ├── pg_summarize.py      DQN·DDQN·PPO·기존 규칙 요약표
│   ├── 08_lookahead.py      계획 여지 측정 (2step, rollout; 학습 없음)
│   ├── 11_ablation_summary.py   학습량·학습 분포 비교 표
│   ├── 12_local_dependence.py   문항 간 상관(지역 독립성) 점검
│   ├── 13_diff_ci.py        RL − 기준선 차이의 신뢰구간
│   ├── 13_ext_summary.py    Dueling, γ 요약
│   ├── 14_behavior.py       학습된 정책의 선택 분석
│   └── 15_headroom_tau.py   검사 길이별 계획 여지
├── results/
│   ├── RESULTS.md           결과표 모음 (주요 결과의 원자료 요약)
│   ├── calib_report.txt, calib.png   재보정 점검
│   ├── baselines_sim.csv    기존 규칙 결과 (가짜 학생)
│   ├── rl/                  DQN·DDQN 본 학습: 모델 .pt, 학습 기록 .json
│   ├── rl_pg/               PPO 본 학습, 실제 학생 재생 결과(replay_ppo.json)
│   ├── replay.json          DQN·DDQN·기존 규칙의 실제 학생 재생 결과
│   ├── rl_ablation/         3만 에피소드, 균등분포 학습
│   ├── rl_ext/              Dueling, γ = 0.95
│   ├── rl_dqn_tune/, rl_pg_tune/, dqn_tuning.md   튜닝 기록
│   ├── lookahead_N1000_K16_M64.json   계획 여지 원자료
│   ├── headroom_tau/, headroom_tau.md, headroom_tau.png   검사 길이별 계획 여지
│   └── local_dependence.md  문항 간 상관 점검
├── report/                  보고서(RL_CAT_final.pptx, RL_CAT_final.pdf)
└── data/                    (GitHub에 올리지 않음) 원본에서 만든 CSV·문항은행
```

AI-Hub 원본 폴더·zip과 `data/`는 `.gitignore`로 제외되어 있다.

## 4. 환경

**CPU만 쓴다 (GPU 불필요).**

| | 버전 |
|---|---|
| Python | 3.13.1 |
| numpy | 2.5.5 |
| torch (CPU) | 2.15.0+cpu |
| matplotlib | 3.11.2 |

```powershell
pip install numpy matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`01_extract.py`는 표준 라이브러리만 쓴다. 명령은 Windows의 `py` 런처 기준이며(리눅스·맥은 `python3`), `.sh` 스크립트는 bash(Git Bash 등)에서 실행하고 안의 `py`도 환경에 맞게 바꾼다.

## 5. 데이터 받는 법

- 출처: AI-Hub 「수학분야 학습자 역량 측정 데이터」 (dataSetSn 133)
  https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=133
- **원본은 AI-Hub 이용 약관상 재배포할 수 없어 이 저장소에 포함하지 않았다.** `data/`(원본에서 만든 CSV와 문항은행)도 파생물이라 올리지 않았다. AI-Hub 회원가입과 이용 신청 후 직접 내려받는다.
- 원본을 저장소 **루트**에 아래 폴더 이름 그대로 둔다 (zip은 풀지 않는다).

```
수학분야 학습자 역량 측정 데이터/
├── Training/[원천]성취수준데이터셋_train.zip
├── Validation/[원천]성취수준데이터셋_valid.zip
└── 수학지식체계 데이터셋/[라벨]수학 지식체계 데이터 세트_210611.json
```

## 6. 실행 순서

저장소 루트에서 실행한다. 앞 단계의 출력이 다음 단계의 입력이다. 걸리는 시간은 저자 PC(CPU, 다른 실험과 코어를 나눠 쓴 벽시계 시간) 기준 대략값이며, 재 보지 않은 것은 `[측정 예정]`으로 표시했다.

### 6.1 본 파이프라인

| 단계 | 명령 | 하는 일 | 걸리는 시간 |
|---|---|---|---|
| 1 | `py -I code/01_extract.py "수학분야 학습자 역량 측정 데이터" data` | 초4 응답·문항 CSV 생성 (`data/g4_*.csv`) | `[측정 예정]` |
| 2 | `py code/02_calibrate.py data results` | Train 응답으로 2PL 재보정 → `data/bank_g4s1.npz`, `results/calib_report.txt` | `[측정 예정]` |
| 3 | `py code/03_baselines_sim.py data/bank_g4s1.npz results` | 기존 규칙을 가짜 학생 1,000명 × θ 분포 3종 × τ 3종으로 평가 → `results/baselines_sim.csv` | `[측정 예정]` |
| 4 | 아래 학습 명령 (DQN·DDQN·PPO 각 seed 5개) | 각 1만 에피소드 학습 → `results/rl/`, `results/rl_pg/` | 한 번에 DQN 약 11분, DDQN 약 19분, PPO 약 9분 |
| 5 | `py code/05_replay.py data results "results/rl/*.pt"` | Validation 학생 실제 응답 재생 (DQN·DDQN·기존 규칙) → `results/replay.json` | `[측정 예정]` |
| 5' | `py code/05b_replay_pg.py data results` | 같은 학생으로 PPO 재생 → `results/rl_pg/replay_ppo.json` | `[측정 예정]` |
| 6 | `py code/pg_summarize.py results` | DQN·DDQN·PPO·기존 규칙 요약표 (`results/pg_summary.md`) | 수 초 |

4단계 학습 명령 (bash. PowerShell이면 `for ($s=0; $s -lt 5; $s++) { ... }`로 바꾼다):

```bash
mkdir -p results/rl results/rl_pg
for s in 0 1 2 3 4; do
  py code/dqn.py --algo dqn  --constrained 0 --seed $s --episodes 10000 --threads 1 --out results/rl
  py code/dqn.py --algo ddqn --constrained 0 --seed $s --episodes 10000 --threads 1 --out results/rl
  py code/pg.py  --constrained 0 --seed $s --episodes 10000 --lr 3e-3 --ent 0 --threads 1 --out results/rl_pg
done
```

학습은 seed마다 독립이라 여러 터미널에서 나눠 병렬로 돌려도 된다. `dqn.py` 옵션은 `py code/dqn.py -h`(`--algo`, `--seed`, `--episodes`, `--lr` 5e-4, `--train_dist` normal 등), `pg.py`는 `py code/pg.py -h`.

### 6.2 추가 실험 학습: 중앙 스케줄러

3만 에피소드, 균등분포 학습, Dueling, γ = 0.95, PPO 튜닝 후보 E, 검사 길이별 계획 여지(`15_headroom_tau.py`)는 실행 수가 많아 **중앙 스케줄러**로 돌렸다. `code/jobs.tsv`가 대기열(한 줄 = 우선순위, 결과 json, 로그, `py` 뒤 인자)이고, 스케줄러가 코어가 비면 결과 json이 아직 없는 줄을 하나씩 실행한다.

```powershell
py code/scheduler.py
```

상태는 `results/scheduler_state.json`, 로그는 `results/scheduler.log`에 남는다. 동시 실행 수 상한(`MAX_PY`, 기본 16)은 `scheduler.py` 맨 위에서 PC 코어 수에 맞게 바꾼다. 튜닝은 `bash code/tune_dqn.sh`, `bash code/tune_pg.sh`.

### 6.3 분석 스크립트 (학습 없음)

| 스크립트 | 하는 일 | 출력 |
|---|---|---|
| `08_lookahead.py` | 계획 여지(2step, rollout): `py code/08_lookahead.py data/bank_g4s1.npz results 1000 16 64 [workers]` | `results/lookahead_N1000_K16_M64.json` |
| `15_headroom_tau.py` | 검사 길이(τ)별 계획 여지. 계산은 스케줄러(`run`), 합치기는 `py code/15_headroom_tau.py merge` | `results/headroom_tau.md`, `headroom_tau.png` |
| `11_ablation_summary.py` | 학습량·학습 분포 비교 표: `py code/11_ablation_summary.py` | `results/ablation_summary.md` (RESULTS.md 5절에 요약) |
| `13_ext_summary.py` | Dueling, γ = 0.95 요약: `py code/13_ext_summary.py` | `results/ext_summary.md` (RESULTS.md 5절) |
| `13_diff_ci.py` | RL − 기준선 차이의 신뢰구간: `py code/13_diff_ci.py data/bank_g4s1.npz results` | `results/diff_ci.md` (RESULTS.md 3·4절) |
| `14_behavior.py` | 학습된 정책의 선택 분석: `py code/14_behavior.py` | `results/behavior.md` (RESULTS.md 8절) |
| `12_local_dependence.py` | 문항 간 상관 점검: `py code/12_local_dependence.py data results "results/rl/*.pt"` (약 6분) | `results/local_dependence.md` |

## 7. 결과 재현 방법

- **seed:** 본 학습은 `--seed 0~4`(5개)로 구분한다. 평가용 가짜 학생은 `EVAL_SEED = 12345`로 고정이라, 모든 규칙과 모델이 같은 응시자 1,000명(θ와 응답 난수 동일)을 만난다. 기존 규칙은 결정적이라 한 번만 돌린다. 보정은 `SEED = 0`.
- **튜닝은 본 실험과 seed가 겹치지 않는다:** 학습 seed 100, 평가 응시자 seed 777(11절).
- 4~6단계를 순서대로 돌리면 `results/rl/`, `rl_pg/`와 요약표가 만들어진다. PyTorch·numpy 버전, OS, 스레드 수가 다르면 수치가 조금 달라질 수 있다(비트 단위 재현은 확인하지 않았다). RL 수치는 seed 5개 평균 ± 95% CI이므로 그 범위 안에서 비슷해야 한다.
- 이 저장소의 `results/rl/*.json` 등에는 학습 기록과 최종 평가가 들어 있어, 학습 없이 요약 스크립트(`pg_summarize.py`, `11_ablation_summary.py`, `13_ext_summary.py`)만 돌려 표를 다시 만들 수 있다. 데이터를 읽는 평가(05, 05b, 08, 12, 13_diff_ci, 14)는 5절 원본과 1~2단계로 만든 `data/bank_g4s1.npz`가 필요하다(모델의 문항 순서가 이 문항은행에 묶여 있다).

## 8. 주요 결과

가짜 학생 1,000명(같은 응시자), 목표 정밀도 τ = 0.4(사후 sd ≤ 0.4). 지표는 **목표 정밀도까지의 평균 문항 수**(작을수록 좋음). RL은 학습 seed 5개 평균 ± 95% CI(t분포). 도달률, RMSE 등을 포함한 전체 표는 [`results/RESULTS.md`](results/RESULTS.md).

| 상황 | 기존 규칙 중 최고 | DQN | double DQN | PPO |
|---|---:|---:|---:|---:|
| 가짜 학생 θ~N(0,1) | MFI 6.50 | 7.00 ± 0.22 | 7.05 ± 0.16 | **6.56 ± 0.14** |
| 가짜 학생 θ~U(−3,3) (양 끝 실력 포함) | MEPV 8.60 | 9.92 ± 0.49 | 10.05 ± 0.61 | 9.17 ± 0.71 |
| 실제 학생 65명 재생 | MFI 7.09 | 7.69 ± 0.24 | 7.62 ± 0.29 | **7.17 ± 0.14** |

참고: 무작위 선택은 21.6문항. 실제 학생 재생은 Validation 220명 중 전체 응답으로 sd ≤ 0.4에 도달하고 6단원을 모두 푼 65명이며, 각 학생은 자기가 실제로 푼 문항 안에서만 고르고 실제 정오답으로 응답한다(RL 값은 seed 간 CI).

**차이의 신뢰구간** (같은 응시자끼리 짝지은 차이, seed와 응시자를 함께 재표본한 계층 부트스트랩 95% CI):

| 비교 (RL − MFI) | 평균 차이 | 95% CI | 판단 |
|---|---:|---|---|
| DQN, 가짜 학생 N(0,1) | +0.50 | [+0.34, +0.69] | RL이 더 김 |
| double DQN, 가짜 학생 N(0,1) | +0.55 | [+0.41, +0.70] | RL이 더 김 |
| **PPO**, 가짜 학생 N(0,1) | +0.07 | [−0.02, +0.19] | **차이 불분명 (0 포함)** |
| DQN, 실제 학생 65명 | +0.59 | [+0.21, +1.07] | RL이 더 김 |
| double DQN, 실제 학생 65명 | +0.53 | [+0.21, +0.89] | RL이 더 김 |
| **PPO**, 실제 학생 65명 | +0.08 | [−0.15, +0.33] | **차이 불분명 (0 포함)** |

- **Q1: RL은 MFI보다 짧은 시험을 만들지 못했다.** PPO는 MFI와 같고, DQN·double DQN은 약 0.5문항 길다. 정밀도(RMSE, 도달률)는 거의 같다.
- **Q2: 가짜 학생에서 본 순서가 실제 학생에서도 유지된다.** 차이의 크기도 비슷하다(PPO ≈ MFI, DQN 계열 +0.5).
- 양 끝 실력까지 넓힌 U(−3,3)에서는 DQN 계열의 격차가 +1.2~1.5문항으로 커진다(학습 분포가 N(0,1)이었던 영향으로 보임, 9절).
- 보정 점검: Validation 220명 응답 예측 AUC는 재보정 0.821, AI-Hub 제공 모수 0.818, 문항 정답률만 0.758 (`results/calib_report.txt`).

## 9. 왜 RL이 이기지 못했나: 원인 분석

핵심은 **"못 배워서"가 아니라 "이길 여지가 거의 없어서"**다. 자세한 표는 `results/RESULTS.md`.

| 점검 | 결과 | 위치 |
|---|---|---|
| **계획 여지** (학습 없이, 미리 내다보는 rollout 계획이 MFI보다 얼마나 짧은가) | −0.175 ± 0.073문항(약 3%). 두 수 앞 보기(2step)는 +0.018로 같거나 더 김. 즉 **탐욕 규칙이 거의 최적**이다. | RESULTS.md 6절, `lookahead_N1000_K16_M64.json` |
| **검사 길이를 늘려도?** (τ 0.5~0.25) | rollout 이득이 길이와 함께 커지지 않았다: τ=0.5 −2.4%, 0.4 −2.7%, 0.35 −0.3%(0 포함), 0.3 +0.2%(0 포함), 0.25 +0.0%(0 포함, 약 18문항). | RESULTS.md 7절, `headroom_tau.md` |
| **학습량** (double DQN 1만 → 3만 에피소드) | N(0,1) 7.05 → 6.98, 사실상 같음. 학습 곡선이 약 1.5만 에피소드부터 평평. | RESULTS.md 5절 |
| **학습 분포** (N(0,1) → U(−3,3)로 학습) | 오히려 나빠짐(N(0,1) 평가 8.47). 아주 낮은 실력만 좋아지고 중간·높은 실력은 나빠짐. | RESULTS.md 5절 |
| **구조·할인율** | Dueling은 나쁨(7.41 ± 0.31, 기존과 짝지은 차이 +0.36 ± 0.25). γ=0.95는 차이 없음(−0.08 ± 0.26). | RESULTS.md 5절 |
| **행동 분석** (학습된 정책이 실제로 고르는 문항) | DQN·DDQN은 MFI와 같은 문항을 고르는 비율이 약 46~48%(PPO 72%). 특히 실력이 높은 학생(θ ≥ 2)에게 MFI보다 4~5문항을 더 낸다. RL은 새 전략을 발견했다기보다 **MFI를 근사**했고, 근사 오차는 학습 데이터가 적은 극단 실력에 집중됐다. | RESULTS.md 8절 |
| **모형 가정: 지역 독립성** | 같은 시험지 문항 쌍의 잔차 상관이 독립일 때보다 약 0.13 높다. 사후 sd가 실제보다 작게 나와 절대 문항 수는 낙관적일 수 있으나, 정도는 RL과 MFI가 거의 같아(sd 비율 차이 ≤ 0.01) 비교 결론은 바뀌지 않는다. | RESULTS.md 9절, `local_dependence.md` |

## 10. 논의: Li 등과 결과가 다른 이유

아래는 **추정**이며 이 프로젝트에서 직접 검증하지 않았다.

- **차원·길이:** Li 등은 3차원·약 20문항 검사였고, 이 데이터는 1차원 2PL(변별도 중앙값 1.24)에서 약 6.5문항이면 목표 정밀도에 닿는다. 검사가 짧고 정보가 한 방향뿐이면 "지금 가장 정보가 큰 문항"을 고르는 MFI가 거의 최적이고, 미리 내다봐도 얻을 것이 작다(rollout −0.18문항). 다차원에서는 어느 차원의 정보를 먼저 얻을지 정하는 문제가 생겨 계획의 여지가 더 클 수 있다.
- **검사 길이만의 문제는 아니다:** 1차원에서 τ를 낮춰 검사를 18문항까지 늘려도 계획 여지는 커지지 않았다(RESULTS.md 7절). 이 차이를 차원 수 때문이라고 단정하지는 못한다.
- **평가 방식:** Li 등은 추정에 쓴 학생으로 평가했고 seed 반복과 신뢰구간이 없다. 이 프로젝트는 보정에 쓰지 않은 학생, seed 5개, 짝지은 신뢰구간으로 평가했다. 작은 차이가 우연이나 과적합으로 부풀려졌을 가능성을 줄였다.
- **데이터:** 학생마다 일부 문항만 푼 실제 학교 데이터라 가짜 학생 결과가 실제 응답 재생으로 얼마나 옮겨지는지를 함께 보았다(Q2).

## 11. 비교의 공정성: 하이퍼파라미터 튜닝

PPO만 튜닝하고 DQN은 고정 설정이면 불공정하므로 **같은 규칙**으로 학습률을 골랐다. 두 튜닝 모두 본 실험(seed 0~4, 평가 응시자 12345)과 겹치지 않게 **학습 seed 100, 평가 응시자 seed 777**, 후보당 2,000 에피소드 1회, 기준은 평가 응시자의 N(0,1) 평균 문항 수다.

| 알고리즘 | 후보 | 선택 | 비고 |
|---|---|---|---|
| double DQN (`results/dqn_tuning.md`) | lr 1e-4, **5e-4**, 1e-3, 3e-3 | 5e-4 (기존 값) | 1e-3, 3e-3은 학습 중 불안정. 선택이 본 실험 설정과 같아 본 실험은 그대로 사용 |
| PPO (표: RESULTS.md 2절) | lr 3e-4/1e-3/3e-3/1e-2, 엔트로피 0 또는 0.01 | lr 3e-3, 엔트로피 0 | 최선값이 후보 범위 안쪽(1e-3, 1e-2 모두 더 나쁨) |

기본 DQN은 따로 튜닝하지 않고 같은 설정을 썼다. 튜닝 규모(후보 4~5개, 학습률 위주)가 작아, 더 넓게 튜닝하면 결과가 달라질 수 있다.

## 12. 학습된 모델 (다운로드)

학습된 모델 44개(개당 약 0.2 MB)는 데이터에서 추정한 문항 모수를 함께 담고 있어, 데이터 이용 규정 확인 후 공개 예정이다(현재 저장소에는 미포함). 같은 결과는 6절의 학습 명령으로 다시 만들 수 있다.

- 일괄 링크: https://github.com/rerorn2021/rl-project/tree/main/results (모델 폴더: `rl`, `rl_pg`, `rl_ablation`, `rl_ext`, `rl_dqn_tune`, `rl_pg_tune`). 별도 저장소·드라이브 링크를 쓰면 `[모델 다운로드 링크]`
- 같은 이름의 `.json`에 학습 곡선과 최종 평가가 있다.
- 파일 이름 `ddqn_c0_s3.pt` = 알고리즘(dqn / ddqn / ppo), `c0`(기본 설정), 학습 seed.
- **주 결과(8절)에 쓴 모델은 처음 15개**(`results/rl/`, `results/rl_pg/`)이고, 나머지는 9절 원인 분석과 11절 튜닝용이다.

| 파일 | 내용 | seed | 크기 |
|---|---|---:|---:|
| [`results/rl/ddqn_c0_s0.pt`](results/rl/ddqn_c0_s0.pt) | DQN·DDQN 본 학습 (1만 에피소드) | 0 | 194 KB |
| [`results/rl/ddqn_c0_s1.pt`](results/rl/ddqn_c0_s1.pt) | DQN·DDQN 본 학습 (1만 에피소드) | 1 | 194 KB |
| [`results/rl/ddqn_c0_s2.pt`](results/rl/ddqn_c0_s2.pt) | DQN·DDQN 본 학습 (1만 에피소드) | 2 | 194 KB |
| [`results/rl/ddqn_c0_s3.pt`](results/rl/ddqn_c0_s3.pt) | DQN·DDQN 본 학습 (1만 에피소드) | 3 | 194 KB |
| [`results/rl/ddqn_c0_s4.pt`](results/rl/ddqn_c0_s4.pt) | DQN·DDQN 본 학습 (1만 에피소드) | 4 | 194 KB |
| [`results/rl/dqn_c0_s0.pt`](results/rl/dqn_c0_s0.pt) | DQN·DDQN 본 학습 (1만 에피소드) | 0 | 194 KB |
| [`results/rl/dqn_c0_s1.pt`](results/rl/dqn_c0_s1.pt) | DQN·DDQN 본 학습 (1만 에피소드) | 1 | 194 KB |
| [`results/rl/dqn_c0_s2.pt`](results/rl/dqn_c0_s2.pt) | DQN·DDQN 본 학습 (1만 에피소드) | 2 | 194 KB |
| [`results/rl/dqn_c0_s3.pt`](results/rl/dqn_c0_s3.pt) | DQN·DDQN 본 학습 (1만 에피소드) | 3 | 194 KB |
| [`results/rl/dqn_c0_s4.pt`](results/rl/dqn_c0_s4.pt) | DQN·DDQN 본 학습 (1만 에피소드) | 4 | 194 KB |
| [`results/rl_pg/ppo_c0_s0.pt`](results/rl_pg/ppo_c0_s0.pt) | PPO 본 학습 (1만 에피소드) | 0 | 231 KB |
| [`results/rl_pg/ppo_c0_s1.pt`](results/rl_pg/ppo_c0_s1.pt) | PPO 본 학습 (1만 에피소드) | 1 | 231 KB |
| [`results/rl_pg/ppo_c0_s2.pt`](results/rl_pg/ppo_c0_s2.pt) | PPO 본 학습 (1만 에피소드) | 2 | 231 KB |
| [`results/rl_pg/ppo_c0_s3.pt`](results/rl_pg/ppo_c0_s3.pt) | PPO 본 학습 (1만 에피소드) | 3 | 231 KB |
| [`results/rl_pg/ppo_c0_s4.pt`](results/rl_pg/ppo_c0_s4.pt) | PPO 본 학습 (1만 에피소드) | 4 | 231 KB |
| [`results/rl_ablation/c0_ep30k/ddqn_c0_s0.pt`](results/rl_ablation/c0_ep30k/ddqn_c0_s0.pt) | double DQN, 학습량 3만 에피소드 | 0 | 194 KB |
| [`results/rl_ablation/c0_ep30k/ddqn_c0_s1.pt`](results/rl_ablation/c0_ep30k/ddqn_c0_s1.pt) | double DQN, 학습량 3만 에피소드 | 1 | 194 KB |
| [`results/rl_ablation/c0_ep30k/ddqn_c0_s2.pt`](results/rl_ablation/c0_ep30k/ddqn_c0_s2.pt) | double DQN, 학습량 3만 에피소드 | 2 | 194 KB |
| [`results/rl_ablation/c0_ep30k/ddqn_c0_s3.pt`](results/rl_ablation/c0_ep30k/ddqn_c0_s3.pt) | double DQN, 학습량 3만 에피소드 | 3 | 194 KB |
| [`results/rl_ablation/c0_ep30k/ddqn_c0_s4.pt`](results/rl_ablation/c0_ep30k/ddqn_c0_s4.pt) | double DQN, 학습량 3만 에피소드 | 4 | 194 KB |
| [`results/rl_ablation/c0_unif10k/ddqn_c0_s0.pt`](results/rl_ablation/c0_unif10k/ddqn_c0_s0.pt) | double DQN, 균등분포 U(−3,3)로 학습 | 0 | 194 KB |
| [`results/rl_ablation/c0_unif10k/ddqn_c0_s1.pt`](results/rl_ablation/c0_unif10k/ddqn_c0_s1.pt) | double DQN, 균등분포 U(−3,3)로 학습 | 1 | 194 KB |
| [`results/rl_ablation/c0_unif10k/ddqn_c0_s2.pt`](results/rl_ablation/c0_unif10k/ddqn_c0_s2.pt) | double DQN, 균등분포 U(−3,3)로 학습 | 2 | 194 KB |
| [`results/rl_ablation/c0_unif10k/ddqn_c0_s3.pt`](results/rl_ablation/c0_unif10k/ddqn_c0_s3.pt) | double DQN, 균등분포 U(−3,3)로 학습 | 3 | 194 KB |
| [`results/rl_ablation/c0_unif10k/ddqn_c0_s4.pt`](results/rl_ablation/c0_unif10k/ddqn_c0_s4.pt) | double DQN, 균등분포 U(−3,3)로 학습 | 4 | 194 KB |
| [`results/rl_ext/dueling_ddqn/ddqn_c0_s0.pt`](results/rl_ext/dueling_ddqn/ddqn_c0_s0.pt) | Dueling double DQN | 0 | 195 KB |
| [`results/rl_ext/dueling_ddqn/ddqn_c0_s1.pt`](results/rl_ext/dueling_ddqn/ddqn_c0_s1.pt) | Dueling double DQN | 1 | 195 KB |
| [`results/rl_ext/dueling_ddqn/ddqn_c0_s2.pt`](results/rl_ext/dueling_ddqn/ddqn_c0_s2.pt) | Dueling double DQN | 2 | 195 KB |
| [`results/rl_ext/dueling_ddqn/ddqn_c0_s3.pt`](results/rl_ext/dueling_ddqn/ddqn_c0_s3.pt) | Dueling double DQN | 3 | 195 KB |
| [`results/rl_ext/dueling_ddqn/ddqn_c0_s4.pt`](results/rl_ext/dueling_ddqn/ddqn_c0_s4.pt) | Dueling double DQN | 4 | 195 KB |
| [`results/rl_ext/gamma095_ddqn/ddqn_c0_s0.pt`](results/rl_ext/gamma095_ddqn/ddqn_c0_s0.pt) | double DQN, γ = 0.95 | 0 | 194 KB |
| [`results/rl_ext/gamma095_ddqn/ddqn_c0_s1.pt`](results/rl_ext/gamma095_ddqn/ddqn_c0_s1.pt) | double DQN, γ = 0.95 | 1 | 194 KB |
| [`results/rl_ext/gamma095_ddqn/ddqn_c0_s2.pt`](results/rl_ext/gamma095_ddqn/ddqn_c0_s2.pt) | double DQN, γ = 0.95 | 2 | 194 KB |
| [`results/rl_ext/gamma095_ddqn/ddqn_c0_s3.pt`](results/rl_ext/gamma095_ddqn/ddqn_c0_s3.pt) | double DQN, γ = 0.95 | 3 | 194 KB |
| [`results/rl_ext/gamma095_ddqn/ddqn_c0_s4.pt`](results/rl_ext/gamma095_ddqn/ddqn_c0_s4.pt) | double DQN, γ = 0.95 | 4 | 194 KB |
| [`results/rl_dqn_tune/A/ddqn_c0_s100.pt`](results/rl_dqn_tune/A/ddqn_c0_s100.pt) | double DQN 튜닝 후보(seed 100, 2,000 에피소드) 후보 A | 100 | 194 KB |
| [`results/rl_dqn_tune/B/ddqn_c0_s100.pt`](results/rl_dqn_tune/B/ddqn_c0_s100.pt) | double DQN 튜닝 후보(seed 100, 2,000 에피소드) 후보 B | 100 | 194 KB |
| [`results/rl_dqn_tune/C/ddqn_c0_s100.pt`](results/rl_dqn_tune/C/ddqn_c0_s100.pt) | double DQN 튜닝 후보(seed 100, 2,000 에피소드) 후보 C | 100 | 194 KB |
| [`results/rl_dqn_tune/D/ddqn_c0_s100.pt`](results/rl_dqn_tune/D/ddqn_c0_s100.pt) | double DQN 튜닝 후보(seed 100, 2,000 에피소드) 후보 D | 100 | 194 KB |
| [`results/rl_pg_tune/A/ppo_c0_s100.pt`](results/rl_pg_tune/A/ppo_c0_s100.pt) | PPO 튜닝 후보(seed 100, 2,000 에피소드) 후보 A | 100 | 231 KB |
| [`results/rl_pg_tune/B/ppo_c0_s100.pt`](results/rl_pg_tune/B/ppo_c0_s100.pt) | PPO 튜닝 후보(seed 100, 2,000 에피소드) 후보 B | 100 | 231 KB |
| [`results/rl_pg_tune/C/ppo_c0_s100.pt`](results/rl_pg_tune/C/ppo_c0_s100.pt) | PPO 튜닝 후보(seed 100, 2,000 에피소드) 후보 C | 100 | 231 KB |
| [`results/rl_pg_tune/D/ppo_c0_s100.pt`](results/rl_pg_tune/D/ppo_c0_s100.pt) | PPO 튜닝 후보(seed 100, 2,000 에피소드) 후보 D | 100 | 231 KB |
| [`results/rl_pg_tune/E/ppo_c0_s100.pt`](results/rl_pg_tune/E/ppo_c0_s100.pt) | PPO 튜닝 후보(seed 100, 2,000 에피소드) 후보 E | 100 | 231 KB |

**불러오는 법.** 모델의 문항 순서가 문항은행에 묶여 있으므로, 5절 원본에서 1~2단계로 만든 `data/bank_g4s1.npz`가 필요하다. 저장소 루트에서:

```python
import sys, torch
sys.path.insert(0, 'code')
from cat_env import Bank
from dqn import QNet

bank = Bank('data/bank_g4s1.npz')

# DQN / double DQN (results/rl/*.pt, rl_ablation, rl_ext/gamma095_ddqn, 튜닝 후보): state_dict 그대로
net = QNet(bank)
net.load_state_dict(torch.load('results/rl/ddqn_c0_s0.pt', map_location='cpu'))
net.eval()

# PPO (results/rl_pg/*.pt, rl_pg_tune): 'pi'(정책)와 'v'(가치) 두 개가 들어 있다. 정책은 같은 QNet 구조
pi = QNet(bank)
pi.load_state_dict(torch.load('results/rl_pg/ppo_c0_s0.pt', map_location='cpu')['pi'])
pi.eval()

# Dueling (results/rl_ext/dueling_ddqn/*.pt): code/dqn_ext.py의 DuelingQNet(bank)로 같은 방식으로 불러온다
```

문항을 고르려면 `dqn.greedy(net, ep)`(고를 수 있는 문항 중 점수 최대)를 쓴다. 평가 예시는 `code/05_replay.py`(DQN·DDQN), `code/05b_replay_pg.py`(PPO)를 보면 된다.

## 13. 한계

- 1차원 2PL 가정. 단원 간 정답률 상관은 0.54~0.63이라 하나의 실력으로 다룰 만하지만 완전히 같지는 않다.
- 가짜 학생은 보정된 모형대로만 응답해 결과가 낙관적일 수 있다. 실제 학생 재생은 65명으로 작고, 학생당 고를 수 있는 문항이 적다.
- 같은 시험지 문항 사이의 지역 의존성 때문에 절대 문항 수는 낙관적일 수 있다(9절).
- 학생 실력이 응시 기간(2020년 1~10월) 중 변했을 수 있다.
- RL 학습량이 Li 등보다 작다(1만 에피소드, CPU). 3만 에피소드까지는 차이가 줄지 않았지만 그 이상은 확인하지 않았다.
- 튜닝 범위가 작고(후보 4~5개), 기본 DQN은 튜닝하지 않았다.
- 10절의 원인 설명은 추정이다.
- AI-Hub 제공 모수의 추정 절차를 확인하지 못해 Train 응답만으로 다시 보정했다.

## 14. 보고서

- 발표 자료(PPT): [`report/RL_CAT_final.pptx`](report/RL_CAT_final.pptx)
- PDF: [`report/RL_CAT_final.pdf`](report/RL_CAT_final.pdf)

## 15. 참고문헌

- Li, J., Gibbons, R., & Ročková, V. (2025). *Deep Computerized Adaptive Testing*. arXiv:2502.19275. 코드: https://github.com/JiguangLi/deep_CAT
- AI-Hub, 수학분야 학습자 역량 측정 데이터 (아이스크림에듀, 2021). https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=133
- 서강대학교 CSEG516 강화학습개론 강의 자료.
