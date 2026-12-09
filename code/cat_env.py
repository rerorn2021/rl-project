"""적응형 시험(CAT) 환경.

- 실력 θ의 사후분포를 격자 61점([-4, 4])으로 정확히 갱신한다. 사전분포는 N(0,1).
- 행동 = 아직 내지 않은 문항 하나. 고를 수 없는 문항은 mask()가 False.
- 보상 = 문항마다 -1. 종료 조건을 만족하면 끝 (Li et al. 식 (7)).
- 종료 조건: 사후 sd <= tau 이고 단원 조건(필요 단원마다 최소 umin문항)을 채움.
  또는 H문항에 도달, 또는 고를 문항이 없음.
- 단원 조건(constrained=True): 단원마다 최소 umin, 최대 umax문항.
  남은 칸이 못 채운 단원 수와 같아지면 못 채운 단원의 문항만 고를 수 있다.
- 두 가지 응답 방식:
  가짜 학생: theta를 주면 2PL 확률대로 응답을 뽑는다.
  실제 응답 재생: responses={문항번호: 0/1}을 주면 그 학생이 푼 문항만 고를 수 있고 실제 응답을 쓴다.
"""
import numpy as np

GRID = np.linspace(-4, 4, 61)
LOG_PRIOR = -GRID ** 2 / 2


class Bank:
    def __init__(self, path):
        d = np.load(path)
        self.item = d['item']
        self.a = d['a'].astype(np.float64)
        self.b = d['b'].astype(np.float64)
        self.unit = d['unit'].astype(int)
        self.unit_names = list(d['unit_names'])
        self.theta_train = d['theta_train']
        self.n = len(self.a)
        self.n_units = len(self.unit_names)
        # P[j, g] = 격자점 g에서 문항 j를 맞힐 확률
        self.P = 1 / (1 + np.exp(-self.a[:, None] * (GRID[None, :] - self.b[:, None])))
        self.logP = np.log(self.P)
        self.logQ = np.log1p(-self.P)
        self.unit_onehot = np.eye(self.n_units)[self.unit]          # (n, U)


class CATEpisode:
    def __init__(self, bank, rng, theta=None, responses=None, tau=0.4, H=30,
                 constrained=False, umin=1, umax=5):
        self.bk, self.rng = bank, rng
        self.theta, self.responses = theta, responses
        self.tau, self.H = tau, H
        self.constrained, self.umin, self.umax = constrained, umin, umax
        self.logpost = LOG_PRIOR.copy()
        self.used = np.zeros(bank.n, bool)
        if responses is None:
            self.avail = np.ones(bank.n, bool)
        else:
            self.avail = np.zeros(bank.n, bool)
            self.avail[list(responses)] = True
        self.counts = np.zeros(bank.n_units, int)
        # 채워야 할 단원: 고를 수 있는 문항이 있는 단원만
        self.required = np.bincount(bank.unit[self.avail], minlength=bank.n_units) > 0
        self.t = 0
        self.items, self.ys = [], []
        self._update_stats()
        self.done = False

    # ---------- 사후분포 ----------
    def _update_stats(self):
        w = np.exp(self.logpost - self.logpost.max())
        self.post = w / w.sum()
        self.mean = float(self.post @ GRID)
        self.sd = float(np.sqrt(max(self.post @ (GRID - self.mean) ** 2, 0.0)))

    def coverage_ok(self):
        if not self.constrained:
            return True
        need = np.minimum(self.umin, np.bincount(self.bk.unit[self.avail], minlength=self.bk.n_units))
        return bool(np.all(self.counts >= need))

    # ---------- 행동 마스크 ----------
    def mask(self):
        m = self.avail & ~self.used
        if self.constrained:
            m &= self.counts[self.bk.unit] < self.umax
            left = np.bincount(self.bk.unit[m], minlength=self.bk.n_units)
            short = (self.counts < self.umin) & (left > 0)        # 아직 못 채운 단원
            if short.sum() >= self.H - self.t:                    # 남은 칸이 빠듯함
                m &= short[self.bk.unit]
        return m

    # ---------- 한 문항 진행 ----------
    def step(self, j):
        assert not self.done and self.mask()[j]
        if self.responses is None:
            y = int(self.rng.random() < 1 / (1 + np.exp(-self.bk.a[j] * (self.theta - self.bk.b[j]))))
        else:
            y = int(self.responses[j])
        self.logpost += self.bk.logP[j] if y else self.bk.logQ[j]
        self.used[j] = True
        self.counts[self.bk.unit[j]] += 1
        self.t += 1
        self.items.append(j); self.ys.append(y)
        self._update_stats()
        reached = self.sd <= self.tau and self.coverage_ok()
        self.done = reached or self.t >= self.H or not self.mask().any()
        self.reached = reached
        return -1.0, self.done

    # ---------- RL용 상태 벡터 ----------
    def state(self):
        return np.concatenate([self.post, [self.t / self.H],
                               self.counts / max(self.umax, 1)]).astype(np.float32)


STATE_DIM = len(GRID) + 1  # + n_units (Bank에 따라)
