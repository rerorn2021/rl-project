"""기존 문항 선택 규칙 3종과 평가 함수.

Random : 고를 수 있는 문항 중 무작위
MFI    : 현재 EAP에서 Fisher 정보 a^2 p (1-p)가 가장 큰 문항
MEPV   : 다음 응답 뒤 기대 사후분산이 가장 작은 문항 (한 걸음 베이즈 규칙)
모든 규칙은 환경의 mask()를 따르므로 단원 조건이 똑같이 적용된다.
"""
import numpy as np

from cat_env import GRID, CATEpisode


def pick_random(ep):
    return int(ep.rng.choice(np.flatnonzero(ep.mask())))


def pick_mfi(ep):
    m = ep.mask()
    bk = ep.bk
    p = 1 / (1 + np.exp(-bk.a * (ep.mean - bk.b)))
    info = bk.a ** 2 * p * (1 - p)
    info[~m] = -np.inf
    return int(np.argmax(info))


def pick_mepv(ep):
    m = ep.mask()
    idx = np.flatnonzero(m)
    P = ep.bk.P[idx]                       # (k, G)
    w1 = ep.post[None] * P                 # 맞힐 때
    w0 = ep.post[None] * (1 - P)           # 틀릴 때
    p1, p0 = w1.sum(1), w0.sum(1)

    def var(w, s):
        mu = (w @ GRID) / s
        return (w @ GRID ** 2) / s - mu ** 2
    ev = p1 * var(w1, p1) + p0 * var(w0, p0)
    return int(idx[np.argmin(ev)])


RULES = {'Random': pick_random, 'MFI': pick_mfi, 'MEPV': pick_mepv}


# ---------- 단원 조건을 아는 기존 규칙 (Kingsbury–Zara 계열) ----------
# 마스크만 쓰면 탐욕 규칙은 남은 칸이 빠듯해질 때까지 단원을 미루므로 지나치게 불리하다.
# 공정한 비교를 위해 단원을 의식하는 두 가지 변형을 둔다.

def _short_units(ep):
    left = np.bincount(ep.bk.unit[ep.mask()], minlength=ep.bk.n_units)
    return (ep.counts < ep.umin) & (left > 0)


def cover_first(rule):
    """아직 못 채운 단원이 있으면 그 단원 안에서만 고른다 (먼저 채우기)."""
    def pick(ep):
        short = _short_units(ep)
        if short.any():
            saved = ep.mask
            base = saved()
            ep.mask = lambda: base & short[ep.bk.unit]
            try:
                return rule(ep)
            finally:
                ep.mask = saved
        return rule(ep)
    return pick


def cover_when_precise(rule):
    """정밀도에 도달했는데 단원이 남았을 때만 못 채운 단원에서 고른다 (나중에 채우기)."""
    def pick(ep):
        short = _short_units(ep)
        if short.any() and ep.sd <= ep.tau:
            saved = ep.mask
            base = saved()
            ep.mask = lambda: base & short[ep.bk.unit]
            try:
                return rule(ep)
            finally:
                ep.mask = saved
        return rule(ep)
    return pick


RULES_CONSTRAINED = {
    **RULES,
    'MFI-first': cover_first(pick_mfi), 'MFI-late': cover_when_precise(pick_mfi),
    'MEPV-first': cover_first(pick_mepv), 'MEPV-late': cover_when_precise(pick_mepv),
}


def run_episode(bank, policy, rng, **kw):
    ep = CATEpisode(bank, rng, **kw)
    while not ep.done:
        ep.step(policy(ep))
    return ep


def summarize(eps, thetas, n_items):
    """에피소드 목록 -> 지표 dict."""
    L = np.array([e.t for e in eps])
    est = np.array([e.mean for e in eps])
    th = np.asarray(thetas, float)
    err = est - th
    cnt = np.zeros(n_items)
    for e in eps:
        cnt[e.items] += 1
    N = len(eps)
    expo = cnt / N
    overlap = (cnt * (cnt - 1)).sum() / (N * (N - 1)) / L.mean()   # 두 응시자가 공유하는 문항 비율
    return {
        'length': L.mean(),
        'length_sd': L.std(),
        'reached': np.mean([e.reached for e in eps]),
        'rmse': np.sqrt((err ** 2).mean()),
        'bias': err.mean(),
        'max_exposure': expo.max(),
        'items_used': (cnt > 0).mean(),
        'overlap': overlap,
        'L': L, 'err': err,
    }


def sample_thetas(kind, n, rng, bank):
    if kind == 'normal':
        return rng.standard_normal(n)
    if kind == 'empirical':
        return rng.choice(bank.theta_train, n)
    if kind == 'uniform':
        return rng.uniform(-3, 3, n)
    raise ValueError(kind)
