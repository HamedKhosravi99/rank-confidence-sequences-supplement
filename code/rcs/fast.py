"""Integer screening and witness search for uniform RankCS (Algorithm 3).

The reference integer program remains the fallback. Only a checked upper
or lower bound decides a comparison before it. See FILTER.md for proofs.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

from .certify import ExactILPCertifier, _capped_wealth, _check, transitive_closure


def _bounds(c, d):
    """Simultaneous lower bounds on the cost of an order containing j <= ell."""
    b = np.minimum(np.minimum(c, c.T), c + c.T)
    b[d] = c.T[d]
    b[d.T] = c[d.T]
    base = b.sum() // 2
    delta = c - b
    delta[d] = 0
    z = d.astype(np.int64)
    np.fill_diagonal(z, 1)
    left = z @ delta
    right = delta @ z
    cross = base + left @ z
    # Array axes j,m,ell. Charge every outside vertex m once.
    in_cone = z.astype(bool)
    outside = ~(in_cone[:, :, None] | in_cone[None, :, :])
    a = left[:, :, None]
    b = right[None, :, :]
    cut = np.minimum(a, b)
    triple = a + b + c.T[:, :, None] + c.T[None, :, :]
    triple = np.where(d.T[:, :, None] | d.T[None, :, :], cut, triple)
    strict = cross + np.where(outside, cut, 0).sum(axis=1)
    tied = cross + c.T + np.where(outside, np.minimum(cut, triple), 0).sum(axis=1)
    return np.where(d.T, strict, np.minimum(strict, tied))


def _fix(d, j, ell):
    """Under j<=ell, everything above ell is strictly above everything below j."""
    a = d[j].copy()
    a[j] = True
    b = d.T[ell].copy()
    b[ell] = True
    forced = b[:, None] & a[None, :]
    forced[ell, j] = False
    zero = d | forced
    one = zero.T.copy()
    one[j, ell] = True
    return zero, one


def _pack(c, zero, one, j, ell, stop):
    """Lower bound from a disjoint allocation of arc costs to triangles."""
    z = c.copy()
    z[one | zero] = 0
    fee = np.minimum(z, z.T).clip(min=0)
    pos = (z - fee).clip(min=0)
    neg = (-z).clip(min=0)
    value = c[one].sum() + fee.sum() // 2 - neg.sum()
    if value > stop:
        return value
    # A forbidden flip can safely be charged any finite price.
    pos[zero] = neg[one] = np.abs(c).max()
    r, s = np.where(pos > 0)
    priority = (r == j) | (s == ell)
    for k in np.argsort(~priority):
        a, b = r[k], s[k]
        x = np.minimum(neg[a], neg[:, b])
        add = x.sum()
        if add > pos[a, b]:
            x = np.diff(np.r_[0, x.cumsum().clip(max=pos[a, b])])
            add = pos[a, b]
        value += add
        if value > stop:
            break
        neg[a] -= x
        neg[:, b] -= x
    return value


class FastExactCertifier(ExactILPCertifier):
    """Alternative implementation of the uniform exact comparison test.

    Defaults to the reference ILP for any undecided comparison. With
    fallback=False, uncertain marks all remaining undecided directions.
    Each such direction is left uncertified and retried at the next look.
    """

    def __init__(self, n_models: int, alpha: float, *, tol_rel: float = 1e-9, fallback: bool = True):
        if not 0 < alpha < 1 or not math.isfinite(tol_rel) or tol_rel < 0:
            raise ValueError("need 0 < alpha < 1 and finite tol_rel >= 0")
        n_models = int(n_models) if isinstance(n_models, np.integer) else n_models
        super().__init__(n_models, alpha, tol_rel=tol_rel)
        if not (math.isfinite(self._tol) and math.isfinite(self._n * self._c)):
            raise ValueError("nonfinite tolerance or wealth cap")
        self.fallback = fallback
        self.n_lp = self.n_fallback = self.n_packed = self.n_branches = 0
        self._peaks = np.zeros_like(self._d, dtype=float)
        self._eye = np.eye(n_models, dtype=bool)
        self._upper = np.empty_like(self._hist, dtype=np.int64)
        self._q = 58 - 2 * self._n.bit_length() - math.frexp(self._c)[1]
        self._threshold = math.ceil(math.ldexp(self._tol, self._q))
        self.uncertain = np.zeros_like(self._d)

    def _minorant(self, wealth, shift):
        return np.floor(np.ldexp(wealth, shift)).astype(np.int64) - math.ceil(math.ldexp(self._c, shift))

    def _filter(self, c):
        while True:
            # At the cap, the entire excess can be exactly one tolerance.
            # The original shortcut also includes the direct threshold.
            h = math.ceil(math.ldexp(self._c, self._q))
            direct = c >= (self._n - 1) * h
            add = (direct | (_bounds(c, self._d) > self._threshold)) & ~(self._d | self._eye)
            if not add.any():
                return
            self._d = transitive_closure(self._d | add)
            if np.diag(self._d).any():
                self._d = ~self._eye
                return

    def _valid(self, masks):
        """A survivor needs a strict upper bound at every historical look."""
        return (masks @ self._upper[: self._t + 1].T < -self._threshold).all(axis=1)

    def _keep(self, v, todo):
        """Only try the integer check on potentially useful candidate orders."""
        i, j = self._pairs.T
        masks = v[:, i] <= v[:, j]
        g = masks @ self._hist[: self._t + 1].T - self._c * masks.sum(axis=1, keepdims=True)
        picks = []
        for x in masks[g.max(axis=1) < -self._tol]:
            if (todo & x).any() and self._valid(x[None, :])[0]:
                picks.append(x)
                todo &= ~x
        if picks:
            self._witnesses = np.vstack([self._witnesses, picks])

    def _candidates(self, idx, score):
        """Move each query's endpoints together, nudging the surrounding levels."""
        d = self._d
        j, ell = self._pairs[idx].T
        center = score[j] + score[ell]
        r = np.arange(len(j))
        u = 2.0 * score
        x = np.where(d[j], np.minimum(u, center[:, None] - 1), u)
        x = np.where(d.T[ell], np.maximum(x, center[:, None] + 1), x)
        x[r, j] = x[r, ell] = center
        return x

    def _clusters(self, idx, ed):
        """Try large ties by ranking separately on either side of a split."""
        m = self.n_models
        j, ell = self._pairs[idx].T
        r = np.arange(len(j))
        d = self._d
        low = d[j] | d[ell]
        high = d.T[j] | d.T[ell]
        z = ed[None, :, :] | (high[:, :, None] & low[:, None, :])
        z[r, j] = z[r, ell] = low
        z[r, :, j] = z[r, :, ell] = high
        lo, hi = z.sum(2), z.sum(1)
        vals = []
        for score in (lo, -hi, np.where(lo > hi, lo, -hi)):
            x = np.argsort(np.argsort(score, axis=1), axis=1)
            for center in (m // 2, m // 4, 3 * m // 4):
                y = x >= center
                a = (z & y[:, None, :]).sum(2)
                b = (z & ~y[:, :, None]).sum(1)
                build = np.where(y, a + 1, -b - 1)
                build[r, ell] = build[r, j]
                vals.extend([build, np.where(y, a, -b), np.where(y, lo, -b), np.where(y, a, -hi)])
        return np.concatenate(vals)

    def _guess(self, todo):
        f = np.log1p(self._peaks)
        p = f.sum(axis=1) - f.sum(axis=0)
        topo = self._d.sum(axis=1) - self._d.sum(axis=0)
        self._keep(np.array([np.zeros_like(p), p, topo]), todo)
        for score in (topo, p, np.argsort(np.argsort(p))):
            if not todo.any():
                return
            self._batches(self._candidates, score, todo, 1)
        for t in (np.inf, 1, 5):
            if not todo.any():
                return
            ed = self._d | (self._peaks > self._c * t)
            self._batches(self._clusters, ed, todo, 36)

    def _batches(self, create, scores, todo, per_pair):
        # Bound the temporary float conversions in the proposed-order matrix.
        step = max(1, (32 << 20) // (per_pair * 8 * (self._n + self._t + 1)))
        idx = np.flatnonzero(todo)
        for start in range(0, len(idx), step):
            batch = idx[start : start + step]
            batch = batch[todo[batch]]
            if batch.size:
                self._keep(create(batch, scores), todo)

    def _dual(self, times, weights, A, rhs, prices, zero, one):
        """Verify a lower bound using integer arithmetic. LP values are suggestions."""
        extra = 0 if len(times) == 1 else 16
        if extra:
            w = np.rint(np.clip(weights, 0, 1) * (1 << extra)).astype(np.int64)
        else:
            w = np.ones(1, dtype=np.int64)
        total = int(w.sum())
        if total <= 0 or total > (2 << extra):
            return False
        shift = self._q - extra
        costs = w @ self._minorant(self._hist[times], shift)
        tol = total * math.ceil(math.ldexp(self._tol, shift))
        multipliers = np.floor(np.ldexp(np.maximum(0, prices), shift) * total)
        if not multipliers.sum() < 2**58:
            return False
        z = multipliers.astype(np.int64)
        red = costs + A.astype(np.int64).T @ z
        bound = red[one].sum() + np.minimum(red[~one & ~zero], 0).sum() - rhs @ z
        return bound > tol

    def _rounded(self, y, p):
        mat = np.zeros_like(self._peaks)
        mat.ravel()[self._flat] = y
        i, j = self._pairs.T
        levels = np.round([(1 - mat).sum(axis=1), mat.sum(axis=0), (mat.T - mat).sum(axis=1)], 6)
        masks = levels[:, i] <= levels[:, j]
        good = masks[:, p] & self._valid(masks)
        if good.any():
            return masks[good.argmax()]
        return None

    def _lp_search(self, p, zero, one, used, times, limit, depth):
        """Return a witness array, None (certified) or _UNRESOLVED.

        Shared cuts and call times remain valid in either child. The LP
        objective alone cannot certify, even for a reported optimum.
        """
        n = self._n
        y = one.astype(float)
        y[(self._hist[self._t] <= self._c) & ~zero] = 1
        bounds = np.column_stack([one, ~zero]).astype(float)
        for _ in range(12):
            if self.n_lp >= limit:
                break
            lhs = self._static @ y
            used |= (lhs > self._static_ub + 1e-7) | (lhs < self._static_lb - 1e-7)
            flag = used.nonzero()[0]
            # The reference matrix starts with n/2 totality rows.
            rhs = np.where(flag < n // 2, -1, 1)
            A = self._static[flag].multiply(rhs[:, None]).tocsr()
            if len(times) == 1:
                res = linprog(
                    self._hist[self._t] - self._c, A_ub=A, b_ub=rhs, bounds=bounds, method="highs-ds"
                )
            else:
                rows = csr_matrix(self._hist[times] - self._c)
                block = vstack(
                    [hstack([A, csr_matrix((A.shape[0], 1))]), hstack([rows, -np.ones((len(times), 1))])],
                    format="csr",
                )
                res = linprog(
                    np.r_[np.zeros(n), 1.0],
                    A_ub=block,
                    b_ub=np.r_[rhs, np.zeros(len(times))],
                    bounds=np.vstack([bounds, [-np.inf, np.inf]]),
                    method="highs-ds",
                )
            self.n_lp += 1
            if not res.success:
                break
            y = res.x[:n]
            if res.fun > 0:
                dual = -res.ineqlin.marginals
                if self._dual(times, dual[len(rhs) :], A, rhs, dual[: len(rhs)], zero, one):
                    return None
            # A global witness can escape even from the opposite branch.
            witness = self._rounded(y, p)
            if witness is not None:
                return witness
            values = self._hist[: self._t + 1] @ y - self._c * y.sum()
            worst = int(values.argmax())
            if worst not in times and values[worst] > -self._tol:
                times.append(worst)
                continue
            lhs = self._static @ y
            if ((lhs > self._static_ub + 1e-7) | (lhs < self._static_lb - 1e-7)).any():
                continue
            frac = np.flatnonzero((y > 1e-7) & (y < 1 - 1e-7) & ~(zero | one))
            if depth >= 7 or not len(frac):
                break
            at = frac[np.max(self._hist[times][:, frac], axis=0).argmax()]
            self.n_branches += 1
            result = None
            for choice in (y[at] > 0.5, y[at] <= 0.5):
                z, o = zero.copy(), one.copy()
                if choice:
                    o[at] = True
                else:
                    z[at] = True
                child = self._lp_search(p, z, o, used, times, limit, depth + 1)
                if child is self._UNRESOLVED:
                    result = self._UNRESOLVED
                elif child is not None:
                    return child
            return result
        return self._UNRESOLVED

    def _decide(self, p, c):
        a, b = self._pairs[p]
        zero, one = _fix(self._d, a, b)
        if (zero & one).any() or _pack(c, zero, one, a, b, self._threshold) > self._threshold:
            self.n_packed += 1
            return None
        used = np.zeros(self._static.shape[0], bool)
        outcome = self._lp_search(
            p, zero.ravel()[self._flat], one.ravel()[self._flat], used, [self._t], self.n_lp + 36, 0
        )
        if outcome is self._UNRESOLVED and self.fallback:
            self.n_fallback += 1
            return self._find_witness(p)
        return outcome

    def update(self, log_wealth: np.ndarray) -> np.ndarray:
        mat = _capped_wealth(_check(log_wealth, self.n_models), self.alpha)
        e = mat.ravel()[self._flat]
        if not np.all((e >= 0) & (e <= 2 * self._n * self._c)):
            raise ValueError("nonfinite wealth or invalid cap")
        self._t += 1
        if self._t >= self._hist.shape[0]:
            self._hist = np.vstack([self._hist, np.empty_like(self._hist)])
            self._upper = np.vstack([self._upper, np.empty_like(self._upper)])
        self._hist[self._t] = e
        np.maximum(self._peaks, mat, out=self._peaks)
        c = self._minorant(mat, self._q)
        np.fill_diagonal(c, 0)
        upper = self._upper[self._t]
        upper[:] = c.ravel()[self._flat] + 2
        if len(self._witnesses):
            self._witnesses = self._witnesses[self._witnesses @ upper < -self._threshold]
        self.uncertain.fill(False)
        todo = ~(self._d.ravel()[self._flat] | self._witnesses.any(axis=0))
        if not todo.any():
            return self.dominance()
        self._filter(c)
        todo &= ~self._d.ravel()[self._flat]
        if not todo.any():
            return self.dominance()
        self._guess(todo)
        added = False
        for i in np.flatnonzero(todo):
            if not todo[i]:
                continue
            witness = self._decide(int(i), c)
            if witness is None:
                a, b = self._pairs[i]
                self._d[a, b] = True
                added = True
            elif witness is not self._UNRESOLVED:
                self._witnesses = np.vstack([self._witnesses, witness])
                todo &= ~witness
        if added:
            self._d = transitive_closure(self._d)
            if np.diag(self._d).any():
                self._d = ~self._eye
        todo &= ~self._d.ravel()[self._flat]
        self.uncertain.ravel()[self._flat] = todo
        self.n_unresolved += int(todo.sum())
        return self.dominance()
