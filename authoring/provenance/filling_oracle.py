#!/usr/bin/env python3
"""Independent construction-based minimum-face-cost oracle.

This uses the canonical generated complex and its known unimodular face change
of basis. It does not use the reference solver's Smith reduction or its
transformation matrices.
"""
from fractions import Fraction
from math import isqrt


def oracle_fillings(case, private, orders):
    U = private['U2']
    r1 = private['r1']
    rel = private['rel']
    r2 = len(rel)
    n2 = len(U)
    ker = [[row[j] for row in U] for j in range(r2, n2)]

    def dot(x, y, costs):
        return sum(a * b * c for a, b, c in zip(x, y, costs))

    def best_fill(y0, costs):
        def vector(t):
            return [a + sum(ti * row[i] for ti, row in zip(t, ker)) for i, a in enumerate(y0)]

        def try_best(best, t):
            y = vector(t)
            e = dot(y, y, costs)
            if best is None or (e, y) < (best[0], best[1]):
                return e, y
            return best

        if not ker:
            return y0, dot(y0, y0, costs)
        if len(ker) == 1:
            u = ker[0]
            mu = Fraction(-dot(y0, u, costs), dot(u, u, costs))
            t = mu.numerator // mu.denominator
            win = None
            for i in [t, t + 1]:
                win = try_best(win, [i])
            return win[1], win[0]
        assert len(ker) == 2
        u, v = ker
        a, b, c = dot(u, u, costs), dot(u, v, costs), dot(v, v, costs)
        p, q = dot(u, y0, costs), dot(v, y0, costs)
        disc = a * c - b * b
        assert disc > 0
        center = Fraction(b * q - c * p, disc)
        ti = center.numerator // center.denominator
        win = None
        for i in [ti, ti + 1]:
            fj = Fraction(-q - b * i, c)
            j = fj.numerator // fj.denominator
            for jj in [j, j + 1]:
                win = try_best(win, [i, jj])
        # An exact real quadratic lower bound yields a certified finite search.
        minimum = Fraction(dot(y0, y0, costs)) - Fraction(c * p * p - 2 * b * p * q + a * q * q, disc)
        bound = (win[0] - minimum) * Fraction(c, disc)
        radius = isqrt((bound.numerator + bound.denominator - 1) // bound.denominator) + 2
        for i in range(ti - radius - 1, ti + radius + 3):
            if (Fraction(i) - center) ** 2 > bound:
                continue
            fj = Fraction(-q - b * i, c)
            j = fj.numerator // fj.denominator
            for jj in [j, j + 1]:
                win = try_best(win, [i, jj])
        return win[1], win[0]

    result = {}
    for metric in case['metrics']:
        entries = []
        for klass in case['cycle_classes']:
            name = klass['name']
            k = orders[name]
            if k == 'infinite':
                entries.append({'name':name, 'coefficients':None, 'energy':None})
                continue
            zcanon = private['canonical_cycles'][name]
            assert all(k * zcanon[i] == 0 for i in range(r1))
            assert all(k * zcanon[i] == 0 for i in range(r1 + r2, len(zcanon)))
            coords = [0] * n2
            for j, d in enumerate(rel):
                assert (k * zcanon[r1 + j]) % d == 0
                coords[j] = (k * zcanon[r1 + j]) // d
            y0 = [sum(U[i][j] * coords[j] for j in range(n2)) for i in range(n2)]
            y, e = best_fill(y0, metric['face_costs'])
            entries.append({'name':name, 'coefficients':y, 'energy':e})
        result[metric['name']] = entries
    return result
