"""A tiny deterministic RNG.

The point of writing our own instead of using `random` or `numpy.random`: the web UI
runs a JavaScript port of the simulator, and `tools/crosscheck.py` asserts the two
produce identical numbers. That only works if both sides share a bit-exact generator.

mulberry32 is the usual choice for this because the JS version is four lines of
32-bit integer arithmetic, and the same arithmetic masked to 32 bits in Python
produces the same bits.
"""

from __future__ import annotations

import math

_M32 = 0xFFFFFFFF


class Rng:
    """mulberry32, plus the two derived distributions the simulator needs."""

    def __init__(self, seed: int) -> None:
        self._s = int(seed) & _M32
        self._spare: float | None = None

    def random(self) -> float:
        """Uniform in [0, 1)."""
        self._s = (self._s + 0x6D2B79F5) & _M32
        t = self._s
        t = (t ^ (t >> 15)) * (t | 1) & _M32
        t = (t + ((t ^ (t >> 7)) * (t | 61) & _M32)) & _M32 ^ t
        return ((t ^ (t >> 14)) & _M32) / 4294967296.0

    def normal(self) -> float:
        """Standard normal via Box-Muller, caching the second variate."""
        if self._spare is not None:
            z = self._spare
            self._spare = None
            return z
        # guard against log(0)
        u1 = self.random() or 1e-12
        u2 = self.random()
        r = math.sqrt(-2.0 * math.log(u1))
        self._spare = r * math.sin(2.0 * math.pi * u2)
        return r * math.cos(2.0 * math.pi * u2)

    def lognormal(self, mean: float, cv: float) -> float:
        """A positive duration with the given arithmetic mean and coefficient of variation.

        ASSUMPTION A1/A2: the sources publish single durations, never distributions.
        """
        if mean <= 0.0:
            return 0.0
        if cv <= 0.0:
            return mean
        sigma2 = math.log(1.0 + cv * cv)
        sigma = math.sqrt(sigma2)
        mu = math.log(mean) - 0.5 * sigma2
        return math.exp(mu + sigma * self.normal())

    def exponential(self, mean: float) -> float:
        if mean <= 0.0:
            return 0.0
        return -mean * math.log(self.random() or 1e-12)
