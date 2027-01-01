"""Temporal debouncing of discrete gesture labels."""

from __future__ import annotations


class Debouncer:
    """Only switch the stable label after the same raw label was seen ``n`` frames in a row."""

    def __init__(self, n: int, initial: str = "none") -> None:
        self.n = max(1, n)
        self.stable = initial
        self._candidate = initial
        self._count = 0

    def update(self, label: str) -> str:
        if label == self.stable:
            self._candidate, self._count = label, 0
            return self.stable
        if label == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = label, 1
        if self._count >= self.n:
            self.stable, self._count = label, 0
        return self.stable

    def reset(self, label: str = "none") -> None:
        self.stable = self._candidate = label
        self._count = 0
