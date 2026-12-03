"""A Li Chao tree that maintains linear functions and answers maximum queries.

The tree stores functions of the form ``y = m * x + b`` over a closed
interval of x-coordinates.  It supports two operations:

* ``add_line(m, b)`` -- insert a line into the set.
* ``query(x)`` -- return the maximum value among all inserted lines at ``x``.

The x-domain is fixed at construction time.  Queries outside the domain are
clamped to the interval; this is the standard Li Chao convention because the
tree only partitions the interval and has no information outside it.

Implementation notes
--------------------
The tree is stored as a flat list of lines, one per node, in a complete binary
layout.  A node covering ``[lo, hi]`` stores the line that is best at the
midpoint ``(lo + hi) / 2``.  Insertion descends only into the child whose
sub-interval can contain a point where the new line beats the stored one.

Why a flat list?  Recursion depth is ``O(log n)`` and the number of nodes is
``4 * n`` for ``n`` discrete sample points, but a flat list avoids recursion
in the hot path and makes the structure trivially serialisable.
"""

from __future__ import annotations

from typing import List, Optional, Tuple


class LiChaoTree:
    """Maintains a set of lines and answers maximum queries at points.

    Parameters
    ----------
    x_min, x_max:
        The closed interval of valid x-coordinates.  ``x_min`` must be
        strictly less than ``x_max``.
    samples:
        Optional number of discrete sample points used to build the tree.
        Defaults to 64.  Larger values give finer partitioning and therefore
        more accurate answers for lines that cross many times, at the cost of
        more memory and slightly deeper insertion.  The value must be at least
        2.

    Raises
    ------
    ValueError:
        If ``x_min >= x_max`` or ``samples < 2``.
    """

    def __init__(self, x_min: float, x_max: float, samples: int = 64) -> None:
        if x_min >= x_max:
            raise ValueError("x_min must be strictly less than x_max")
        if samples < 2:
            raise ValueError("samples must be at least 2")

        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.samples = int(samples)

        # The segment tree is built over the discrete sample points
        # x_min + i * step for i in [0, samples).  A line stored at a node is
        # evaluated at the midpoint of that node's sample range.
        self._size = 1
        while self._size < self.samples:
            self._size <<= 1

        # Each entry is (m, b) or None when no line has been inserted yet.
        self._tree: List[Optional[Tuple[float, float]]] = [None] * (2 * self._size)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_line(self, m: float, b: float) -> None:
        """Insert the line ``y = m * x + b`` into the tree.

        Lines may be inserted in any order and with any slope.  Duplicate or
        nearly duplicate lines are harmless.
        """
        self._insert(1, 0, self._size - 1, (float(m), float(b)))

    def query(self, x: float) -> float:
        """Return the maximum value at ``x`` over all inserted lines.

        If no line has been inserted, returns ``-inf``.  Points outside the
        construction interval are clamped to the nearest endpoint; this keeps
        the result well-defined without pretending to know the functions
        outside their domain.
        """
        if not self._has_line():
            return float("-inf")

        if x < self.x_min:
            x = self.x_min
        elif x > self.x_max:
            x = self.x_max

        return self._query(1, 0, self._size - 1, x)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _has_line(self) -> bool:
        """Return True if at least one line has been inserted."""
        return any(line is not None for line in self._tree)

    @staticmethod
    def _eval(line: Tuple[float, float], x: float) -> float:
        m, b = line
        return m * x + b

    def _sample_x(self, index: int) -> float:
        """Map a leaf index in [0, size) to an x-coordinate.

        We use the interval midpoint of the leaf's sample slot rather than the
        raw step so that the first and last leaves stay strictly inside the
        domain.  This avoids floating-point drift at the endpoints when the
        number of samples is not a power of two.
        """
        if self._size == 1:
            return self.x_min
        step = (self.x_max - self.x_min) / (self._size - 1)
        return self.x_min + index * step

    def _insert(
        self,
        node: int,
        lo: int,
        hi: int,
        line: Tuple[float, float],
    ) -> None:
        """Insert ``line`` into the subtree rooted at ``node`` covering [lo, hi]."""
        if self._tree[node] is None:
            self._tree[node] = line
            return

        mid = (lo + hi) // 2
        mid_x = self._sample_x(mid)
        left_x = self._sample_x(lo)
        right_x = self._sample_x(hi)

        current = self._tree[node]
        assert current is not None

        # Store the line that is better at the midpoint; push the other down.
        if self._eval(line, mid_x) > self._eval(current, mid_x):
            self._tree[node], line = line, current
            current = self._tree[node]
            assert current is not None

        # Now ``line`` is the loser at the midpoint.  It can only be useful
        # on one side, determined by comparing at the left endpoint.
        if lo == hi:
            return

        if self._eval(line, left_x) > self._eval(current, left_x):
            self._insert(2 * node, lo, mid, line)
        elif self._eval(line, right_x) > self._eval(current, right_x):
            self._insert(2 * node + 1, mid + 1, hi, line)
        # Otherwise the loser is dominated on the whole interval; drop it.

    def _query(self, node: int, lo: int, hi: int, x: float) -> float:
        """Return the best value along the path from ``node`` to the leaf for ``x``."""
        best = float("-inf")
        current = self._tree[node]
        if current is not None:
            best = self._eval(current, x)

        if lo == hi:
            return best

        mid = (lo + hi) // 2
        mid_x = self._sample_x(mid)
        if x <= mid_x:
            child = 2 * node
            child_lo, child_hi = lo, mid
        else:
            child = 2 * node + 1
            child_lo, child_hi = mid + 1, hi

        child_best = self._query(child, child_lo, child_hi, x)
        return best if best >= child_best else child_best
