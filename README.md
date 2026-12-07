# tiny_li_chao_tree

A Li Chao tree that stores linear functions and answers maximum queries at any point in a fixed interval.

```python
from tiny_li_chao_tree import LiChaoTree

tree = LiChaoTree(0.0, 10.0)
tree.add_line(1.0, 0.0)   # y = x
tree.add_line(-1.0, 10.0) # y = 10 - x

print(tree.query(0.0))   # 10.0
print(tree.query(5.0))   # 5.0
print(tree.query(10.0))  # 10.0
```

The only exported name is `LiChaoTree`.  Its constructor takes `x_min`, `x_max`, and an optional `samples` keyword (default 64).  `add_line(m, b)` inserts the line `y = m * x + b`.  `query(x)` returns the maximum value at `x` over all inserted lines, or `-inf` if no line has been inserted.

## Why this exists

A Li Chao tree is the standard structure for dynamic maximum-of-lines queries.  The usual implementation stores lines in a recursive segment tree over the real interval.  This library instead builds a flat array over a fixed number of discrete sample points.  The trade-off is accuracy versus simplicity: with `samples` points the answer is exact at those points and accurate between them to within the sampling error of the interval.  The default of 64 is enough for typical competitive-programming inputs; increase it when lines cross many times inside the domain.

## The awkward edge

Queries outside `[x_min, x_max]` are clamped to the nearest endpoint.  The tree has no information beyond the construction interval, and silently extrapolating a line would give a confident but meaningless answer.  If you need true extrapolation, evaluate the stored lines yourself outside the domain.  Also note that `query` returns `-inf` on an empty tree, matching the mathematical maximum of an empty set of real values.

## Performance

The window keeps a bounded buffer, so `push` is constant time and memory does not
grow with the length of the stream. `peak` and `trough` are linear in the window
size, which is the trade that keeps `push` cheap.

