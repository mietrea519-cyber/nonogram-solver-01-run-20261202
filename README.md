# Nonogram Solver

A fast, exact nonogram solver for the [make.fun bounty](https://make.fun/c/nonogram-solver-01-run-20261202).

![Bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/mietrea519-cyber/nonogram-solver-01-run-20261202/rank.svg)
![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/mietrea519-cyber/nonogram-solver-01-run-20261202/reward.svg)

## How it works

`main.ts` (Node 22, no dependencies) answers all 10 instances of a set in
one run: it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` for each.

The solver combines:

- **Exact line solving** — for every row and column, a forward/backward
  placement DP computes which cells are forced in every placement consistent
  with the known cells, iterated to a fixed point over the whole grid.
- **Placement-count branching** — when propagation stalls, the solver counts
  (DP, capped) the consistent placements of every line and branches on the
  most constrained one, trying each of its placements in turn.
- **Deterministic work budget** — the search is bounded by a count of line
  solves (never the wall clock), split across instances by size, so two runs
  on the same set write byte-identical outputs.

On the practice set it solves 5 of 10 instances (score 500,000) with the
slowest execution at 18.4 s of the 60 s wall budget.

## Run it

```sh
node main.ts
```

`MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` override `/input` and `/output`
for local runs.
