# 0/1 Knapsack Blitz — Fastest Solver

[![make.fun bounty](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313) [![make.fun rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/buditiawarman999-ship-it/knapsack-blitz-entry/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313) [![make.fun reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/buditiawarman999-ship-it/knapsack-blitz-entry/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

A single Python 3.13 program (`main.py`, standard library only) that solves
a batch of 0/1 knapsack cases exactly. It reads the batch from
`/input/<id>.in` and writes one answer per case to `/output/<id>.out`.

Per case it filters unusable items (weight above the capacity, value 0),
keeps only the highest-value copies of each weight that can ever fit, and
then picks the cheapest exact method for the case's shape: a DP over
capacities, a DP over values with grouped bounded transitions, or meet in
the middle with a Pareto-pruned half. When every usable item fits, the
answer is their total value.

## Run it

```sh
mkdir -p in out && cp your-test.in in/ && MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3 main.py
```

## License

MIT — see `LICENSE`.
