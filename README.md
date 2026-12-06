# MH6832 Assignment 1 — Portfolio optimization in a binomial market

The three annotated Jupyter notebooks use the same ten-stock market, five dollar-allocation portfolios, and whole-dollar wealth grid from 40 through 65. Initial wealth is 52, and the upper exit is 66. Utilities and exit decisions use pre-projection wealth. A continuing budget is rounded down to the nearest grid point. Every notebook checks that the transition probabilities over trading states and both terminal outcomes sum to one for each feasible portfolio.

## Setup

Open a terminal in the directory containing this README and the three notebooks. Use Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.2 matplotlib==3.9.0 IPython==8.22.2 nbformat==5.9.2
```

On Windows PowerShell, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two lines, then run the same install command.

Run the command for the selected task below from this directory with the environment active. Each starts a fresh IPython process, executes every code cell, and writes the report's figure and data files to `results/`. No prior task run or Jupyter server is needed. Open the named PDF in `results/` to verify the report figure.

To work interactively, install `jupyterlab==4.1.4` and `ipykernel==6.29.3` with pip in the same environment, launch `jupyter lab`, open the notebook, and select **Kernel → Restart Kernel and Run All Cells**. Jupyter displays the figures and tables inline.

## Task 1 — Value iteration

```sh
python -m IPython --quick --no-banner -c "%run task1_value_iteration.ipynb"
```

The notebook enumerates all 1,024 joint weekly outcomes, builds the expected rewards and transitions, and runs synchronous Bellman sweeps from zero with stopping tolerance `1e-11`.

- Figure 1 is `results/value_iteration.pdf`. Its source data, including sweep 0, are in `results/value_iteration.csv`.
- Expect **353 sweeps**, value **15.0218290265** at initial wealth, and greedy portfolio **A**. The notebook also verifies the wealth projection at both thresholds and the two-week upper-exit path under D.
- A fresh Bellman update gives a residual of about `9.008e-12`. Dividing by `1 − γ` bounds the value error at every wealth level by about `1.802e-10`.

## Task 2 — Policy iteration

```sh
python -m IPython --quick --no-banner -c "%run task2_policy_iteration.ipynb"
```

The notebook starts with all-A, solves the linear system for each fixed policy, and improves the policy while keeping the incumbent in ties. It checks the evaluation residual against `1e-12`, verifies that no state value decreases across rounds, and checks the final policy against the Bellman optimality equation. A fresh value-iteration run checks the full value vector to `1e-8`.

- Figure 2 is `results/policy_iteration.pdf`. Its four rounds are in `results/policy_iteration.csv`.
- Table 1 is `results/table1.csv`.
- Expect benchmark **15.0218290266** at initial wealth. The largest value difference from Task 1 is about `1.235e-10`, and both methods select the same portfolios. The smallest advantage over a runner-up at any wealth is about `5.092e-4`, at 46.

## Task 3 — First-visit Monte Carlo control

```sh
python -m IPython --quick --no-banner -c "%run task3_monte_carlo.ipynb"
```

The notebook trains three policies for 50,000 episodes each. Each run starts with zero action-value estimates and breaks ties by portfolio letter. Exploring starts sample uniformly over feasible state–action pairs. The two fixed-rate policies start at initial wealth and use their own exploration rates from the first action. Training saves frozen policies at 500, 2,000, 10,000, and 50,000 episodes. The exact transition and reward expectations are used to compute the Task 2 benchmark and evaluate these snapshots. A hand-worked episode checks the first-visit update, repeated-pair handling, and tie rule.

- Figure 3 is `results/exploration_sensitivity.pdf`. The underlying data, including the greedy portfolios at initial wealth, are in `results/exploration_sensitivity.csv`.
- Table 2 is `results/table2.csv`, based on 20,000 fresh episodes per tested policy.
- `results/gap_decomposition.csv` compares the learned policy with the exact optimum attainable at its own exploration rate. At 50,000 episodes the fixed exploration cost and remaining learning gap are **1.23847953 / 0.22691728** for ε = 0.05 and **4.53910213 / 0.00000000** for ε = 0.25. The second policy attains its constrained optimum at the reported precision. The 0.05 run and its constrained benchmark both select A at initial wealth, but their greedy choices differ at six other wealth levels.
- `results/exit_validation.csv` records exact absorption probabilities and mean duration, plus Monte Carlo standard errors for the observed lower-exit fraction and mean duration. Table 2 reports the fresh simulations.
- Training seeds are **683201**, **683202**, and **683203** for exploring starts, ε = 0.05, and ε = 0.25. Fresh test seeds are **683211** and **683212** for exploring starts and ε = 0.25. Each seed supplies separate PCG64 streams for stock returns and policy decisions. The all-A and uniform pilots use seeds **2160** and **2161** with 2,000 episodes each.
- Expect final gaps of **0.00145241**, **1.46539681**, and **4.53910213**, in that order. Table 2 should show **0.00290 / 0.99710 / 76.36695** for exploring starts and **0.01130 / 0.98870 / 27.29880** for ε = 0.25, ordered as lower exit fraction, upper exit fraction, and mean weeks.
