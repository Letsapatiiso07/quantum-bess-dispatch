# Quantum Battery Dispatch

When should a grid battery charge, and when should it sell, to earn the most
from Great Britain's power prices? This project writes that question as a
problem for a quantum computer and solves it with QAOA, the quantum
approximate optimisation algorithm. QAOA runs on an ideal simulator for every
day of 2025 and on a noisy model of a real IBM chip. An exact classical
method checks every answer.

**The short answer:** QAOA works on this problem, and deeper circuits work
better. At depth 10, one measurement gives the best schedule 42% of the time,
against 1 in 2,048 for a random guess. But an exact classical method solves
all 363 days in 17 milliseconds. At the sizes today's quantum computers can
run, this problem gives a quantum computer no advantage. What the project
shows is how to set such a problem up, and how to test a quantum method
against fair baselines.

**How I built this:** I built this with Claude, Anthropic's AI assistant,
as a learning project. Claude wrote the first version of the code, tests and
this README. Every number below comes from running that code.

![One day's prices and best schedule, and the schedules QAOA measures most often](results/fig_example_day.png)

*Left: prices on 3 November 2025 and the best schedule, which charges twice
and sells twice. Right: the 12 schedules QAOA at depth 10 measures most
often. The best one (green) comes up 41% of the time.*

## The problem

- **The battery:** 50 MW with two hours of storage. The day has 12 two-hour
  blocks. In each block the battery charges at full power, sells at full
  power or waits.
- **Energy and costs:** a full charge buys 100 MWh. Selling returns 88 MWh
  (88% round trip). Each MWh sold costs £10 of wear, an assumed figure.
- **Each day stands alone:** the battery starts and ends each day empty.
- **Prices:** Elexon's Market Index Data from the APX provider: the average
  price of short-term power trades in each half hour, in £/MWh. Each block
  uses the average of its four half hours.
- **Training and test years:** 2024 trains the QAOA angles and 2025 tests
  them. I left out clock-change days, and one 2024 day with a missing half
  hour, which leaves 363 days in each year. In 2025, 11 half hours with
  no trades get prices filled in from their neighbours.
- **Perfect foresight:** each schedule uses that day's prices, known in
  advance, so its revenue is the most the battery could have earned.

## The encoding: 11 qubits and no penalty terms

One block of charging fills the battery, so after each block it's either
empty or full. One qubit per block boundary records that state, which gives
11 qubits for 12 blocks, since the day starts and ends empty. The action in
each block follows from its two neighbours: empty to full means charge, full
to empty means sell.

Every one of the 2,048 bit strings is then a valid schedule, so the cost
needs no penalty terms. Each qubit also interacts only with its neighbours.
That chain fits IBM's chips with no extra SWAP gates: a circuit of depth p
uses 20p two-qubit gates.

The obvious encoding uses two qubits per block, one for charging and one for
selling. That needs 24 qubits, and only 2,048 of its 16.8 million bit strings
are valid schedules. Penalty terms must push the rest away. Result 3 compares
the two encodings.

## How QAOA runs here

- **The circuit:** QAOA starts with every schedule equally likely, then
  applies p layers. Each layer turns the cost into phases, then mixes the
  qubits with X rotations. Two angles per layer, γ and β, set how much.
- **One set of angles for every day:** the code scales the cost by its
  spread over all bit strings, which needs no knowledge of the answer. So one set of
  angles can serve every day.
- **Training:** training runs once, on 60 random days of 2024, by gradient
  descent on the average cost. Depth 1 starts from a grid search.
  Each deeper level starts from the level before, stretched by interpolation
  (the INTERP method of Zhou et al., 2020). Training took 4 minutes.
- **Testing:** the same angles then run unchanged on every day of 2025, with
  no tuning per day.
- **The simulator:** a fast numpy simulator does the runs. Tests check it
  against Qiskit's own simulator, and they agree to machine precision.

## Results

### 1. Every day of 2025, ideal simulator

352 days. On the other 11 days, no trade makes money.

| Depth p | Chance one measurement is the best schedule | Revenue of one measured schedule, % of best | Best schedule found within 10 measurements |
|---|---|---|---|
| 0 (random guess) | 0.05% | −126% | 0.5% |
| 1 | 2.6% | 12% | 23% |
| 2 | 7.9% | 50% | 50% |
| 4 | 18% | 76% | 76% |
| 6 | 28% | 85% | 87% |
| 8 | 35% | 90% | 92% |
| 10 | 42% | 92% | 94% |

- **Revenue share:** the revenue column adds up expected revenue over all
  days and divides by the total best revenue, so days with low profits
  don't swing it.
- **A random schedule loses money.** It pays the 12% efficiency loss and the
  wear cost on trades at random times.
- **The angles transfer.** Angles trained on 2024 work on 2025 with no
  retuning.

![QAOA by depth: chance of the best schedule and share of the best revenue](results/fig_depth.png)

### 2. A noisy model of a real IBM chip

Qiskit's `FakeFez` copies the noise figures of IBM's 156-qubit Heron chip,
Fez: a median two-qubit gate error of 0.4% and readout error of 0.8%. The
test used one day in every 18 from 2025 (21 days), with 4,000 shots each, simulated
exactly with the density-matrix method.

| Depth p | Two-qubit gates | Chance of best, ideal | Chance of best, noisy | Revenue share, ideal | Revenue share, noisy |
|---|---|---|---|---|---|
| 1 | 20 | 2.3% | 2.1% | 33% | 30% |
| 2 | 40 | 7.9% | 6.8% | 61% | 55% |
| 3 | 60 | 13% | 10% | 76% | 66% |
| 4 | 80 | 18% | 13% | 82% | 70% |
| 6 | 120 | 26% | 17% | 89% | 71% |
| 8 | 160 | 33% | 19% | 92% | 70% |

- **Noise grows with depth.** The chance of the best schedule still rises up
  to depth 8. But the revenue share stops rising after depth 4 to 6, at
  about 70%, because noise spreads the other measurements over poor
  schedules.
- **Still far better than guessing:** at depth 8, a noisy measurement is the
  best schedule 19% of the time, about 400 times the random rate.
- **A model, not the device:** `FakeFez` holds one calibration snapshot of the
  chip. `run_ibm.py` runs the same circuit on real IBM hardware with your own
  free IBM Quantum account. I haven't run it on real hardware.

### 3. Two encodings of the same problem

This test uses a shorter window, 08:00 to midnight: eight two-hour blocks.
That keeps the two-bits-per-block encoding at 16 qubits, small enough to
simulate quickly. Training used 16 days of 2024, and testing used one day
in six of 2025: 46 days with a profitable trade.

| Encoding | Qubits | Valid bit strings | Chance a measurement is valid, depth 5 | Chance of best, depth 5 |
|---|---|---|---|---|
| State of charge (this project's) | 7 | all 128 | 100% | 52% |
| Charge and sell bits, small penalty | 16 | 128 of 65,536 | 1.3% | 0.009% |
| Charge and sell bits, safe penalty | 16 | 128 of 65,536 | 1.2% | 0.008% |

- **Most bit strings break the rules.** With two bits per block, 99.8% of
  bit strings aren't valid schedules, and QAOA spends nearly all its
  measurements on them. At depth 5, the state-of-charge encoding finds the best
  schedule more than 5,000 times as often.
- **Both penalties were exact.** The safe penalty, the sum of every block's
  value, is exact by construction: any invalid string costs more than the
  best schedule. The small penalty, the largest single block's value, also
  passed that check on all 46 test days, but it made little difference.
- **Other fixes exist.** Mixers that never leave the valid schedules
  (Hadfield et al., 2019) would avoid the problem, at the price of more
  gates. Here, choosing the encoding solved it at no cost.

### 4. Longer windows need more qubits

Windows of 6 to 24 two-hour blocks (12 hours to two days) need 5 to 23
qubits. These runs reuse the angles trained on one-day, 11-qubit problems.

| Qubits | Windows | Chance of best, depth 4 | Chance of best, depth 10 | Random guess |
|---|---|---|---|---|
| 5 | 10 | 54% | 70% | 3.1% |
| 7 | 15 | 38% | 59% | 0.78% |
| 11 | 18 | 14% | 35% | 0.049% |
| 15 | 20 | 6.6% | 24% | 0.0031% |
| 19 | 20 | 3.4% | 16% | 0.00019% |
| 23 | 8 | 1.6% | 11% | 1 in 8.4 million |

- **QAOA falls more slowly than guessing.** Its chance of the best schedule
  drops as qubits grow, but far more slowly than random guessing's.
- **The angles transfer across sizes,** so 23 qubits needed no retraining.
- **Simulation gets expensive.** At 23 qubits and depth 10, simulating one
  window took 48 seconds on this computer. The classical method still takes
  under a millisecond.
- **Window counts:** some short windows have no profitable trade, so the
  table leaves them out.

![Chance of the best schedule against qubits](results/fig_scaling.png)

### 5. Classical methods

| Method | Result | Time |
|---|---|---|
| Dynamic programming | the exact best schedule, every day | 0.05 ms a day, 17 ms for the year |
| MILP (HiGHS solver) | the same answer on all 363 days | 15 ms a day |
| Simulated annealing | the best schedule in 99.7% of runs | 0.1 ms a run |

These runs also show what the simple battery model gives up, and what
perfect foresight hides:

- **Two-hour blocks keep 87% of the value.** The best 2025 total with
  two-hour blocks is £1.44 million. A half-hourly schedule with any power
  level up to 50 MW, solved as a linear program, earns £1.66 million.
- **One day is 7% of the year.** On 8 January 2025, prices reached
  £1,353/MWh, and the best schedule earned £102,054.
- **The forecast matters more than the solver.** Scheduling each day on
  yesterday's prices keeps 47% of the perfect-foresight revenue, and loses
  money on 92 of 360 days.
- **Cycles:** the best schedule makes one cycle on 246 days, two on 106 days
  and none on 11 days.

## What this shows

- **No quantum advantage here.** The battery problem is a chain, and dynamic
  programming solves chains exactly, in time that grows in step with their
  length. A quantum method could only help on problems that classical
  methods find hard, and this isn't one.
- **The encoding mattered most.** Choosing qubits so that every bit string is
  a valid schedule cut the qubit count by more than half and removed the
  penalty terms.
- **Angles transfer,** across days and across problem sizes, so training
  happens once.
- **Noise sets the useful depth.** On the model of today's chip, revenue
  stops improving after depth 4 to 6.

## Limits

- **Perfect foresight.** Each day's schedule uses that day's prices, so all
  revenue figures are upper bounds.
- **A simple battery:** full power or nothing, one block fills it, each day
  starts and ends empty, and the wear cost is an assumption.
- **Simulated quantum hardware only.** Real-device results would differ from
  the noise model.
- **The price series** is the Market Index Price of short-term trades, not
  the day-ahead auction price.

## How to run it

Python 3.12. Times are for this computer, a 16-core Windows PC.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m qbess.data            # download 2024 and 2025 prices from Elexon (1 minute)
python run_qaoa.py              # score QAOA on 2025 (20 s; --retrain trains again, 4 minutes)
python run_classical.py         # classical methods (20 s)
python run_encoding.py soc      # encoding comparison (1 minute)
python run_encoding.py action_tight  # and action_safe: about 35 minutes each
python run_scaling.py           # longer windows (8 minutes)
python run_noise.py 1 2 3 4 6 8 # noisy chip model, one file per depth (12 minutes)
python run_noise.py --summary
python make_figures.py
pytest                          # 26 tests
```

`results/qaoa_angles.json` holds the trained angles, so later runs reuse
them.

## Files

| Path | What it does |
|---|---|
| `qbess/data.py` | downloads and cleans the Elexon prices |
| `qbess/model.py` | the battery, both encodings, and the cost as a QUBO and an Ising model |
| `qbess/classical.py` | dynamic programming, the MILP, the half-hourly LP and simulated annealing |
| `qbess/qaoa.py` | the numpy QAOA simulator, its adjoint gradients and training |
| `qbess/circuits.py` | the same QAOA as a Qiskit circuit |
| `run_*.py` | one script per experiment, writing to `results/` |
| `run_ibm.py` | optional run on real IBM hardware (or `--fake` for the chip model) |
| `tests/` | checks against brute force, the MILP, Qiskit and finite differences |

## References

- Farhi, E., Goldstone, J. and Gutmann, S. (2014). A Quantum Approximate
  Optimization Algorithm. arXiv:1411.4028.
- Hadfield, S. et al. (2019). From the Quantum Approximate Optimization
  Algorithm to a Quantum Alternating Operator Ansatz. *Algorithms* 12(2), 34.
  arXiv:1709.03489. Mixers that keep the search inside the valid states,
  another way to handle constraints.
- Zhou, L., Wang, S.-T., Choi, S., Pichler, H. and Lukin, M. D. (2020).
  Quantum Approximate Optimization Algorithm: Performance, Mechanism, and
  Implementation on Near-Term Devices. *Physical Review X* 10, 021067.
  arXiv:1812.01041. The INTERP warm start used here.
- Montanez-Barrera, J. A. et al. (2024). Unbalanced penalization: a new
  approach to encode inequality constraints of combinatorial problems for
  quantum optimization algorithms. *Quantum Science and Technology* 9(2).
  arXiv:2211.13914. Another way to handle constraints, not used here.

## Data and licence

- **Prices:** Elexon BMRS Market Index Data, from data.elexon.co.uk.
  Source: Elexon. The repository doesn't store the prices. `qbess/data.py`
  downloads them.
- **Code and results:** Copyright Tiiso Letsapa, all rights reserved. See
  [LICENSE](LICENSE).
