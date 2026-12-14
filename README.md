# CliffWalking: SARSA vs Q-learning

Two tabular RL agents, written from scratch with NumPy and Gymnasium, trained on the CliffWalking environment. Same environment, same hyperparameters, and the only difference is the update rule. That one small change is enough to make the two agents pick different paths.

---

## The environment

`CliffWalking-v1` is a 4×12 grid. The agent starts at the bottom left, the goal is at the bottom right, and the cells in between are a cliff.

```
.  .  .  .  .  .  .  .  .  .  .  .
.  .  .  .  .  .  .  .  .  .  .  .
.  .  .  .  .  .  .  .  .  .  .  .
S  C  C  C  C  C  C  C  C  C  C  G
```

| Thing | Value |
|---|---|
| States | 48 (start = 36, goal = 47) |
| Actions | 4 (0 up, 1 right, 2 down, 3 left) |
| Step reward | -1 |
| Falling off the cliff | -100 and back to start |
| Shortest path | 13 steps (total reward -13) |

---

## The two algorithms

Both keep a Q-table of shape `(48, 4)` and pick actions with epsilon-greedy: explore with probability ε, otherwise take the best known action.

**Q-learning**

```
Q(s,a) ← Q(s,a) + α [ r + γ · max Q(s',·) − Q(s,a) ]
```

**SARSA**

```
Q(s,a) ← Q(s,a) + α [ r + γ · Q(s',a') − Q(s,a) ]
```

The only difference is the bootstrap term. Q-learning looks at the *best* next action. SARSA looks at the action it *actually takes* next, random exploration included.

My one-line way to remember it: **Q-learning learns what it would do. SARSA learns what it actually does.**

SARSA is named after the five things its update needs: **S**tate, **A**ction, **R**eward, next **S**tate, next **A**ction.

| Term | Meaning here |
|---|---|
| Off-policy | Q-learning: learns the greedy policy while behaving epsilon-greedily |
| On-policy | SARSA: learns the value of the policy it is really following |
| TD target | `r + γ · (next value)`, the thing Q(s,a) is nudged toward |
| α (alpha) | Learning rate, how far each update moves Q |
| γ (gamma) | Discount factor, how much future reward counts |
| ε (epsilon) | Chance of taking a random action |

**Hyperparameters (same for both):** γ = 0.99, α = 0.5, ε = 0.1, 500 episodes, Q-table starts at zeros.

---

## Results

After training, I ran each agent once with pure greedy actions (`argmax` over Q, no exploration).

| | Q-learning | SARSA |
|---|---|---|
| Greedy run: total reward | -13 | -17 |
| Greedy run: steps | 13 | 17 |
| Avg reward, last 100 training episodes | -52.7 | -22.0 |
| Avg episode length, last 100 episodes | 17.1 | 20.0 |

Both agents had messy early episodes while the Q-table was still empty. Episode 2 was the worst for each: Q-learning scored -2668 over 688 steps and SARSA scored -2106 over 522 steps, mostly from stumbling off the cliff over and over.

---

## What I noticed

Q-learning found the optimal route, the 13-step path that runs right along the cliff edge. But it paid for that during training. With ε = 0.1, a random step next to the cliff can send it over, so its average reward while training was worse than SARSA's.

SARSA's update includes those random steps, so it learned that being next to the cliff is risky. It settled on a longer path further from the edge (17 steps), which costs a little in the greedy run but falls off far less often.

This is the textbook comparison between the two algorithms, and it was satisfying to see it come out of my own code.

---

## Repo contents

```
├── Q_Learning.ipynb
├── SARSA.ipynb
└── README.md
```

## Running it

```bash
pip install "gymnasium[toy-text]" numpy jupyter
jupyter notebook
```

A couple of things to know:
- Every 50th episode is rendered with `render_mode="human"`, which opens a pygame window. Set `render = False` in the training loop if you don't want that.
- I didn't set a random seed, so your numbers will differ a bit from the table above.


- Try Expected SARSA and Double Q-learning
- Move to FrozenLake or Taxi
