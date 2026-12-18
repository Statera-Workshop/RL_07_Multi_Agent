# WG-RL-07 Multi_Agent

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol30 Ch05 · Environments: SimpleSpread

Multi-agent value, policy and actor-critic methods.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| N01 | MA-A2C | F03 → per-agent A2C, centralized critic | [SimpleSpread](SimpleSpread/N01_MA_A2C.py) | Planned | N-01 | V30 05_05 |
| N02 | MA-DQN | E04 → per-agent DQN | [SimpleSpread](SimpleSpread/N02_MA_DQN.py) | Planned | N-02 | V30 05_04 |
| N03 | MADDPG | F09 → centralized critic + decentralized actors | [SimpleSpread](SimpleSpread/N03_MADDPG.py) | Planned | N-03 | V30 05_03 |
| N04 | MAPPO | F08 → centralized value + shared PPO | [SimpleSpread](SimpleSpread/N04_MAPPO.py) | Planned | N-04 | V30 05_05 |
| N05 | MA-SAC | F12 → centralized-critic SAC | [SimpleSpread](SimpleSpread/N05_MASAC.py) | Planned | N-05 | V30 05_03 |
| N06 | MA-TRPO | F07 → multi-agent trust region | [SimpleSpread](SimpleSpread/N06_MA_TRPO.py) | Planned | N-06 | V30 05_05 |
| N07 | MA-TD3 | F10 → MADDPG + twin critics, delayed updates | [SimpleSpread](SimpleSpread/N07_MATD3.py) | Planned | N-07 | V30 05_03 |
| N08 | MAACKTR | F03 → Kronecker-factored natural gradient | [SimpleSpread](SimpleSpread/N08_MAACKTR.py) | Planned | N-08 | V30 05_05 |
| N09 | Independent Q-Learning | E04 → independent Q per agent | [SimpleSpread](SimpleSpread/N09_Independent_Q_Learning.py) | Optional |  | V30 05_04 |
| N10 | VDN | N02 → team Q = sum of agent Qs | [SimpleSpread](SimpleSpread/N10_VDN.py) | Planned | N-10 | V30 05_04 |
| N11 | QMIX | N10 → monotonic mixing network | [SimpleSpread](SimpleSpread/N11_QMIX.py) | Planned | N-11 | V30 05_04 |

11 of 11 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| Independent_Q_Learning_SimpleSpread | 5 | 0/5 | - | -55.822 | - |
| MAACKTR_SimpleSpread | 5 | 0/5 | - | -49.598 | - |
| MADDPG_SimpleSpread | 5 | 0/5 | - | -54.070 | - |
| MAPPO_SimpleSpread | 5 | 0/5 | - | -54.311 | - |
| MASAC_SimpleSpread | 5 | 0/5 | - | -36.995 | - |
| MATD3_SimpleSpread | 5 | 0/5 | - | -37.534 | - |
| MA_A2C_SimpleSpread | 5 | 0/5 | - | -56.341 | - |
| MA_DQN_SimpleSpread | 5 | 0/5 | - | -52.709 | - |
| MA_TRPO_SimpleSpread | 5 | 0/5 | - | -53.378 | - |
| QMIX_SimpleSpread | 5 | 0/5 | - | -178.737 | - |
| VDN_SimpleSpread | 5 | 0/5 | - | -45.790 | - |

Source: results/summary.csv; curves: results/curves/

## Learning check (1 seed, about 25% of the full budget)

A quick check that each model learns at all; not a benchmark result. Full tuning (seeds 0-2) and report runs (seeds 10-14) are planned for 2027.

| Run | Seed | First 10% mean | Final mean | Verdict | Basis |
|---|---|---|---|---|---|
| Independent_Q_Learning_SimpleSpread | 1 | -75.795 | -59.997 | learns | gain +15.80 |
| MA_A2C_SimpleSpread | 1 | -81.6 | -66.866 | learns | gain +14.73 |
| MA_DQN_SimpleSpread | 1 | -75.125 | -56.571 | learns | gain +18.55 |
| MA_TRPO_SimpleSpread | 1 | -75.941 | -59.737 | learns | gain +16.20 |
| MAACKTR_SimpleSpread | 1 | -76.321 | -57.639 | learns | gain +18.68 |
| MADDPG_SimpleSpread | 1 | -83.944 | -58.065 | learns | gain +25.88 |
| MAPPO_SimpleSpread | 1 | -75.339 | -58.383 | learns | gain +16.96 |
| MASAC_SimpleSpread | 1 | -79.904 | -47.668 | learns | gain +32.24 |
| MATD3_SimpleSpread | 1 | -90.234 | -52.832 | learns | gain +37.40 |
| QMIX_SimpleSpread | 1 | -82.952 | -167.026 | needs tuning (2027) | gain -84.07 |
| VDN_SimpleSpread | 1 | -75.304 | -52.24 | learns | gain +23.06 |

10 of 11 runs learn. Source: results/learning_check.csv

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-07_Multi_Agent
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.
- Environment: MPE2 `simple_spread_v4` (3 agents, 25 steps per episode, time limit only, `local_ratio` 0.5). The return in `train.csv` is the team return (sum of all agents' rewards over the episode); `--steps` counts joint steps.
- There is no reward threshold, so the learning check compares the final average with the first 10% of the episodes.
- Discrete actions for the value-based and on-policy files (centralized critic on the global state for the on-policy ones), continuous actions in [0, 1] for MADDPG, MATD3 and MASAC (centralized critics on all observations and actions). MAACKTR uses K-FAC for the actor and Adam for the critic.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### N01 MA-A2C

Parent: F03 · Change: per-agent A2C, centralized critic

```text
Input  : shared actor π(a | o_i, id_i; θ) for all agents, centralized critic V(s; φ) on the global state   ◀
Parameters : rollout length N (joint steps), γ, GAE λ, entropy weight β, learning rates
for iteration = 1, … until the step budget is used do
    Run π for N joint steps; store o_i, a_i, log π, s, team reward r = mean_i r_i, d (terminated only)
    Â_t by GAE(λ) on V(s) with the team reward (same advantage for every agent);  V_target = Â + V
    Actor: one gradient step on −mean(log π(a_i | o_i, id_i) Â_i) − β H(π)   ◀
    Critic: minimize (V(s) − V_target)²
end for
```

### N02 MA-DQN

Parent: E04 · Change: per-agent DQN

```text
Input  : one shared Q-network Q(o_i, id_i, ·; θ) for all agents (agent id one-hot appended), target θ⁻
Parameters : ε schedule, γ, replay size, minibatch |B|, target update period C, step budget T
for episode = 1, … until the step budget is used do
    Reset; observe o_i for every agent and the global state s
    for t = 1, 25 do
        Each agent picks a_i ε-greedily from its Q-values
        Execute the joint action; observe r_i, o'_i, s', d (d = 1 only if terminated; time limit bootstraps)
        Store (o, a, r, o', s, s', d) in D
        Sample a minibatch of joint transitions from D
        y_i = r_i + γ max_a' Q(o'_i, id_i, a'; θ⁻)   (own reward per agent, one shared network)
        L = mean_i (y_i − Q(o_i, id_i, a_i; θ))²
        Gradient step; every C steps copy θ → θ⁻
    end for
end for
```

### N03 MADDPG

Parent: F09 · Change: centralized critic + decentralized actors

```text
Input  : per agent i a decentralized actor on o_i and a centralized critic Q_i(o_1 … o_n, a_1 … a_n), target networks   ◀
Parameters : γ, soft-update τ, minibatch |B|, replay size, warm-up steps, exploration σ
for episode = 1, … until the step budget is used do
    Reset; observe o_i
    for t = 1, 25 do
        a_i = clip(μ_i(o_i) + N(0, σ²), 0, 1)   (uniform random during warm-up)
        Execute; observe r_i, o'_i, d (terminated only);  store in D
        for each agent i: sample a minibatch from D
            y_i = r_i + γ Q_i(s', μ'_1(o'_1) … μ'_n(o'_n); φ_i⁻)   ◀
            Critic: minimize (y_i − Q_i(s, a))²
            Actor: maximize Q_i(s, a_1 … μ_i(o_i) … a_n) (other agents' actions from D)   ◀
            Soft-update the targets with τ
    end for
end for
```

### N04 MAPPO

Parent: F08 · Change: centralized value + shared PPO

```text
Input  : shared actor π(a | o_i, id_i; θ) for all agents, centralized critic V(s; φ) on the global state   ◀
Parameters : rollout length N (joint steps), γ, GAE λ, entropy weight β, clip ε, epochs K, minibatches
for iteration = 1, … until the step budget is used do
    Run π for N joint steps; store o_i, a_i, log π, s, team reward r = mean_i r_i, d (terminated only)
    Â_t by GAE(λ) on V(s) with the team reward (same advantage for every agent);  V_target = Â + V
    for epoch = 1, K and each minibatch: maximize mean min(ρ Â, clip(ρ, 1 ± ε) Â) + β H(π),  ρ = π / π_old   ◀
    Critic: minimize (V(s) − V_target)²
end for
```

### N05 MA-SAC

Parent: F12 · Change: centralized-critic SAC

```text
Input  : per agent i a decentralized actor on o_i and a centralized critic Q_i(o_1 … o_n, a_1 … a_n) ×2 (twin), temperature α_i, target networks   ◀
Parameters : γ, soft-update τ, minibatch |B|, replay size, warm-up steps, exploration σ
for episode = 1, … until the step budget is used do
    Reset; observe o_i
    for t = 1, 25 do
        a_i ~ π_i(· | o_i)  (squashed Gaussian mapped to [0, 1])   (uniform random during warm-up)
        Execute; observe r_i, o'_i, d (terminated only);  store in D
        for each agent i: sample a minibatch from D
            ã_j ~ π_j(· | o'_j);  y_i = r_i + γ (min_k Q_{i,k}(s', ã) − α_i log π_i(ã_i | o'_i))   ◀
            Critic: minimize (y_i − Q_i(s, a))²
            Actor: minimize α_i log π_i(a_i | o_i) − min_k Q_{i,k}(s, a_1 … a_i … a_n);  tune α_i toward the target entropy   ◀
            Soft-update the targets with τ
    end for
end for
```

### N06 MA-TRPO

Parent: F07 · Change: multi-agent trust region

```text
Input  : shared actor π(a | o_i, id_i; θ) for all agents, centralized critic V(s; φ) on the global state   ◀
Parameters : rollout length N (joint steps), γ, GAE λ, entropy weight β, KL bound δ, CG iterations
for iteration = 1, … until the step budget is used do
    Run π for N joint steps; store o_i, a_i, log π, s, team reward r = mean_i r_i, d (terminated only)
    Â_t by GAE(λ) on V(s) with the team reward (same advantage for every agent);  V_target = Â + V
    Natural-gradient step: solve F x = g by conjugate gradient (F = Fisher of π),   ◀
        step √(2δ / xᵀF x) x, backtracking line search until KL ≤ δ and the surrogate improves
    Critic: minimize (V(s) − V_target)²
end for
```

### N07 MA-TD3

Parent: F10 · Change: MADDPG + twin critics, delayed updates

```text
Input  : per agent i a decentralized actor on o_i and a centralized critic Q_i(o_1 … o_n, a_1 … a_n) ×2 (twin), target networks   ◀
Parameters : γ, soft-update τ, minibatch |B|, replay size, warm-up steps, exploration σ
for episode = 1, … until the step budget is used do
    Reset; observe o_i
    for t = 1, 25 do
        a_i = clip(μ_i(o_i) + N(0, σ²), 0, 1)   (uniform random during warm-up)
        Execute; observe r_i, o'_i, d (terminated only);  store in D
        for each agent i: sample a minibatch from D
            ã_j = clip(μ'_j(o'_j) + clip(ε, −c, c), 0, 1);  y_i = r_i + γ min_{k=1,2} Q_{i,k}(s', ã; φ_{i,k}⁻)   ◀
            Critic: minimize (y_i − Q_i(s, a))²
            every d steps: actor as in MADDPG with Q_{i,1}, then soft-update all targets   ◀
            Soft-update the targets with τ (on the actor steps)
    end for
end for
```

### N08 MAACKTR

Parent: F03 · Change: Kronecker-factored natural gradient

```text
Input  : shared actor π(a | o_i, id_i; θ) for all agents, centralized critic V(s; φ) on the global state   ◀
Parameters : rollout length N (joint steps), γ, GAE λ, entropy weight β, KL clip δ, damping, statistics decay
for iteration = 1, … until the step budget is used do
    Run π for N joint steps; store o_i, a_i, log π, s, team reward r = mean_i r_i, d (terminated only)
    Â_t by GAE(λ) on V(s) with the team reward (same advantage for every agent);  V_target = Â + V
    K-FAC step: for every linear layer W, Δ = G⁻¹ ∇_W L A⁻¹ with A = E[a aᵀ] (inputs), G = E[g gᵀ] (output gradients   ◀
        of log-likelihoods of sampled actions), running averages with damping; step size min(η, √(2 δ / Δᵀ F̂ Δ))
    Critic: minimize (V(s) − V_target)²  (Adam; the original also uses K-FAC for the critic)
end for
```

### N09 Independent Q-Learning

Parent: E04 · Change: independent Q per agent

```text
Input  : one Q-network Q_i(o_i, ·; θ_i) and target θ_i⁻ per agent i (no parameter sharing)   ◀
Parameters : ε schedule, γ, replay size, minibatch |B|, target update period C, step budget T
for episode = 1, … until the step budget is used do
    Reset; observe o_i for every agent and the global state s
    for t = 1, 25 do
        Each agent picks a_i ε-greedily from its Q-values
        Execute the joint action; observe r_i, o'_i, s', d (d = 1 only if terminated; time limit bootstraps)
        Store (o, a, r, o', s, s', d) in D
        Sample a minibatch of joint transitions from D
        y_i = r_i + γ max_a' Q_i(o'_i, a'; θ_i⁻)   (each agent its own reward, other agents are part of the environment)   ◀
        L_i = (y_i − Q_i(o_i, a_i; θ_i))²  for each agent   ◀
        Gradient step; every C steps copy θ → θ⁻
    end for
end for
```

### N10 VDN

Parent: N02 · Change: team Q = sum of agent Qs

```text
Input  : shared Q(o_i, id_i, ·; θ), target θ⁻;  team value Q_tot = Σ_i Q(o_i, id_i, a_i)   ◀
Parameters : ε schedule, γ, replay size, minibatch |B|, target update period C, step budget T
for episode = 1, … until the step budget is used do
    Reset; observe o_i for every agent and the global state s
    for t = 1, 25 do
        Each agent picks a_i ε-greedily from its Q-values
        Execute the joint action; observe r_i, o'_i, s', d (d = 1 only if terminated; time limit bootstraps)
        Store (o, a, r, o', s, s', d) in D
        Sample a minibatch of joint transitions from D
        y = r_team + γ Σ_i max_a' Q(o'_i, id_i, a'; θ⁻)   (r_team = mean of the agents' rewards)   ◀
        L = (y − Σ_i Q(o_i, id_i, a_i; θ))²   ◀
        Gradient step; every C steps copy θ → θ⁻
    end for
end for
```

### N11 QMIX

Parent: N10 · Change: monotonic mixing network

```text
Input  : shared Q(o_i, id_i, ·; θ), mixer f(Q_1 … Q_n; s) with hypernetworks of the global state s (weights ≥ 0), targets   ◀
Parameters : ε schedule, γ, replay size, minibatch |B|, target update period C, step budget T
for episode = 1, … until the step budget is used do
    Reset; observe o_i for every agent and the global state s
    for t = 1, 25 do
        Each agent picks a_i ε-greedily from its Q-values
        Execute the joint action; observe r_i, o'_i, s', d (d = 1 only if terminated; time limit bootstraps)
        Store (o, a, r, o', s, s', d) in D
        Sample a minibatch of joint transitions from D
        y = r_team + γ f(max_a' Q(o'_1, a'; θ⁻) …; s'; target mixer)   ◀
        L = (y − f(Q(o_1, a_1) …; s))²   (gradient into θ and the mixer)   ◀
        Gradient step; every C steps copy θ → θ⁻
    end for
end for
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
