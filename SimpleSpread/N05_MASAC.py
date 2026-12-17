# -*- coding: utf-8 -*-
"""N05. MA-SAC  ·  SimpleSpread   (단일 파일: 다른 모듈을 import하지 않음)

계보     : SAC  →  MA-SAC
바뀐 것   : 중앙 twin critic SAC, 에이전트별 온도
게임     : simple_spread_v4 {'N': 3, 'local_ratio': 0.5, 'max_cycles': 25}
실행     : python SimpleSpread/N05_MASAC.py --seed 10          (예산 --steps = 결합 환경 step 수 (episode = 25 step), 결과: runs/MASAC_SimpleSpread/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 반환 = episode 동안 모든 에이전트 보상의 합 (팀 반환).
           기준값이 없어 학습 곡선(처음 10% 대비 최종 평균)으로만 판정한다.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — MA-SAC   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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
"""

import argparse
import copy
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "MASAC_SimpleSpread"
ENV_ID = "simple_spread_v4"
ENV_KWARGS = {'N': 3, 'local_ratio': 0.5, 'max_cycles': 25}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=200000, continuous=True, lr_actor=0.001, lr_critic=0.001,
    batch_size=256, buffer_size=100000, warmup=2500, tau=0.01,
    expl_noise=0.1, train_every=2, hidden=64, gamma=0.95,
    lr_alpha=0.0003,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    """MPE2 simple_spread (PettingZoo parallel API): 에이전트 3, 25 step, 연속/이산 행동은 CFG["continuous"]."""
    from mpe2 import simple_spread_v4
    return simple_spread_v4.parallel_env(continuous_actions=CFG["continuous"], **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """MPE: 성공 개념 없음 (팀 반환만 본다)."""
    return False


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = None                      # MPE에는 기준값이 없다 (학습 곡선만 본다)
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# 다중 에이전트 환경 도구 (의사코드 밖): 결합 관측·보상·전역 상태
# ======================================================================
def reset_all(env, seed=None):
    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    ag = env.possible_agents
    return np.stack([obs[a] for a in ag]).astype(np.float32), np.asarray(env.state(), dtype=np.float32)


def step_all(env, acts):
    """acts: 에이전트 순서의 행동 목록 → (관측 (n, d), 보상 (n,), terminated, truncated, 전역 상태)."""
    ag = env.possible_agents
    o, r, te, tr, _ = env.step({a: acts[i] for i, a in enumerate(ag)})
    obs = np.stack([o[a] for a in ag]).astype(np.float32)
    rew = np.asarray([r[a] for a in ag], dtype=np.float32)
    return obs, rew, any(te[a] for a in ag), any(tr[a] for a in ag), np.asarray(env.state(), dtype=np.float32)


def mlp(i, o, hidden, out_act=None):
    layers = [nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, o)]
    return nn.Sequential(*layers, *([out_act] if out_act is not None else []))


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(warmup=300, train_every=8)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    o, s = reset_all(env, seed)
    n, od = o.shape
    ad = int(env.action_space(env.possible_agents[0]).shape[0])
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    # [PC] Input  : per agent i a decentralized actor on o_i and a centralized critic Q_i(o_1 … o_n, a_1 … a_n) ×2 (twin), temperature α_i, target networks
    H = cfg["hidden"]
    cin = n * od + n * ad
    actors = nn.ModuleList([mlp(od, 2 * ad, H) for _ in range(n)]).to(device)
    critics = nn.ModuleList([nn.ModuleList([mlp(cin, 1, H), mlp(cin, 1, H)]) for _ in range(n)]).to(device)
    log_alpha = torch.zeros(n, device=device, requires_grad=True)
    opt_alpha = optim.Adam([log_alpha], lr=cfg["lr_alpha"])
    target_ent = -float(ad)

    def pi(i, O, deterministic=False):
        """squashed Gaussian → [0, 1]: a = (tanh(u) + 1) / 2. 반환 (행동, log π)."""
        mu, ls = actors[i](O).chunk(2, -1)
        std = ls.clamp(-5, 2).exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        t = torch.tanh(u)
        logp = (torch.distributions.Normal(mu, std).log_prob(u) - torch.log(0.5 * (1 - t.pow(2)) + 1e-6)).sum(-1)
        return (t + 1) / 2, logp
    actors_t, critics_t = copy.deepcopy(actors), copy.deepcopy(critics)
    opt_a = [optim.Adam(actors[i].parameters(), lr=cfg["lr_actor"]) for i in range(n)]
    opt_c = [optim.Adam(critics[i].parameters(), lr=cfg["lr_critic"]) for i in range(n)]
    # [PC] Parameters : γ, soft-update τ, minibatch |B|, replay size, warm-up steps, exploration σ
    cap, B, gamma, tau = cfg["buffer_size"], cfg["batch_size"], cfg["gamma"], cfg["tau"]
    buf = {"o": np.zeros((cap, n, od), np.float32), "a": np.zeros((cap, n, ad), np.float32),
           "r": np.zeros((cap, n), np.float32), "o2": np.zeros((cap, n, od), np.float32), "d": np.zeros(cap, np.float32)}
    ptr = size = step = 0
    c_loss = a_loss = torch.zeros(())
    Q = lambda net, O, Aj: net(torch.cat([O.reshape(O.shape[0], -1), Aj.reshape(Aj.shape[0], -1)], -1)).squeeze(-1)

    def soft(t, m):
        with torch.no_grad():
            for pt, p in zip(t.parameters(), m.parameters()):
                pt.mul_(1 - tau).add_(tau * p)

    first = True
    # [PC] for episode = 1, … until the step budget is used do
    while step < total_steps:
        # [PC] Reset; observe o_i
        if not first:
            o, s = reset_all(env)
        first = False
        ep_ret = 0.0
        # [PC] for t = 1, 25 do
        while True:
            # [PC] a_i ~ π_i(· | o_i)  (squashed Gaussian mapped to [0, 1])   (uniform random during warm-up)
            if step < cfg["warmup"]:
                a = rng.random((n, ad)).astype(np.float32)
            else:
                with torch.no_grad():
                    Ot = T(o)
                    a = torch.stack([pi(i, Ot[i:i + 1])[0][0] for i in range(n)]).cpu().numpy()
            # [PC] Execute; observe r_i, o'_i, d (terminated only);  store in D
            o2, r, terminated, truncated, _ = step_all(env, list(a))
            for k, v in zip(("o", "a", "r", "o2", "d"), (o, a, r, o2, float(terminated))):
                buf[k][ptr] = v
            ptr, size, step = (ptr + 1) % cap, min(size + 1, cap), step + 1
            ep_ret += float(r.sum())
            o = o2
            if size >= cfg["warmup"] and step % cfg["train_every"] == 0:
                # [PC] for each agent i: sample a minibatch from D
                for i in range(n):
                    idx = rng.integers(0, size, B)
                    bo, ba, br, bo2, bd = T(buf["o"][idx]), T(buf["a"][idx]), T(buf["r"][idx, i]), T(buf["o2"][idx]), T(buf["d"][idx])
                    # [PC] ã_j ~ π_j(· | o'_j);  y_i = r_i + γ (min_k Q_{i,k}(s', ã) − α_i log π_i(ã_i | o'_i))
                    with torch.no_grad():
                        acts = [pi(j, bo2[:, j]) for j in range(n)]
                        a2 = torch.stack([x[0] for x in acts], 1)
                        q2 = torch.min(Q(critics_t[i][0], bo2, a2), Q(critics_t[i][1], bo2, a2))
                        y = br + gamma * (1 - bd) * (q2 - log_alpha[i].exp() * acts[i][1])
                    # [PC] Critic: minimize (y_i − Q_i(s, a))²
                    c_loss = sum(F.mse_loss(Q(c, bo, ba), y) for c in critics[i])
                    opt_c[i].zero_grad()
                    c_loss.backward()
                    opt_c[i].step()
                    # [PC] Actor: minimize α_i log π_i(a_i | o_i) − min_k Q_{i,k}(s, a_1 … a_i … a_n);  tune α_i toward the target entropy
                    ai = ba.clone()
                    act_i, logp_i = pi(i, bo[:, i])
                    ai[:, i] = act_i
                    a_loss = (log_alpha[i].exp().detach() * logp_i - torch.min(Q(critics[i][0], bo, ai), Q(critics[i][1], bo, ai))).mean()
                    opt_a[i].zero_grad()
                    a_loss.backward()
                    opt_a[i].step()
                    al_loss = -(log_alpha[i] * (logp_i.detach() + target_ent)).mean()
                    opt_alpha.zero_grad()
                    al_loss.backward()
                    opt_alpha.step()
                    # [PC] Soft-update the targets with τ
                    soft(critics_t[i], critics[i])
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, 25, False)
        if len(rec.returns) % 200 == 0:
            print(f"[ma] step={step} team_return={ep_ret:.2f} critic={float(c_loss.detach()):.4f} actor={float(a_loss.detach()):.4f}", flush=True)
    env.close()
    torch.save({"actors": actors.state_dict(), "critics": critics.state_dict()}, os.path.join(out_dir, "model.pt"))
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

