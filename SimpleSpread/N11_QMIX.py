# -*- coding: utf-8 -*-
"""N11. QMIX  ·  SimpleSpread   (단일 파일: 다른 모듈을 import하지 않음)

계보     : VDN  →  QMIX
바뀐 것   : 전역 상태 hypernetwork의 단조 혼합
게임     : simple_spread_v4 {'N': 3, 'local_ratio': 0.5, 'max_cycles': 25}
실행     : python SimpleSpread/N11_QMIX.py --seed 10          (예산 --steps = 결합 환경 step 수 (episode = 25 step), 결과: runs/QMIX_SimpleSpread/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 반환 = episode 동안 모든 에이전트 보상의 합 (팀 반환).
           기준값이 없어 학습 곡선(처음 10% 대비 최종 평균)으로만 판정한다.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — QMIX   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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


NAME = "QMIX_SimpleSpread"
ENV_ID = "simple_spread_v4"
ENV_KWARGS = {'N': 3, 'local_ratio': 0.5, 'max_cycles': 25}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=200000, continuous=False, lr=0.0005, batch_size=64,
    buffer_size=50000, warmup=1000, eps_end=0.05, eps_decay=20000,
    target_update=200, mix_embed=32, hidden=64, gamma=0.95,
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


class Mixer(nn.Module):
    """QMIX: hypernetwork가 전역 상태 s로 혼합 가중치를 만든다 (가중치 ≥ 0 → 단조)."""

    def __init__(self, n, state_dim, embed):
        super().__init__()
        self.n, self.e = n, embed
        self.w1, self.b1 = nn.Linear(state_dim, n * embed), nn.Linear(state_dim, embed)
        self.w2 = nn.Linear(state_dim, embed)
        self.b2 = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, q, s):
        w1 = torch.abs(self.w1(s)).view(-1, self.n, self.e)
        h = F.elu(torch.bmm(q.unsqueeze(1), w1).squeeze(1) + self.b1(s))
        return (h * torch.abs(self.w2(s))).sum(-1) + self.b2(s).squeeze(-1)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(warmup=200, eps_decay=1000)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    o, s = reset_all(env, seed)
    n, od, sd = o.shape[0], o.shape[1], s.shape[0]
    A = int(env.action_space(env.possible_agents[0]).n)
    eye = torch.eye(n, device=device)
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)

    # [PC] Input  : shared Q(o_i, id_i, ·; θ), mixer f(Q_1 … Q_n; s) with hypernetworks of the global state s (weights ≥ 0), targets
    qs = mlp(od + n, A, cfg["hidden"]).to(device)

    def q_all(net, O):                             # 공유 신경망 + 에이전트 id
        return net(torch.cat([O, eye.expand(O.shape[0], n, n)], -1))
    q_targ = copy.deepcopy(qs)
    params = list(qs.parameters())
    mixer = Mixer(n, sd, cfg["mix_embed"]).to(device)
    mixer_targ = copy.deepcopy(mixer)
    params += list(mixer.parameters())
    opt = optim.Adam(params, lr=cfg["lr"])
    # [PC] Parameters : ε schedule, γ, replay size, minibatch |B|, target update period C, step budget T
    cap, B, gamma = cfg["buffer_size"], cfg["batch_size"], cfg["gamma"]
    buf = {"o": np.zeros((cap, n, od), np.float32), "a": np.zeros((cap, n), np.int64), "r": np.zeros((cap, n), np.float32),
           "o2": np.zeros((cap, n, od), np.float32), "s": np.zeros((cap, sd), np.float32), "s2": np.zeros((cap, sd), np.float32),
           "d": np.zeros(cap, np.float32)}
    ptr = size = step = 0
    loss = torch.zeros(())
    first = True
    # [PC] for episode = 1, … until the step budget is used do
    while step < total_steps:
        # [PC] Reset; observe o_i for every agent and the global state s
        if not first:
            o, s = reset_all(env)
        first = False
        ep_ret = 0.0
        # [PC] for t = 1, 25 do
        while True:
            # [PC] Each agent picks a_i ε-greedily from its Q-values
            eps = max(cfg["eps_end"], 1.0 - step / cfg["eps_decay"] * (1.0 - cfg["eps_end"]))
            with torch.no_grad():
                greedy = q_all(qs, T(o).unsqueeze(0))[0].argmax(-1).cpu().numpy()
            a = np.where(rng.random(n) < eps, rng.integers(0, A, n), greedy)
            # [PC] Execute the joint action; observe r_i, o'_i, s', d (d = 1 only if terminated; time limit bootstraps)
            o2, r, terminated, truncated, s2 = step_all(env, [int(x) for x in a])
            # [PC] Store (o, a, r, o', s, s', d) in D
            for k, v in zip(("o", "a", "r", "o2", "s", "s2", "d"), (o, a, r, o2, s, s2, float(terminated))):
                buf[k][ptr] = v
            ptr, size, step = (ptr + 1) % cap, min(size + 1, cap), step + 1
            ep_ret += float(r.sum())
            o, s = o2, s2
            if size >= cfg["warmup"]:
                # [PC] Sample a minibatch of joint transitions from D
                idx = rng.integers(0, size, B)
                bo, ba, br, bo2 = T(buf["o"][idx]), T(buf["a"][idx], torch.long), T(buf["r"][idx]), T(buf["o2"][idx])
                bs, bs2, bd = T(buf["s"][idx]), T(buf["s2"][idx]), T(buf["d"][idx])
                q_sa = q_all(qs, bo).gather(-1, ba.unsqueeze(-1)).squeeze(-1)          # (B, n)
                with torch.no_grad():
                    q_next = q_all(q_targ, bo2).max(-1).values                       # (B, n)
                # [PC] y = r_team + γ f(max_a' Q(o'_1, a'; θ⁻) …; s'; target mixer)
                    y = br.mean(-1) + gamma * (1 - bd) * mixer_targ(q_next, bs2)
                # [PC] L = (y − f(Q(o_1, a_1) …; s))²   (gradient into θ and the mixer)
                loss = F.mse_loss(mixer(q_sa, bs), y)
                # [PC] Gradient step; every C steps copy θ → θ⁻
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 10.0)
                opt.step()
                if step % cfg["target_update"] == 0:
                    q_targ.load_state_dict(qs.state_dict())
                    mixer_targ.load_state_dict(mixer.state_dict())
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, 25, False)
        if len(rec.returns) % 200 == 0:
            print(f"[ma] step={step} team_return={ep_ret:.2f} eps={eps:.3f} loss={loss.item():.4f}", flush=True)
    env.close()
    torch.save(qs.state_dict(), os.path.join(out_dir, "model.pt"))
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

