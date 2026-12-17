# -*- coding: utf-8 -*-
"""N08. MAACKTR  ·  SimpleSpread   (단일 파일: 다른 모듈을 import하지 않음)

계보     : A2C  →  MAACKTR
바뀐 것   : K-FAC(Kronecker 분해) 자연 경사 actor
게임     : simple_spread_v4 {'N': 3, 'local_ratio': 0.5, 'max_cycles': 25}
실행     : python SimpleSpread/N08_MAACKTR.py --seed 10          (예산 --steps = 결합 환경 step 수 (episode = 25 step), 결과: runs/MAACKTR_SimpleSpread/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 반환 = episode 동안 모든 에이전트 보상의 합 (팀 반환).
           기준값이 없어 학습 곡선(처음 10% 대비 최종 평균)으로만 판정한다.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — MAACKTR   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : shared actor π(a | o_i, id_i; θ) for all agents, centralized critic V(s; φ) on the global state   ◀
Parameters : rollout length N (joint steps), γ, GAE λ, entropy weight β, KL clip δ, damping, statistics decay
for iteration = 1, … until the step budget is used do
    Run π for N joint steps; store o_i, a_i, log π, s, team reward r = mean_i r_i, d (terminated only)
    Â_t by GAE(λ) on V(s) with the team reward (same advantage for every agent);  V_target = Â + V
    K-FAC step: for every linear layer W, Δ = G⁻¹ ∇_W L A⁻¹ with A = E[a aᵀ] (inputs), G = E[g gᵀ] (output gradients   ◀
        of log-likelihoods of sampled actions), running averages with damping; step size min(η, √(2 δ / Δᵀ F̂ Δ))
    Critic: minimize (V(s) − V_target)²  (Adam; the original also uses K-FAC for the critic)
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


NAME = "MAACKTR_SimpleSpread"
ENV_ID = "simple_spread_v4"
ENV_KWARGS = {'N': 3, 'local_ratio': 0.5, 'max_cycles': 25}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=400000, continuous=False, rollout_len=500, gae_lambda=0.95,
    lr_actor=0.25, lr_critic=0.001, entropy_coef=0.01, critic_epochs=5,
    critic_batch=128, hidden=64, gamma=0.95, kl_clip=0.001,
    damping=0.01, stat_decay=0.95,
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


class KFAC:
    """ACKTR의 K-FAC: Linear 층마다 A = E[a aᵀ](입력, bias 포함), G = E[g gᵀ](출력 기울기)의 이동 평균."""

    def __init__(self, model, decay, damping):
        self.layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        self.decay, self.damping, self.stats, self.capture = decay, damping, {}, False
        self.a, self.g = {}, {}
        for m in self.layers:
            m.register_forward_hook(self._fwd)
            m.register_full_backward_hook(self._bwd)

    def _fwd(self, m, inp, out):
        if self.capture:
            x = inp[0].detach().reshape(-1, inp[0].shape[-1])
            self.a[m] = torch.cat([x, torch.ones_like(x[:, :1])], 1)

    def _bwd(self, m, gin, gout):
        if self.capture:
            self.g[m] = gout[0].detach().reshape(-1, gout[0].shape[-1])

    def update_stats(self):
        for m in self.layers:
            a, g = self.a[m], self.g[m] * self.g[m].shape[0]        # 평균 손실의 기울기 → 표본별 기울기
            A, G = a.t() @ a / a.shape[0], g.t() @ g / g.shape[0]
            if m not in self.stats:
                self.stats[m] = [A, G]
            else:
                self.stats[m][0].mul_(self.decay).add_((1 - self.decay) * A)
                self.stats[m][1].mul_(self.decay).add_((1 - self.decay) * G)

    def precondition(self):
        """기울기 → Δ = (G + λI)⁻¹ ∇W (A + λI)⁻¹. 반환: [(층, Δ, 원래 기울기)]."""
        out = []
        for m in self.layers:
            A, G = self.stats[m]
            gw = torch.cat([m.weight.grad, m.bias.grad.unsqueeze(1)], 1)
            Ai = torch.linalg.inv(A + self.damping * torch.eye(A.shape[0], device=A.device))
            Gi = torch.linalg.inv(G + self.damping * torch.eye(G.shape[0], device=G.device))
            out.append((m, Gi @ gw @ Ai, gw))
        return out


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(rollout_len=250)
    seed_everything(seed)
    env = make_env()
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    o, s = reset_all(env, seed)
    n, od, sd = o.shape[0], o.shape[1], s.shape[0]
    A = int(env.action_space(env.possible_agents[0]).n)
    eye = torch.eye(n, device=device)
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
    with_id = lambda O: torch.cat([O, eye.expand(*O.shape[:-2], n, n)], -1)

    # [PC] Input  : shared actor π(a | o_i, id_i; θ) for all agents, centralized critic V(s; φ) on the global state
    actor = mlp(od + n, A, cfg["hidden"]).to(device)
    critic = mlp(sd, 1, cfg["hidden"]).to(device)
    opt_c = optim.Adam(critic.parameters(), lr=cfg["lr_critic"])
    # [PC] Parameters : rollout length N (joint steps), γ, GAE λ, entropy weight β, KL clip δ, damping, statistics decay
    N, gamma, lam = cfg["rollout_len"], cfg["gamma"], cfg["gae_lambda"]
    kfac = KFAC(actor, cfg["stat_decay"], cfg["damping"])
    step, ep_ret, it = 0, 0.0, 0
    # [PC] for iteration = 1, … until the step budget is used do
    while step < total_steps:
        # [PC] Run π for N joint steps; store o_i, a_i, log π, s, team reward r = mean_i r_i, d (terminated only)
        Os, As, Ss, Rs, ends, terms, vlast = [], [], [], [], [], [], []
        for _ in range(N):
            with torch.no_grad():
                a = torch.distributions.Categorical(logits=actor(with_id(T(o)))).sample().cpu().numpy()
            o2, r, terminated, truncated, s2 = step_all(env, [int(x) for x in a])
            Os.append(o)
            As.append(a)
            Ss.append(s)
            Rs.append(float(r.mean()))
            terms.append(float(terminated))
            end = terminated or truncated
            ends.append(float(end))
            vlast.append(s2)                           # episode가 끝나면 마지막 상태로 bootstrap
            step += 1
            ep_ret += float(r.sum())
            o, s = o2, s2
            if end:
                rec.episode(step, ep_ret, 25, False)
                ep_ret = 0.0
                o, s = reset_all(env)
        O, Aa, S = T(np.asarray(Os)), T(np.asarray(As), torch.long), T(np.asarray(Ss))
        Rt, Dt, Et = T(Rs), T(terms), T(ends)
        # [PC] Â_t by GAE(λ) on V(s) with the team reward (same advantage for every agent);  V_target = Â + V
        with torch.no_grad():
            v = critic(S).squeeze(-1)
            v_next_end = critic(T(np.asarray(vlast))).squeeze(-1)
            v_next = torch.cat([v[1:], v_next_end[-1:]])
            v_next = torch.where(Et > 0, v_next_end, v_next) * (1 - Dt)
            delta = Rt + gamma * v_next - v
            adv, last = torch.zeros_like(Rt), 0.0
            for t in reversed(range(N)):
                last = delta[t] + gamma * lam * (1 - Et[t]) * last
                adv[t] = last
            v_targ = adv + v
            adv_n = ((adv - adv.mean()) / (adv.std() + 1e-8)).unsqueeze(-1).expand(N, n)   # 모든 에이전트에 같은 이점
            logits_old = actor(with_id(O))
            logp_old = torch.distributions.Categorical(logits=logits_old).log_prob(Aa)
        # [PC] K-FAC step: for every linear layer W, Δ = G⁻¹ ∇_W L A⁻¹ with A = E[a aᵀ] (inputs), G = E[g gᵀ] (output gradients
        # Fisher 통계: 정책에서 표본 행동을 뽑아 그 log-likelihood의 기울기로 A, G를 쌓는다
        kfac.capture = True
        logits = actor(with_id(O)).reshape(-1, A)
        sampled = torch.distributions.Categorical(logits=logits.detach()).sample()
        actor.zero_grad()
        (-torch.distributions.Categorical(logits=logits).log_prob(sampled).mean()).backward()
        kfac.update_stats()
        kfac.capture = False
        d = torch.distributions.Categorical(logits=actor(with_id(O)))
        a_loss = -(d.log_prob(Aa) * adv_n).mean() - cfg["entropy_coef"] * d.entropy().mean()
        actor.zero_grad()
        a_loss.backward()
        pre = kfac.precondition()
        vfv = sum(float((dl * gw).sum()) for _, dl, gw in pre)                          # ≈ Δᵀ F̂ Δ
        nu = min(1.0, float(np.sqrt(2 * cfg["kl_clip"] / (cfg["lr_actor"] ** 2 * max(vfv, 1e-12)))))
        with torch.no_grad():
            for m, dl, _ in pre:
                m.weight.sub_(nu * cfg["lr_actor"] * dl[:, :-1])
                m.bias.sub_(nu * cfg["lr_actor"] * dl[:, -1])
        # [PC] Critic: minimize (V(s) − V_target)²  (Adam; the original also uses K-FAC for the critic)
        for _ in range(cfg["critic_epochs"]):
            for idx in torch.randperm(N, device=device).chunk(max(1, N // cfg["critic_batch"])):
                c_loss = F.mse_loss(critic(S[idx]).squeeze(-1), v_targ[idx])
                opt_c.zero_grad()
                c_loss.backward()
                opt_c.step()
        it += 1
        if it % 20 == 0:
            print(f"[ma] step={step} last_team_return={rec.returns[-1] if rec.returns else 0:.2f} "
                  f"actor={float(a_loss.detach()):.4f} critic={c_loss.item():.4f}", flush=True)
    env.close()
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, os.path.join(out_dir, "model.pt"))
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

