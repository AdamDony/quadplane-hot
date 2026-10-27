"""Tuning and convergence study of the reinforcement-learning baselines: PPO and SAC on the hand-off environment (same plant
family, gusts, noise and reward terms as the physics-informed loss), several learning rates and seeds, with a validation
of the bare policy every 100k environment steps on 20 fixed transitions (10 plants, both directions)."""
import os, sys, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(1)
from hot.rl_env import HandoffEnv
from hot import plant as PL, controllers as C, evaluate as E
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "..", "runs", "rl_study"); os.makedirs(OUT, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--algo"); ap.add_argument("--lr", type=float); ap.add_argument("--seed", type=int); ap.add_argument("--steps", type=int); ap.add_argument("--every", type=int, default=100000); a = ap.parse_args()
tag = f"{a.algo}_lr{a.lr:g}_s{a.seed}"
VP = PL.sample_box(10, np.random.default_rng(777))
def validate(model):
    rows = []
    for i in range(10):
        for rho in ((6.0, 15.0), (15.0, 6.0)):
            ctrl = C.RLController(model); m = E.run_episode(ctrl, E.one_plant(VP, i), rho[0], rho[1], n_steps=400)["metrics"]; rows.append(m)
    t = np.array([r["t_target"] for r in rows]); return dict(reached=float(np.mean([r["reached"] for r in rows])), t_mean_capped=float(np.mean(np.where(np.isfinite(t), t, 20.0))), viol_pct=float(np.mean([r["viol_pct"] for r in rows])), lf_min=float(np.min([r["lf_min"] for r in rows])))
class Log(BaseCallback):
    def __init__(self): super().__init__(); self.hist = []; self.next = a.every; self.t0 = time.time()
    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += a.every; ep = list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
            rec = dict(steps=int(self.num_timesteps), ep_return=float(np.mean([e["r"] for e in ep])) if ep else None, wall_min=(time.time() - self.t0) / 60, **validate(self.model)); self.hist.append(rec)
            print(json.dumps(rec), flush=True); json.dump(dict(algo=a.algo, lr=a.lr, seed=a.seed, hist=self.hist), open(os.path.join(OUT, tag + ".json"), "w"))
            self.model.save(os.path.join(OUT, f"{tag}_{self.num_timesteps}"))
        return True
if a.algo == "ppo":
    env = DummyVecEnv([lambda i=i: Monitor(HandoffEnv(seed=a.seed * 100 + i)) for i in range(4)])
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256, learning_rate=a.lr, gamma=0.995, gae_lambda=0.97, ent_coef=0.0, policy_kwargs=dict(net_arch=[128, 128]), seed=a.seed, verbose=0)
else:
    env = Monitor(HandoffEnv(seed=a.seed)); model = SAC("MlpPolicy", env, learning_rate=a.lr, buffer_size=300000, batch_size=256, gamma=0.995, train_freq=1, gradient_steps=1, policy_kwargs=dict(net_arch=[128, 128]), seed=a.seed, verbose=0)
model.learn(total_timesteps=a.steps, callback=Log()); print("done")
