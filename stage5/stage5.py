"""Stage 5, Section 4.6: architecture and replay-buffer size after 500 episodes.

Usage (from inside this folder):
    python stage5.py            # train every missing run (15 runs), then build the outputs
    python stage5.py --report   # only rebuild the table, figure, policy map and GIF
Results are saved per run in results/, so an interrupted run can simply be restarted.
Settings: 500 episodes, learning rate 0.001, gradient clipping at norm 1.0, epsilon decay 0.995
(minimum 0.01), warm-up 1,000 transitions, batch 64, gamma 0.99, target network copied every
10 episodes, validation every 20 episodes (5 greedy episodes, seeds 20001+), final test of
20 greedy episodes (seeds 10001+), training seeds 0, 1, 2.
"""
import argparse, copy, csv, json, os, random, time
import numpy as np
import torch
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import team_dqn as T

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CONFIGS = {  # name: (hidden layers, buffer capacity)
    "Shallow (128-128), buffer 10,000": ((128, 128), 10_000),
    "Deep (256-128-64), buffer 10,000": ((256, 128, 64), 10_000),
    "Wide (512), buffer 10,000": ((512,), 10_000),
    "Shallow (128-128), buffer 1,000": ((128, 128), 1_000),
    "Shallow (128-128), buffer 50,000": ((128, 128), 50_000),
}
SEEDS = (0, 1, 2)
EPISODES, LR, GAMMA, BATCH, WARMUP, TARGET_EVERY = 500, 1e-3, 0.99, 64, 1000, 10
EPS_MIN, EPS_DECAY, CLIP = 0.01, 0.995, 1.0
VAL_EVERY, VAL_EPS, TEST_EPS, VAL_SEED, TEST_SEED = 20, 5, 20, 20001, 10001


def slug(name, seed):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_") + f"_s{seed}"


def train_one(name, hidden, cap, seed):
    t0 = time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = gym.make("CartPole-v1"); val_env = gym.make("CartPole-v1")
    pn, tn = T.DQN(4, 2, hidden), T.DQN(4, 2, hidden)
    tn.load_state_dict(pn.state_dict())
    opt = torch.optim.Adam(pn.parameters(), lr=LR)
    buf, eps = T.ReplayBuffer(cap), 1.0
    train, val, best, best_sd, best_ep = [], [], -1.0, None, 0
    for ep in range(1, EPISODES + 1):
        state, _ = env.reset(seed=seed if ep == 1 else None)
        total, done = 0.0, False
        while not done:
            a = T.select_action(pn, state, eps, 2, "cpu")
            nxt, r, term, trunc, _ = env.step(a)
            done = term or trunc
            buf.push(state, a, r, nxt, term)  # only true termination counts as done
            state, total = nxt, total + r
            if len(buf) >= max(BATCH, WARMUP):
                T.train_batch(pn, tn, buf, opt, BATCH, GAMMA, "cpu", CLIP)
        train.append(total)
        eps = T.decay_epsilon(eps, EPS_MIN, EPS_DECAY)
        if ep % TARGET_EVERY == 0:
            tn.load_state_dict(pn.state_dict())
        if ep % VAL_EVERY == 0:
            v = T.validate_agent(val_env, pn, VAL_EPS, seed=VAL_SEED)
            val.append((ep, v))
            if v >= best:
                best, best_ep, best_sd = v, ep, copy.deepcopy(pn.state_dict())
    secs = time.time() - t0
    last_sd = copy.deepcopy(pn.state_dict())
    out = {}
    for tag, sd in (("last", last_sd), ("best", best_sd)):
        m = T.DQN(4, 2, hidden); m.load_state_dict(sd)
        out[tag] = T.validate_agent(val_env, m, TEST_EPS, seed=TEST_SEED, return_rewards=True)
        path = os.path.join(RES, slug(name, seed) + f"_{tag}.pth")
        torch.save(sd, path)  # save, then reload and re-test: must reproduce the scores exactly
        m2 = T.DQN(4, 2, hidden); m2.load_state_dict(torch.load(path, weights_only=True))
        out[tag + "_reload_ok"] = T.validate_agent(val_env, m2, TEST_EPS, seed=TEST_SEED, return_rewards=True) == out[tag]
    first195 = next((i + 1 for i in range(99, len(train)) if np.mean(train[i - 99:i + 1]) >= 195), None)
    return dict(config=name, seed=seed, hidden=list(hidden), capacity=cap, train=train, val=val,
                best_ep=best_ep, last_test=out["last"], best_test=out["best"],
                reload_ok=bool(out["last_reload_ok"] and out["best_reload_ok"]),
                avg100_reaches_195=first195, seconds=secs)


def train_missing(budget=None):
    os.makedirs(RES, exist_ok=True)
    start = time.time()
    for name, (hidden, cap) in CONFIGS.items():
        for seed in SEEDS:
            f = os.path.join(RES, slug(name, seed) + ".json")
            if os.path.exists(f):
                continue
            if budget and time.time() - start > budget:
                print("budget reached, stopping"); return False
            r = train_one(name, hidden, cap, seed)
            json.dump(r, open(f, "w"))
            print(f"{name} seed {seed}: last {np.mean(r['last_test']):.1f} best {np.mean(r['best_test']):.1f} "
                  f"({r['seconds']:.0f}s, reload ok: {r['reload_ok']})", flush=True)
    return True


def load_all():
    return {n: [json.load(open(os.path.join(RES, slug(n, s) + ".json"))) for s in SEEDS] for n in CONFIGS}


def report():
    R = load_all(); rows = []
    for n, runs in R.items():
        last = [np.mean(r["last_test"]) for r in runs]; best = [np.mean(r["best_test"]) for r in runs]
        rows.append(dict(configuration=n, seconds_per_run=round(np.mean([r["seconds"] for r in runs])),
                         last_mean=round(np.mean(last)), last_sd=round(np.std(last)),
                         best_mean=round(np.mean(best)), best_sd=round(np.std(best)),
                         best_per_seed=[round(x, 1) for x in best], last_per_seed=[round(x, 1) for x in last],
                         avg100_reaches_195_at=[r["avg100_reaches_195"] for r in runs],
                         reload_ok=all(r["reload_ok"] for r in runs)))
    with open(os.path.join(HERE, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)
    # Figure: three architectures (buffer 10,000), as in Section 4.6
    names = list(CONFIGS)[:3]; labels = ["Shallow", "Deep", "Wide"]
    fig, ax = plt.subplots(figsize=(6, 4)); x = np.arange(3)
    for off, k, lab in ((-.2, "last", "Last weights"), (.2, "best", "Best checkpoint")):
        vals = [[np.mean(r[k + "_test"]) for r in R[n]] for n in names]
        ax.bar(x + off, [np.mean(v) for v in vals], .4, yerr=[np.std(v) for v in vals], capsize=3, label=lab)
        for i, v in enumerate(vals): ax.plot([x[i] + off] * 3, v, "k.", ms=4)
    ax.axhline(195, ls="--", c="r", label="195 threshold"); ax.set_xticks(x, labels)
    ax.set_ylabel("Test reward (mean of 20 episodes)"); ax.set_ylim(0, 540)
    ax.set_title("Architecture, best vs last"); ax.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(HERE, "new_arch.png"), dpi=130); plt.close()
    # Policy map and GIF of the shallow agent (buffer 10,000); its best checkpoint scored 500 on all test episodes
    n = names[0]; run = max(R[n], key=lambda r: np.mean(r["best_test"]))
    m = T.DQN(4, 2, (128, 128))
    m.load_state_dict(torch.load(os.path.join(RES, slug(n, run["seed"]) + "_best.pth"), weights_only=True)); m.eval()
    P, A = np.meshgrid(np.linspace(-2.4, 2.4, 100), np.linspace(-.2095, .2095, 100))
    S = np.stack([P, 0 * P, A, 0 * P], -1).reshape(-1, 4).astype(np.float32)
    with torch.no_grad(): act = m(torch.from_numpy(S)).argmax(1).numpy().reshape(P.shape)
    plt.figure(figsize=(6, 4.5))
    plt.imshow(act, origin="lower", extent=[-2.4, 2.4, -.2095, .2095], aspect="auto", cmap="coolwarm", vmin=0, vmax=1)
    plt.xlabel("Cart position"); plt.ylabel("Pole angle (rad)")
    plt.title(f"Shallow agent policy (seed {run['seed']}), velocities = 0\nblue = push left, red = push right")
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "policy_map.png"), dpi=130); plt.close()
    try:
        from PIL import Image
        e = gym.make("CartPole-v1", render_mode="rgb_array"); s, _ = e.reset(seed=TEST_SEED); frames, d, k = [], False, 0
        while not d:
            if k % 3 == 0: frames.append(Image.fromarray(e.render()).resize((450, 300)))
            with torch.no_grad(): a = int(m(torch.tensor(s, dtype=torch.float32)).argmax())
            s, _, t, u, _ = e.step(a); d = t or u; k += 1
        frames[0].save(os.path.join(HERE, "cartpole_agent.gif"), save_all=True, append_images=frames[1:], duration=60, loop=0)
        print("GIF steps:", k)
    except Exception as ex:
        print("GIF skipped:", ex)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--report", action="store_true")
    ap.add_argument("--budget", type=float, default=None, help="stop starting new runs after this many seconds")
    a = ap.parse_args()
    if a.report or train_missing(a.budget):
        report()
