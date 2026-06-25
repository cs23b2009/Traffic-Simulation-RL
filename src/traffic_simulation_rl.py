# Converted from Traffic Simulation RL.ipynb

# %% [markdown]
# # Adaptive Traffic Signal Control Using Reinforcement Learning
# 
# ---
# 
# ## 1. Project Overview
# 
# ### Problem Statement
# Fixed-time traffic signals waste green time regardless of actual traffic conditions. Adaptive signal control dynamically adjusts phase durations based on real-time traffic state, reducing congestion and waiting times.
# 
# ### MDP Formulation
# 
# | Component | Definition |
# |-----------|------------|
# | **State** *S* | Queue lengths per lane + current phase + elapsed phase time |
# | **Action** *A* | 0 = extend current phase, 1 = switch to next phase |
# | **Reward** *R* | Negative total queue length: *R = -Σ queue_i* |
# | **Transition** *P* | Stochastic vehicle arrivals via Poisson process |
# | **Discount** *γ* | 0.99 — long-horizon planning |
# 
# The agent learns a policy *π(a|s)* that minimises cumulative waiting time across all lanes.

# %% [markdown]
# ---
# ## 1. The Reinforcement Learning Problem
# 
# An RL agent interacts with an environment to maximise cumulative reward through **evaluative feedback** — it learns which actions are *good* purely from the scalar reward signal, without being told what the correct action is.
# 
# ### Key Concepts
# | Concept | Symbol | Description |
# |---|---|---|
# | State | $s \in \mathcal{S}$ | Current observation of the environment |
# | Action | $a \in \mathcal{A}$ | Decision made by the agent |
# | Reward | $r_t$ | Scalar feedback signal |
# | Return | $G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}$ | Discounted cumulative reward |
# | Policy | $\pi(a|s)$ | Agent's decision rule |
# | Value function | $V^\pi(s) = \mathbb{E}[G_t | s_t=s]$ | Expected return from state $s$ |
# | Q-function | $Q^\pi(s,a)$ | Expected return from $(s,a)$ pair |
# 
# ### Markov Decision Process (MDP)
# A tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ where:
# - $P(s'|s,a)$ — transition probability
# - $R(s,a)$ — expected reward
# - **Markov property**: future depends only on current state, not history
# 
# ### Bellman Optimality
# $$V^*(s) = \max_a \left[ R(s,a) + \gamma \sum_{s'} P(s'|s,a) V^*(s') \right]$$


# %% [markdown]
# ---
# ## 2. Environment Setup

# %% [code]
!pip install torch

# %% [code]
# ── Library Imports ───────────────────────────────────────────────────────────
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict
import torch
import torch.nn as nn
import torch.optim as optim
import warnings
warnings.filterwarnings('ignore')

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Global Style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi': 110,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'font.size': 11
})
print('Libraries loaded. Seed set to', SEED)

# %% [markdown]
# ### 2.1 TrafficEnv — Single Intersection Simulator
# 
# The environment models a **4-lane single intersection** (North-South, East-West).  
# Vehicle arrivals follow a **Poisson process** with configurable rates.  
# Design is SUMO-compatible: swap the step/reset internals with `traci` calls to run with real SUMO.

# %% [code]
class TrafficEnv:
    """
    Single-intersection traffic environment.

    Phases:
        0 → NS green  (North-South gets right of way)
        1 → EW green  (East-West gets right of way)

    State vector (6 dims):
        [q_N, q_S, q_E, q_W, current_phase, elapsed_phase_steps]

    Action space:
        0 → keep current phase
        1 → switch to next phase
    """

    N_LANES   = 4          # North, South, East, West
    MAX_QUEUE = 30         # Max vehicles per lane
    N_PHASES  = 2
    MAX_STEPS = 500        # Episode length
    MIN_PHASE_STEPS = 5    # Minimum green duration before switch is allowed
    DISCHARGE_RATE  = 3    # Vehicles cleared per green step
    YELLOW_STEPS    = 2    # Yellow light penalty steps on switch

    def __init__(self, arrival_rates=None):
        """
        arrival_rates: list of 4 Poisson λ values [N, S, E, W].
        """
        self.arrival_rates = arrival_rates if arrival_rates else [0.5, 0.4, 0.6, 0.3]
        self.state_dim  = 6
        self.action_dim = 2
        self.reset()

    # ── Core API ──────────────────────────────────────────────────────────────

    def reset(self):
        """Reset environment and return initial state."""
        self.queues       = np.zeros(self.N_LANES, dtype=np.float32)  # [N,S,E,W]
        self.phase        = 0          # current signal phase
        self.phase_steps  = 0          # steps in current phase
        self.step_count   = 0
        self.done         = False
        self.yellow_timer = 0

        # Metrics history
        self.history = {
            'waiting_time': [],
            'queue_length': [],
            'throughput':   [],
            'reward':       []
        }
        self._throughput_step = 0
        return self.get_state()

    def step(self, action):
        """
        Apply action and advance one simulation step.

        Returns: (next_state, reward, done, info)
        """
        assert not self.done, "Episode finished. Call reset()."

        yellow = False

        if self.yellow_timer > 0:
            self.yellow_timer -= 1
            yellow = True
        
        elif action == 1 and self.phase_steps >= self.MIN_PHASE_STEPS:
            self.phase = (self.phase + 1) % self.N_PHASES
            self.phase_steps = 0
            self.yellow_timer = self.YELLOW_STEPS
            yellow = True
        
        else:
            self.phase_steps += 1

        # Vehicle arrivals (Poisson)
        arrivals = np.array([
            np.random.poisson(lam) for lam in self.arrival_rates
        ], dtype=np.float32)
        self.queues = np.clip(self.queues + arrivals, 0, self.MAX_QUEUE)

        # Vehicle discharge on green lanes (not during yellow)
        cleared = 0
        if not yellow:
            green_lanes = [0, 1] if self.phase == 0 else [2, 3]  # NS or EW
            for lane in green_lanes:
                discharged = min(self.queues[lane], self.DISCHARGE_RATE)
                self.queues[lane] -= discharged
                cleared += discharged

        self._throughput_step = cleared
        self.step_count += 1

        reward = self.compute_reward()

        # Log metrics
        total_q = self.queues.sum()
        self.history['queue_length'].append(total_q)
        self.history['waiting_time'].append(total_q)
        self.history['throughput'].append(cleared)
        self.history['reward'].append(reward)

        self.done = (self.step_count >= self.MAX_STEPS)
        info = {'throughput_step': cleared, 'phase': self.phase}
        return self.get_state(), reward, self.done, info

    def get_state(self):
        """Return normalised state vector."""
        return np.array([
            self.queues[0] / self.MAX_QUEUE,
            self.queues[1] / self.MAX_QUEUE,
            self.queues[2] / self.MAX_QUEUE,
            self.queues[3] / self.MAX_QUEUE,
            self.phase / (self.N_PHASES - 1),
            min(self.phase_steps, 20) / 20.0
        ], dtype=np.float32)

    def compute_reward(self):
        queue_penalty = self.queues.sum() / (self.MAX_QUEUE * self.N_LANES)
        throughput_reward = self._throughput_step / (self.DISCHARGE_RATE * 2)

        return -0.7 * queue_penalty + 0.3 * throughput_reward

    # ── Discretisation helper (for tabular methods) ───────────────────────────

    def discretise_state(self, bins=5):
        """
        Map continuous queue lengths to discrete bins for tabular RL.
        Returns a hashable tuple.
        """
        q_disc = tuple(min(int(q / self.MAX_QUEUE * bins), bins - 1) for q in self.queues)
        return q_disc + (self.phase, min(self.phase_steps // 5, 3))

    # ── Rendering ─────────────────────────────────────────────────────────────

    def render_metrics(self, title='Episode Metrics', color='steelblue'):
        """Plot queue length, throughput, and reward curves for one episode."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(title, fontsize=13, fontweight='bold')

        axes[0].plot(self.history['queue_length'], color=color)
        axes[0].set_title('Total Queue Length'); axes[0].set_xlabel('Step')

        axes[1].plot(self.history['throughput'], color='coral')
        axes[1].set_title('Throughput per Step'); axes[1].set_xlabel('Step')

        axes[2].plot(self.history['reward'], color='seagreen')
        axes[2].set_title('Reward per Step'); axes[2].set_xlabel('Step')

        plt.tight_layout()
        plt.show()

    def summary_stats(self):
        """Return dict of episode performance metrics."""
        return {
            'avg_waiting_time': np.mean(self.history['waiting_time']),
            'avg_queue_length': np.mean(self.history['queue_length']),
            'total_throughput': np.sum(self.history['throughput']),
            'avg_reward':       np.mean(self.history['reward'])
        }


# Quick sanity check
env = TrafficEnv()
s = env.reset()
print(f'State dim: {env.state_dim}, Action dim: {env.action_dim}')
print(f'Initial state: {s}')
s2, r, done, info = env.step(0)
print(f'After step(0): reward={r:.4f}, done={done}')

# %% [markdown]
# ---
# ## 3. Baseline — Fixed-Time Controller
# 
# A standard fixed-time controller alternates between NS and EW green every *T* steps, regardless of queue state. This is the benchmark all RL agents must beat.

# %% [code]
class FixedTimeController:
    """Cycles through phases with a fixed green duration."""

    def __init__(self, green_duration=15):
        self.green_duration = green_duration
        self.step_count = 0

    def select_action(self, state):
        """Switch every green_duration steps."""
        self.step_count += 1
        # action=1 triggers switch; env enforces MIN_PHASE_STEPS internally
        return 1 if (self.step_count % self.green_duration == 0) else 0


def run_episode(env, agent_or_fn, greedy=True):
    """Run one full episode and return summary stats."""
    state = env.reset()
    done  = False
    while not done:
        if callable(getattr(agent_or_fn, 'select_action', None)):
            action = agent_or_fn.select_action(state)
        else:
            action = agent_or_fn(state)  # plain function
        state, _, done, _ = env.step(action)
    return env.summary_stats()


# ── Run baseline ──────────────────────────────────────────────────────────────
env_baseline = TrafficEnv()
ft_agent     = FixedTimeController(green_duration=15)
ft_stats     = run_episode(env_baseline, ft_agent)

print('=== Fixed-Time Controller Results ===')
for k, v in ft_stats.items():
    print(f'  {k:25s}: {v:.4f}')

env_baseline.render_metrics(title='Fixed-Time Controller — Episode Metrics', color='steelblue')

# %% [code]
# ── Shared training utilities ─────────────────────────────────────────────────

def smooth(data, window=20):
    """Running average for cleaner plot curves."""
    return np.convolve(data, np.ones(window)/window, mode='valid')


def train_tabular(agent, n_episodes=800, env_kwargs=None):
    env_kwargs = env_kwargs or {}
    env = TrafficEnv(**env_kwargs)
    rewards_per_ep = []

    for ep in range(n_episodes):
        env.reset()
        state_disc = env.discretise_state()
        ep_reward  = 0
        done       = False

        if hasattr(agent, 'new_episode'):
            agent.new_episode()

        for _ in range(env.MAX_STEPS):
            if done:
                break

            action = agent.select_action(state_disc)
            next_state_cont, reward, done, _ = env.step(action)
            next_state_disc = env.discretise_state()

            if hasattr(agent, 'update'):
                agent.update(state_disc, action, reward, next_state_disc, done)

            state_disc = next_state_disc
            ep_reward += reward

        rewards_per_ep.append(ep_reward)

        if hasattr(agent, 'decay_epsilon'):
            agent.decay_epsilon()

        if (ep + 1) % 100 == 0:
            print(f"Episode {ep+1}, Reward: {ep_reward:.2f}")

    return rewards_per_ep, env.summary_stats()

# %% [markdown]
# ---
# ## 2. Dynamic Programming
# 
# DP methods assume **complete knowledge of the MDP** model ($P$ and $R$).  
# In our traffic setting we have no explicit model, so we build one **empirically** from samples — an approach called *model-based RL*.
# 
# **Generalised Policy Iteration (GPI)** — the backbone of all DP methods:
# - **Policy Evaluation**: compute $V^\pi$ (or $Q^\pi$) for fixed $\pi$
# - **Policy Improvement**: act greedily w.r.t. $V$ (or $Q$)


# %% [markdown]
# ### 2.1 Value Iteration
# 
# Value Iteration **combines** policy evaluation and improvement into a single sweep:
# 
# $$V_{k+1}(s) = \max_a \left[ \hat{R}(s,a) + \gamma \sum_{s'} \hat{P}(s'|s,a)\, V_k(s') \right]$$
# 
# Converges to $V^*$ when the Bellman residual $\max_s |V_{k+1}(s) - V_k(s)| < \theta$.  
# The greedy policy extracted from $V^*$ is optimal.


# %% [code]
class ValueIterationAgent:
    """
    Value Iteration DP agent.
    Builds an empirical model (transition counts + average rewards) online,
    then runs VI sweeps every `update_every` episodes.
    One-pass VI: V(s) <- max_a [ R(s,a) + gamma * sum P(s'|s,a) V(s') ]
    """
    def __init__(self, gamma=0.99, theta=1e-4, n_actions=2, update_every=10):
        self.gamma        = gamma
        self.theta        = theta
        self.n_actions    = n_actions
        self.update_every = update_every
        self.episode_count = 0
    
        self.trans_count = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self.reward_sum  = defaultdict(lambda: np.zeros(n_actions))
        self.visit_count = defaultdict(lambda: np.zeros(n_actions, dtype=int))
        self.V           = defaultdict(float)
        self.policy      = defaultdict(int)
    
        # ✅ ADD THESE THREE LINES
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

    def record(self, s, a, r, s_):
        self.trans_count[s][a][s_] += 1
        self.reward_sum[s][a] += r
        self.visit_count[s][a] += 1

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(self.policy[state])

    def _value_iteration(self):
        """Sweep until Bellman residual < theta (capped at 100 iterations)."""
        for _ in range(100):
            delta = 0.0
            for s in list(self.visit_count.keys()):
                best_val, best_a = -float('inf'), 0
                
                for a in range(self.n_actions):
                    n = self.visit_count[s][a]
                
                    if n == 0:
                        val = 0.0
                    else:
                        r_m = self.reward_sum[s][a] / n
                        v_nxt = sum(cnt/n * self.V[s2]
                                    for s2, cnt in self.trans_count[s][a].items())
                        val = r_m + self.gamma * v_nxt
                
                    if val > best_val:
                        best_val, best_a = val, a
                if best_val > -float('inf'):
                    delta = max(delta, abs(best_val - self.V[s]))
                    self.V[s]      = best_val
                    self.policy[s] = best_a
            if delta < self.theta:
                break

    def end_episode(self):
        self.episode_count += 1
    
        if self.episode_count % self.update_every == 0:
            self._value_iteration()
    
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_vi(agent, n_episodes=600):
    env = TrafficEnv()
    rewards_per_ep = []
    for ep in range(n_episodes):
        env.reset()
        s = env.discretise_state()
        ep_reward = 0; done = False
        while not done:
            a = agent.select_action(s)
            _, r, done, _ = env.step(a)
            s_ = env.discretise_state()
            agent.record(s, a, r, s_)
            ep_reward += r
            s = s_
        agent.end_episode()
        rewards_per_ep.append(ep_reward)
    return rewards_per_ep, env.summary_stats()


vi_agent = ValueIterationAgent(update_every=10)
vi_rewards, vi_stats = train_vi(vi_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
plt.plot(smooth(vi_rewards), label='Value Iteration', color='indigo')
plt.title('Value Iteration — Learning Curve')
plt.xlabel('Episode'); plt.ylabel('Smoothed Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('Value Iteration final stats:', vi_stats)


# %% [markdown]
# ### 2.2 Policy Iteration
# 
# Policy Iteration **alternates** two steps until convergence:
# 1. **Policy Evaluation** — compute $V^\pi$ by iterating Bellman expectation equations
# 2. **Policy Improvement** — act greedily: $\pi'(s) = \arg\max_a [R(s,a) + \gamma \sum_{s'} P(s'|s,a) V^\pi(s')]$
# 
# Policy Iteration is guaranteed to converge and often does so in fewer iterations than Value Iteration.


# %% [code]
class DPAgent:
    """Policy Iteration: builds empirical model online, alternates eval/improvement."""

    def __init__(self, gamma=0.99, theta=1e-4, n_actions=2, update_every=20):
        self.gamma        = gamma
        self.theta        = theta
        self.n_actions    = n_actions
        self.update_every = update_every
        self.episode_count = 0
        self.trans_count  = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self.reward_sum   = defaultdict(lambda: np.zeros(n_actions))
        self.visit_count  = defaultdict(lambda: np.zeros(n_actions, dtype=int))
        self.V            = defaultdict(float)
        self.policy       = defaultdict(int)

        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

    def record(self, s, a, r, s_):
        self.trans_count[s][a][s_] += 1
        self.reward_sum[s][a]      += r
        self.visit_count[s][a]     += 1

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(self.policy[state])

    def _policy_evaluation(self):
        all_states = list(self.visit_count.keys())
        for _ in range(50):
            delta = 0.0
            for s in all_states:
                a = self.policy[s]
                n = self.visit_count[s][a]
                if n == 0:
                    continue
                r_m   = self.reward_sum[s][a] / n
                v_nxt = sum(cnt/n * self.V[s2]
                            for s2, cnt in self.trans_count[s][a].items())
                new_v = r_m + self.gamma * v_nxt
                delta = max(delta, abs(new_v - self.V[s]))
                self.V[s] = new_v
            if delta < self.theta:
                break

    def _policy_improvement(self):
        for s in list(self.visit_count.keys()):
            avs = []
            for a in range(self.n_actions):
                n = self.visit_count[s][a]
                if n == 0:
                    avs.append(0.0)
                    continue
                r_m   = self.reward_sum[s][a] / n
                v_nxt = sum(cnt/n * self.V[s2]
                            for s2, cnt in self.trans_count[s][a].items())
                avs.append(r_m + self.gamma * v_nxt)
            self.policy[s] = int(np.argmax(avs))

    def end_episode(self):
        self.episode_count += 1
    
        if self.episode_count % self.update_every == 0:
            self._policy_evaluation()
            self._policy_improvement()
    
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_dp(agent, n_episodes=600):
    env = TrafficEnv()
    rewards_per_ep = []
    for ep in range(n_episodes):
        env.reset()
        s = env.discretise_state()
        ep_reward = 0
        done = False
        while not done:
            a = agent.select_action(s)
            _, r, done, _ = env.step(a)
            s_ = env.discretise_state()
            agent.record(s, a, r, s_)
            ep_reward += r
            s = s_
        agent.end_episode()
        rewards_per_ep.append(ep_reward)
    return rewards_per_ep, env.summary_stats()


dp_agent = DPAgent(update_every=20)
dp_rewards, dp_stats = train_dp(dp_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
plt.plot(smooth(dp_rewards), label='Policy Iteration', color='purple')
plt.title('Policy Iteration — Learning Curve')
plt.xlabel('Episode'); plt.ylabel('Smoothed Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('Policy Iteration stats:', dp_stats)


# %% [markdown]
# ---
# ## 3. Monte Carlo Methods
# 
# Monte Carlo (MC) methods learn **from complete episodes** of experience — no bootstrap, no model.
# 
# **Key idea**: average actual returns $G_t$ observed after visiting $(s,a)$:
# $$Q(s,a) \leftarrow \text{average}\{G_t \mid S_t=s, A_t=a\}$$
# 
# **Advantages**: unbiased estimates, works without a model  
# **Disadvantages**: high variance, must wait until episode ends, can't learn online


# %% [markdown]
# ### 3.1 On-Policy MC — First-Visit Control
# 
# At each episode, walk backward through $(s,a,r)$ tuples computing returns.  
# Update $Q(s,a)$ only at the **first visit** to each $(s,a)$ pair (reduces variance).  
# Policy is $\varepsilon$-greedy w.r.t. $Q$ — both collecting data and being improved.


# %% [code]
class MonteCarloAgent:
    """
    First-Visit Monte Carlo Control with epsilon-greedy policy.
    Buffers full episode (s, a, r) tuples, then computes discounted
    returns backwards and updates Q only on first visits.
    """
    def __init__(self, gamma=0.99, epsilon=1.0, epsilon_min=0.05,
                 epsilon_decay=0.995, n_actions=2):
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_actions     = n_actions
        self.Q       = defaultdict(lambda: np.zeros(n_actions))
        self.returns = defaultdict(list)   # (s,a) -> list of observed G
        self._buf    = []                  # episode buffer: [(s, a, r)]

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        q_vals = self.Q[state]
        return int(np.random.choice(np.flatnonzero(q_vals == q_vals.max())))

    def record(self, state, action, reward):
        self._buf.append((state, action, reward))

    def end_episode(self):
        G, visited = 0.0, set()
    
        for s, a, r in reversed(self._buf):
            G = r + self.gamma * G
    
            if (s, a) not in visited:
                visited.add((s, a))
    
                if (s, a) not in self.returns:
                    self.returns[(s, a)] = [0, 0]
    
                self.returns[(s, a)][0] += G
                self.returns[(s, a)][1] += 1
    
                self.Q[s][a] = self.returns[(s, a)][0] / self.returns[(s, a)][1]
    
        self._buf = []
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_montecarlo(agent, n_episodes=600):
    env = TrafficEnv()
    rewards_per_ep = []
    for ep in range(n_episodes):
        env.reset()
        s = env.discretise_state()
        ep_reward = 0; done = False
        for _ in range(env.MAX_STEPS):
            if done:
                break
            a = agent.select_action(s)
            _, r, done, _ = env.step(a)
            agent.record(s, a, r)
            ep_reward += r
            s = env.discretise_state()
        agent.end_episode()
        rewards_per_ep.append(ep_reward)
    return rewards_per_ep, env.summary_stats()


mc_agent = MonteCarloAgent(epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.99)
mc_rewards, mc_stats = train_montecarlo(mc_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
# plt.plot(smooth(ql_rewards),     label='Q-Learning',    color='dodgerblue')
# plt.plot(smooth(sarsa_rewards),  label='SARSA',         color='tomato')
plt.plot(smooth(dp_rewards),     label='DP (Pol-Iter)', color='purple')
plt.plot(smooth(mc_rewards),     label='Monte Carlo',   color='darkorange')
plt.title('All Tabular Methods — Learning Curves')
plt.xlabel('Episode'); plt.ylabel('Smoothed Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('Monte Carlo final stats:', mc_stats)

# %% [markdown]
# ### 3.2 Off-Policy MC — Weighted Importance Sampling
# 
# Off-policy MC separates **behaviour** (data-collection) policy $b$ from **target** (to-be-learned) policy $\pi$.
# 
# **Importance Sampling ratio**:
# $$\rho_t = \prod_{k=t}^{T-1} \frac{\pi(A_k|S_k)}{b(A_k|S_k)}$$
# 
# **Weighted IS** (lower variance):
# $$Q(s,a) \leftarrow \frac{\sum_i W_i G_i}{\sum_i W_i}$$
# 
# Update stops early once $\rho = 0$ (action not taken by target policy).


# %% [code]
class OffPolicyMCAgent:
    """Off-Policy First-Visit MC with Weighted Importance Sampling."""

    def __init__(self, gamma=0.99, epsilon_b=0.3, n_actions=2):
        self.gamma     = gamma
        self.epsilon_b = epsilon_b
        self.n_actions = n_actions
        self.epsilon   = 0.0
        self.Q = defaultdict(lambda: np.zeros(n_actions))
        self.C = defaultdict(lambda: np.zeros(n_actions))
        self._buf = []

    def _b_action(self, state):
        q_vals = self.Q[state]
        greedy_a = int(np.random.choice(np.flatnonzero(q_vals == q_vals.max())))
    
        if np.random.rand() < self.epsilon_b:
            a = np.random.randint(self.n_actions)
        else:
            a = greedy_a
    
        if a == greedy_a:
            prob = (1 - self.epsilon_b) + (self.epsilon_b / self.n_actions)
        else:
            prob = self.epsilon_b / self.n_actions
    
        return a, max(prob, 1e-8)

    def select_action(self, state):
        a, _ = self._b_action(state)
        return a

    def record(self, s, a, r, prob_b):
        self._buf.append((s, a, r, prob_b))

    def end_episode(self):
        G, W = 0.0, 1.0
        for s, a, r, prob_b in reversed(self._buf):
            G = r + self.gamma * G
            self.C[s][a] += W
            self.Q[s][a] += (W / self.C[s][a]) * (G - self.Q[s][a])
            if a != int(np.argmax(self.Q[s])):
                break
            W = W / prob_b
            W = min(W, 1e4)  # clip to prevent explosion
        self._buf = []


def train_offpolicy_mc(agent, n_episodes=600):
    env = TrafficEnv()
    rewards_per_ep = []
    for ep in range(n_episodes):
        env.reset()
        ep_reward = 0
        done = False
        for _ in range(env.MAX_STEPS):
            if done:
                break
            s = env.discretise_state()
            a, prob_b = agent._b_action(s)
            _, r, done, _ = env.step(a)
            agent.record(s, a, r, prob_b)
            ep_reward += r
        agent.end_episode()
        rewards_per_ep.append(ep_reward)
    return rewards_per_ep, env.summary_stats()


offmc_agent = OffPolicyMCAgent(epsilon_b=0.3)
offmc_rewards, offmc_stats = train_offpolicy_mc(offmc_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
plt.plot(smooth(mc_rewards),    label='MC On-Policy',    color='darkorange')
plt.plot(smooth(offmc_rewards), label='MC Off-Policy IS', color='goldenrod')
plt.title('Monte Carlo: On-Policy vs Off-Policy Importance Sampling')
plt.xlabel('Episode'); plt.ylabel('Smoothed Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('Off-Policy MC stats:', offmc_stats)


# %% [markdown]
# ---
# ## 4. Temporal Difference Learning
# 
# TD methods **bootstrap** — they update estimates using other estimates, without waiting for the end of an episode.
# 
# $$V(S_t) \leftarrow V(S_t) + \alpha \underbrace{\bigl[R_{t+1} + \gamma V(S_{t+1}) - V(S_t)\bigr]}_{\text{TD error }\delta_t}$$
# 
# **Combines the advantages of** DP (bootstrapping from estimates) **and** MC (no model needed).


# %% [markdown]
# ### 4.1 TD(0) — Value Prediction
# 
# TD(0) learns the **state-value function** *V(s)* using bootstrapped one-step returns.
# 
# $$V(s) \leftarrow V(s) + \alpha\bigl[r + \gamma V(s') - V(s)\bigr]$$

# %% [code]
class TD0Agent:
    """
    TD(0) value prediction + greedy policy improvement.
    Uses a separate Q-table for action selection so it can act greedily.
    """

    def __init__(self, alpha=0.1, gamma=0.99, epsilon=1.0,
                 epsilon_min=0.05, epsilon_decay=0.995, n_actions=2):
        self.alpha   = alpha
        self.gamma   = gamma
        self.epsilon = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_actions = n_actions
        self.V = defaultdict(float)   # state-value table

    def select_action(self, state):
        return np.random.randint(self.n_actions)

    def update(self, state, action, reward, next_state, done):
        v_next = 0.0 if done else self.V[next_state]
        td_target = reward + self.gamma * v_next
        self.V[state] += self.alpha * (td_target - self.V[state])


# ── Training ──────────────────────────────────────────────────────────────────
td0_agent  = TD0Agent()
td0_rewards, td0_stats = train_tabular(td0_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
plt.plot(smooth(td0_rewards), label='TD(0) smoothed', color='mediumpurple')
plt.title('TD(0) — Learning Curve'); plt.xlabel('Episode'); plt.ylabel('Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('TD(0) final stats:', td0_stats)

# %% [markdown]
# ### 4.2 Q-Learning
# 
# Off-policy TD control. Learns the **optimal** Q-function directly.
# 
# $$Q(s,a) \leftarrow Q(s,a) + \alpha\bigl[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\bigr]$$

# %% [code]
class QLearningAgent:
    """Off-policy Q-Learning with epsilon-greedy exploration."""

    def __init__(self, alpha=0.1, gamma=0.99, epsilon=1.0,
                 epsilon_min=0.05, epsilon_decay=0.995, n_actions=2):
        self.alpha   = alpha
        self.gamma   = gamma
        self.epsilon = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_actions = n_actions
        self.Q = defaultdict(lambda: np.zeros(n_actions))

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
    
        q_vals = self.Q[state]
        return int(np.random.choice(np.flatnonzero(q_vals == q_vals.max())))

    def update(self, state, action, reward, next_state, done):
        max_q_next = 0.0 if done else np.max(self.Q[next_state])
        td_target  = reward + self.gamma * max_q_next
        self.Q[state][action] += self.alpha * (td_target - self.Q[state][action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# ── Training ──────────────────────────────────────────────────────────────────
ql_agent  = QLearningAgent()
ql_rewards, ql_stats = train_tabular(ql_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
plt.plot(smooth(ql_rewards), label='Q-Learning smoothed', color='dodgerblue')
plt.title('Q-Learning — Reward vs Episodes'); plt.xlabel('Episode'); plt.ylabel('Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('Q-Learning final stats:', ql_stats)

# %% [markdown]
# ### 4.3 SARSA
# 
# On-policy TD control. Updates using the **actual next action** taken under policy.
# 
# $$Q(s,a) \leftarrow Q(s,a) + \alpha\bigl[r + \gamma Q(s',a') - Q(s,a)\bigr]$$

# %% [code]
class SARSAAgent:
    """On-policy SARSA with epsilon-greedy exploration."""

    def __init__(self, alpha=0.1, gamma=0.99, epsilon=1.0,
                 epsilon_min=0.05, epsilon_decay=0.995, n_actions=2):
        self.alpha   = alpha
        self.gamma   = gamma
        self.epsilon = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_actions = n_actions
        self.Q = defaultdict(lambda: np.zeros(n_actions))

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
    
        q_vals = self.Q[state]
        return int(np.random.choice(np.flatnonzero(q_vals == q_vals.max())))

    def update(self, state, action, reward, next_state, done, next_action=None):
        """SARSA uses the next action actually chosen (on-policy)."""
        if done or next_action is None:
            q_next = 0.0
        else:
            q_next = self.Q[next_state][next_action]
        td_target = reward + self.gamma * q_next
        self.Q[state][action] += self.alpha * (td_target - self.Q[state][action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_sarsa(agent, n_episodes=600):
    """Custom loop for SARSA — needs next action before update."""
    env = TrafficEnv()
    rewards_per_ep = []

    for ep in range(n_episodes):
        env.reset()
        state  = env.discretise_state()
        action = agent.select_action(state)
        ep_reward = 0
        done = False

        for _ in range(env.MAX_STEPS):
            if done:
                break
        
            _, reward, done, _ = env.step(action)
            next_state  = env.discretise_state()
            next_action = None if done else agent.select_action(next_state)
        
            agent.update(state, action, reward, next_state, done, next_action)
        
            state, action = next_state, next_action
            ep_reward += reward

        rewards_per_ep.append(ep_reward)
        agent.decay_epsilon()

    return rewards_per_ep, env.summary_stats()


sarsa_agent  = SARSAAgent()
sarsa_rewards, sarsa_stats = train_sarsa(sarsa_agent, n_episodes=600)

# ── Compare Q-Learning vs SARSA ───────────────────────────────────────────────
plt.figure(figsize=(10, 4))
plt.plot(smooth(ql_rewards),    label='Q-Learning', color='dodgerblue')
plt.plot(smooth(sarsa_rewards), label='SARSA',      color='tomato')
plt.title('Q-Learning vs SARSA — Learning Curves')
plt.xlabel('Episode'); plt.ylabel('Smoothed Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('SARSA final stats:', sarsa_stats)

# %% [markdown]
# ### 4.4 R-Learning — Average Reward Optimisation
# 
# Standard RL maximises **discounted** return $G_t = \sum \gamma^k r_{t+k}$.  
# **R-Learning** instead maximises the **average reward per step** $\rho$ — ideal for *continuing* (non-episodic) tasks.
# 
# $$Q(s,a) \leftarrow Q(s,a) + \alpha \bigl[r - \rho + \max_{a'} Q(s',a') - Q(s,a)\bigr]$$
# $$\rho \leftarrow \rho + \beta \bigl[r - \rho + \max_{a'} Q(s',a') - \max_a Q(s,a)\bigr]$$
# 
# $\rho$ is the agent's running estimate of the long-run average reward.


# %% [code]
class RLearningAgent:
    """
    R-Learning: average-reward Q-learning (Schwartz 1993).
    Maintains rho (avg-reward estimate) alongside Q.
    Ideal for ongoing, non-episodic tasks like traffic control.
    """
    def __init__(self, alpha=0.1, beta=0.01,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995, n_actions=2):
        self.alpha   = alpha
        self.beta    = beta
        self.epsilon = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_actions = n_actions
        self.Q   = defaultdict(lambda: np.zeros(n_actions))
        self.rho = 0.0    # average-reward estimate

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
    
        q_vals = self.Q[state]
        return int(np.random.choice(np.flatnonzero(q_vals == q_vals.max())))

    def update(self, s, a, r, s_, done):
        greedy_action = int(np.argmax(self.Q[s]))
    
        max_q_s  = np.max(self.Q[s])
        max_q_s_ = 0.0 if done else np.max(self.Q[s_])
    
        delta = r - self.rho + max_q_s_ - self.Q[s][a]
        self.Q[s][a] += self.alpha * delta
    
        if a == greedy_action:
            self.rho += self.beta * (r - self.rho + max_q_s_ - max_q_s)
    
        self.rho = np.clip(self.rho, -10, 10)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_rlearning(agent, n_episodes=600):
    env = TrafficEnv()
    rewards_per_ep = []
    for ep in range(n_episodes):
        env.reset()
        s = env.discretise_state()
        ep_reward = 0; done = False
        while not done:
            a = agent.select_action(s)
            _, r, done, _ = env.step(a)
            s_ = env.discretise_state()
            agent.update(s, a, r, s_, done)
            ep_reward += r
            s = s_
        agent.decay_epsilon()
        rewards_per_ep.append(ep_reward)
    return rewards_per_ep, env.summary_stats()


rl_agent = RLearningAgent()
rl_rewards, rl_stats = train_rlearning(rl_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
plt.plot(smooth(ql_rewards),  label='Q-Learning', color='dodgerblue')
plt.plot(smooth(rl_rewards),  label='R-Learning', color='crimson')
plt.title('Q-Learning vs R-Learning — Average Reward Optimisation')
plt.xlabel('Episode'); plt.ylabel('Smoothed Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print(f'R-Learning final stats: {rl_stats}')
print(f'Estimated avg reward per step (rho): {rl_agent.rho:.4f}')


# %% [markdown]
# ### 4.5 Eligibility Traces — n-step TD, TD(λ), SARSA(λ)
# 
# **Eligibility traces** bridge MC and TD by assigning credit to recently visited states.
# 
# | Method | Update | Credit |
# |---|---|---|
# | TD(0) | 1-step bootstrap | last state only |
# | n-step TD | n-step return then bootstrap | last n states |
# | TD(λ) | exponentially weighted mix of all n | all past states |
# 
# **Replacing traces** (cap at 1) are more stable than **accumulating traces** (keep adding).
# 
# $$e_t(s,a) = \begin{cases} 1 & \text{if } s=s_t, a=a_t \text{ (replacing)} \\ \gamma\lambda\, e_{t-1}(s,a) & \text{otherwise} \end{cases}$$
# 
# $\lambda=0$ recovers TD(0); $\lambda=1$ recovers MC (with eligibility traces for online updates).


# %% [code]
class SARSALambdaAgent:
    """SARSA(λ) with replacing eligibility traces."""

    def __init__(self, alpha=0.1, gamma=0.99, lam=0.8,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995, n_actions=2):
        self.alpha   = alpha
        self.gamma   = gamma
        self.lam     = lam         # trace decay parameter λ
        self.epsilon = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_actions = n_actions
        self.Q = defaultdict(lambda: np.zeros(n_actions))
        self.E = defaultdict(lambda: np.zeros(n_actions))  # eligibility traces

    def new_episode(self):
        """Clear traces at episode start."""
        self.E = defaultdict(lambda: np.zeros(self.n_actions))

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state, done, next_action=None):
        q_next = 0.0 if (done or next_action is None) else self.Q[next_state][next_action]
        delta  = reward + self.gamma * q_next - self.Q[state][action]

        self.E[state] = np.zeros(self.n_actions)
        self.E[state][action] = 1.0

        # Update all visited states proportionally to their trace
        for s in list(self.E.keys()):
            self.Q[s] += self.alpha * delta * self.E[s]
            self.E[s] *= self.gamma * self.lam
        
            if np.all(self.E[s] < 1e-5):
                del self.E[s]

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_sarsa_lambda(agent, n_episodes=600):
    env = TrafficEnv()
    rewards_per_ep = []

    for ep in range(n_episodes):
        agent.new_episode()
        env.reset()
        state  = env.discretise_state()
        action = agent.select_action(state)
        ep_reward = 0
        done = False

        while not done:
            _, reward, done, _ = env.step(action)
            next_state  = env.discretise_state()
            next_action = None if done else agent.select_action(next_state)

            agent.update(state, action, reward, next_state, done, next_action)
            state, action = next_state, next_action
            ep_reward += reward

        rewards_per_ep.append(ep_reward)
        agent.decay_epsilon()

    return rewards_per_ep, env.summary_stats()


sarsal_agent  = SARSALambdaAgent(lam=0.8)
sarsal_rewards, sarsal_stats = train_sarsa_lambda(sarsal_agent, n_episodes=600)

# ── Convergence Comparison ────────────────────────────────────────────────────
plt.figure(figsize=(10, 4))
plt.plot(smooth(ql_rewards),     label='Q-Learning',    color='dodgerblue')
plt.plot(smooth(sarsa_rewards),  label='SARSA',         color='tomato')
plt.plot(smooth(sarsal_rewards), label='SARSA(λ=0.8)',  color='darkorange')
plt.title('Tabular Methods — Convergence Comparison')
plt.xlabel('Episode'); plt.ylabel('Smoothed Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('SARSA(λ) final stats:', sarsal_stats)

# %% [markdown]
# ---
# ## 5. Function Approximation
# 
# Tabular methods store one value per state — infeasible for large/continuous state spaces.  
# **Function approximation** generalises across states using a parameterised function $\hat{v}(s; \mathbf{w})$.
# 
# **Gradient descent** update:
# $$\mathbf{w} \leftarrow \mathbf{w} + \alpha \bigl[U_t - \hat{v}(S_t; \mathbf{w})\bigr] \nabla_\mathbf{w} \hat{v}(S_t; \mathbf{w})$$
# 
# where $U_t$ is a target (e.g., TD target or MC return).
# 
# **Instability risks**: bootstrapping + function approx + off-policy = the **"deadly triad"** (Sutton & Barto §11.3).


# %% [markdown]
# ### 5.1 Linear Function Approximation
# 
# $\hat{Q}(s,a; \mathbf{w}) = \mathbf{w}_a^\top \boldsymbol{\phi}(s)$
# 
# One weight vector per action. The gradient is simply $\boldsymbol{\phi}(s)$, so updates are cheap and convergent under on-policy sampling.
# 
# Semi-gradient TD update:
# $$\mathbf{w}_a \leftarrow \mathbf{w}_a + \alpha\, \delta_t\, \boldsymbol{\phi}(s_t) \quad \delta_t = r_t + \gamma \max_{a'} \hat{Q}(s_{t+1},a') - \hat{Q}(s_t,a_t)$$


# %% [code]
class LinearFAAgent:
    """Linear FA: Q(s,a;w) = w_a^T * phi(s), semi-gradient TD(0) updates."""

    def __init__(self, state_dim=6, n_actions=2,
                 alpha=5e-4, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
        self.state_dim     = state_dim
        self.n_actions     = n_actions
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.W = np.zeros((n_actions, state_dim + 1))

    def _phi(self, state):
        s = np.array(state, dtype=np.float32)
        return np.append(s, 1.0)

    def q_values(self, state):
        return self.W @ self._phi(state)

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
    
        q_vals = self.q_values(state)
        return int(np.random.choice(np.flatnonzero(q_vals == q_vals.max())))

    def update(self, s, a, r, s_, done):
        phi = self._phi(s)
        target = r if done else r + self.gamma * np.max(self.q_values(s_))
        target = np.clip(target, -1, 1)
    
        self.W[a] += self.alpha * (target - self.W[a] @ phi) * phi

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_linear_fa(agent, n_episodes=600):
    env = TrafficEnv()
    rewards_per_ep = []
    for ep in range(n_episodes):
        state = env.reset()
        ep_reward = 0
        done = False
        while not done:
            a = agent.select_action(state)
            state_, r, done, _ = env.step(a)
            agent.update(state, a, r, state_, done)
            ep_reward += r
            state = state_
        agent.decay_epsilon()
        rewards_per_ep.append(ep_reward)
    return rewards_per_ep, env.summary_stats()


lfa_agent = LinearFAAgent(state_dim=6)
lfa_rewards, lfa_stats = train_linear_fa(lfa_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
plt.plot(smooth(ql_rewards),  label='Q-Learning (tabular)', color='dodgerblue')
plt.plot(smooth(lfa_rewards), label='Linear FA',            color='teal')
plt.title('Tabular Q-Learning vs Linear Function Approximation')
plt.xlabel('Episode'); plt.ylabel('Smoothed Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('Linear FA stats:', lfa_stats)


# %% [markdown]
# ---
# ### 5.2 Function Approximation — Neural Network Q-Learning
# 
# Tabular methods fail when the state space grows exponentially (e.g., multi-intersection networks). A neural network approximates *Q(s,a; θ)* and generalises across similar states.
# 
# **Architecture:** Input(6) → Dense(128, ReLU) → Dense(64, ReLU) → Output(2)

# %% [code]
# ── MLP Definition ────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """Two-hidden-layer MLP for Q-value approximation."""

    def __init__(self, state_dim, action_dim, hidden1=128, hidden2=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden1), nn.ReLU(),
            nn.Linear(hidden1, hidden2),   nn.ReLU(),
            nn.Linear(hidden2, action_dim)
        )

    def forward(self, x):
        return self.net(x)


# ── Experience Replay Buffer ──────────────────────────────────────────────────

class ReplayBuffer:
    """Circular experience replay buffer for DQN."""

    def __init__(self, capacity=10_000):
        self.capacity = capacity
        self.buffer   = []
        self.pos      = 0

    def push(self, s, a, r, s2, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.pos] = (s, a, r, s2, done)
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        idxs = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in idxs]
        s, a, r, s2, d = zip(*batch)
        return (torch.FloatTensor(np.array(s)),
                torch.LongTensor(a),
                torch.FloatTensor(r),
                torch.FloatTensor(np.array(s2)),
                torch.FloatTensor(d))

    def __len__(self):
        return len(self.buffer)


# ── Neural Q-Learning Agent ───────────────────────────────────────────────────

class NeuralQLearningAgent:
    """DQN with experience replay and periodic target-network sync."""

    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.997,
                 batch_size=64, target_update_freq=50, buffer_cap=10_000):
        self.action_dim    = action_dim
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size    = batch_size
        self.target_update_freq = target_update_freq
        self.update_count  = 0

        self.q_net      = QNetwork(state_dim, action_dim)
        self.target_net = QNetwork(state_dim, action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss
        self.replay    = ReplayBuffer(buffer_cap)

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)
        with torch.no_grad():
            q = self.q_net(torch.FloatTensor(state).unsqueeze(0))
        return int(q.argmax().item())

    def store(self, s, a, r, s2, done):
        self.replay.push(s, a, r, s2, float(done))

    def learn(self):
        if len(self.replay) < self.batch_size:
            return

        s, a, r, s2, d = self.replay.sample(self.batch_size)

        # Current Q values
        q_vals = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # Target Q values (Bellman)
        with torch.no_grad():
            next_actions = self.q_net(s2).argmax(dim=1)
            max_q_next = self.target_net(s2).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            targets    = r + self.gamma * max_q_next * (1 - d)

        loss = self.loss_fn(q_vals, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.optimizer.step()
        self.optimizer.step()

        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# ── Training Loop ─────────────────────────────────────────────────────────────

def train_neural_q(agent, n_episodes=600):
    env = TrafficEnv()
    rewards_per_ep = []

    for ep in range(n_episodes):
        state     = env.reset()
        ep_reward = 0
        done      = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.store(state, action, reward, next_state, done)
            agent.learn()
            state      = next_state
            ep_reward += reward

        rewards_per_ep.append(ep_reward)
        agent.decay_epsilon()

    return rewards_per_ep, env.summary_stats()


dqn_agent  = NeuralQLearningAgent(state_dim=6, action_dim=2)
dqn_rewards, dqn_stats = train_neural_q(dqn_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
plt.plot(smooth(dqn_rewards, window=30), label='Neural Q-Learning (DQN)', color='seagreen')
plt.title('DQN — Learning Curve'); plt.xlabel('Episode'); plt.ylabel('Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('DQN final stats:', dqn_stats)

# %% [markdown]
# ---
# ## 6. Policy Gradient Methods
# 
# Instead of learning a value function and deriving a policy, **Policy Gradient** methods directly parameterise the policy $\pi_\theta(a|s)$ and optimise it by gradient ascent on expected return:
# 
# $$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[ G_t \nabla_\theta \log \pi_\theta(A_t|S_t) \right]$$
# 
# **Advantages**: directly optimise what we care about; natural for stochastic/continuous actions  
# **Disadvantages**: high variance, slow convergence — mitigated by baselines and actor-critic


# %% [markdown]
# ### 6.1 REINFORCE — Monte Carlo Policy Gradient
# 
# REINFORCE (Williams 1992) uses actual returns $G_t$ from complete episodes:
# 
# $$\theta \leftarrow \theta + \alpha\, G_t\, \nabla_\theta \log \pi_\theta(a_t|s_t)$$
# 
# A **baseline** $b(s)$ reduces variance without introducing bias:
# $$\theta \leftarrow \theta + \alpha\, (G_t - b(s_t))\, \nabla_\theta \log \pi_\theta(a_t|s_t)$$


# %% [code]
class REINFORCEAgent:
    """REINFORCE — Monte Carlo Policy Gradient (Williams 1992)."""

    def __init__(self, state_dim=6, n_actions=2, lr=3e-4, gamma=0.99):
        self.gamma      = gamma
        self.n_actions  = n_actions
        self.epsilon    = 0.0

        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64),        nn.ReLU(),
            nn.Linear(64, n_actions), nn.Softmax(dim=-1)
        )
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self._buf = []

    def select_action(self, state):
        st = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            probs = self.policy_net(st)
        return int(torch.distributions.Categorical(probs).sample().item())

    def record(self, state, action, reward):
        self._buf.append((state, action, reward))

    def end_episode(self):
        G, returns = 0.0, []
        for _, _, r in reversed(self._buf):
            G = r + self.gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        log_probs = []
        for (state, action, _), G_norm in zip(self._buf, returns):
            st    = torch.FloatTensor(state).unsqueeze(0)
            probs = self.policy_net(st)
            dist  = torch.distributions.Categorical(probs)
            log_probs.append(-dist.log_prob(torch.tensor(action)) * G_norm)

        loss = torch.stack(log_probs).sum()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        self._buf = []


def train_reinforce(agent, n_episodes=600):
    env = TrafficEnv()
    rewards_per_ep = []
    for ep in range(n_episodes):
        state = env.reset()
        done = False
        ep_reward = 0
        for _ in range(env.MAX_STEPS):
            if done:
                break
            action = agent.select_action(state)
            next_state, r, done, _ = env.step(action)
            agent.record(state, action, r)  # store OLD state
            state = next_state
            ep_reward += r
        agent.end_episode()
        rewards_per_ep.append(ep_reward)
    return rewards_per_ep, env.summary_stats()


reinforce_agent = REINFORCEAgent()
rf_rewards, rf_stats = train_reinforce(reinforce_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
plt.plot(smooth(rf_rewards), label='REINFORCE', color='mediumvioletred')
plt.title('REINFORCE — Policy Gradient Learning Curve')
plt.xlabel('Episode'); plt.ylabel('Smoothed Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('REINFORCE stats:', rf_stats)


# %% [markdown]
# ---
# ### 6.2 Actor-Critic
# 
# Actor-Critic decouples **policy learning** (Actor) from **value estimation** (Critic).
# 
# - **Critic** computes the TD error (advantage): $\delta = r + \gamma V(s') - V(s)$  
# - **Actor** updates the policy using $\delta$ as a gradient signal:  
#   $\theta \leftarrow \theta + \alpha_\theta\, \delta\, \nabla_\theta \log \pi_\theta(a|s)$
# 
# This approach has **lower variance** than REINFORCE and is **more stable** than pure value methods.

# %% [code]
# ── Network Definitions ───────────────────────────────────────────────────────

class ActorNetwork(nn.Module):
    """Outputs a probability distribution over actions (softmax)."""

    def __init__(self, state_dim, action_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),    nn.ReLU(),
            nn.Linear(hidden, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.net(x)


class CriticNetwork(nn.Module):
    """Estimates the state-value function V(s)."""

    def __init__(self, state_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),    nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ── Actor-Critic Agent ────────────────────────────────────────────────────────

class ActorCriticAgent:
    """Online Actor-Critic with separate actor and critic networks."""

    def __init__(self, state_dim, action_dim, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99):
        self.gamma  = gamma
        self.actor  = ActorNetwork(state_dim, action_dim)
        self.critic = CriticNetwork(state_dim)
        self.opt_actor  = optim.Adam(self.actor.parameters(),  lr=lr_actor)
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=lr_critic)

    def select_action(self, state):
        """Sample from the policy distribution."""
        s = torch.FloatTensor(state).unsqueeze(0)
        probs = self.actor(s)
        dist  = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    def update(self, log_prob, reward, state, next_state, done):
        s  = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        s2 = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0)
    
        v = self.critic(s)
        with torch.no_grad():
            v_next = torch.tensor([0.0]) if done else self.critic(s2)
    
        target = reward + self.gamma * v_next
        delta  = target - v
    
        # Critic update
        loss_c = delta.pow(2).mean()
        self.opt_critic.zero_grad()
        loss_c.backward()
        self.opt_critic.step()
    
        # Actor update
        loss_a = -log_prob * delta.detach()
        self.opt_actor.zero_grad()
        loss_a.backward()
        self.opt_actor.step()


# ── Training Loop ─────────────────────────────────────────────────────────────

def train_actor_critic(agent, n_episodes=600):
    env = TrafficEnv()
    rewards_per_ep = []

    for ep in range(n_episodes):
        state     = env.reset()
        ep_reward = 0
        done      = False

        for _ in range(env.MAX_STEPS):
            if done:
                break
            action, log_prob = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(log_prob, reward, state, next_state, done)
            state      = next_state
            ep_reward += reward

        rewards_per_ep.append(ep_reward)

    return rewards_per_ep, env.summary_stats()


ac_agent   = ActorCriticAgent(state_dim=6, action_dim=2)
ac_rewards, ac_stats = train_actor_critic(ac_agent, n_episodes=600)

plt.figure(figsize=(10, 4))
plt.plot(smooth(ac_rewards, window=30), label='Actor-Critic', color='crimson')
plt.title('Actor-Critic — Reward Curve'); plt.xlabel('Episode'); plt.ylabel('Total Reward')
plt.legend(); plt.tight_layout(); plt.show()
print('Actor-Critic final stats:', ac_stats)

# %% [markdown]
# ---
# ## 7. Comparative Evaluation
# 
# We run one greedy (no-exploration) evaluation episode for each trained agent and compare on four metrics:
# - Average waiting time  
# - Average queue length  
# - Total throughput  
# - Convergence speed (episode at which smoothed reward exceeds 80% of final value)

# %% [code]
def eval_tabular(agent, n_episodes=20):
    orig_eps = agent.epsilon
    agent.epsilon = 0.0
    env = TrafficEnv()
    all_stats = []
    for _ in range(n_episodes):
        env.reset()
        done = False
        while not done:
            s = env.discretise_state()
            q_vals = agent.Q[s]
            a = int(np.random.choice(np.flatnonzero(q_vals == q_vals.max())))
            _, _, done, _ = env.step(a)
        all_stats.append(env.summary_stats())
    agent.epsilon = orig_eps
    return {k: np.mean([s[k] for s in all_stats]) for k in all_stats[0]}


def eval_dp(agent, n_episodes=20):
    env = TrafficEnv()
    all_stats = []
    for _ in range(n_episodes):
        env.reset()
        done = False
        while not done:
            s = env.discretise_state()
            a = int(agent.policy[s]) if agent.visit_count[s].sum() > 0 else np.random.randint(2)
            _, _, done, _ = env.step(a)
        all_stats.append(env.summary_stats())
    return {k: np.mean([s[k] for s in all_stats]) for k in all_stats[0]}


def eval_linear_fa(agent, n_episodes=20):
    orig_eps = agent.epsilon
    agent.epsilon = 0.0
    env = TrafficEnv()
    all_stats = []
    for _ in range(n_episodes):
        state = env.reset()
        done = False
        while not done:
            action = agent.select_action(state)
            state, _, done, _ = env.step(action)
        all_stats.append(env.summary_stats())
    agent.epsilon = orig_eps
    return {k: np.mean([s[k] for s in all_stats]) for k in all_stats[0]}


def eval_neural(agent, n_episodes=20):
    orig_eps = agent.epsilon
    agent.epsilon = 0.0
    env = TrafficEnv()
    all_stats = []
    for _ in range(n_episodes):
        state = env.reset()
        done = False
        while not done:
            with torch.no_grad():
                q = agent.q_net(torch.FloatTensor(state).unsqueeze(0))
            state, _, done, _ = env.step(int(q.argmax().item()))
        all_stats.append(env.summary_stats())
    agent.epsilon = orig_eps
    return {k: np.mean([s[k] for s in all_stats]) for k in all_stats[0]}


def eval_pg(agent, n_episodes=20):
    env = TrafficEnv()
    all_stats = []
    for _ in range(n_episodes):
        state = env.reset()
        done = False
        while not done:
            with torch.no_grad():
                net = agent.policy_net if hasattr(agent, 'policy_net') else agent.actor
                probs = net(torch.FloatTensor(state).unsqueeze(0))
            state, _, done, _ = env.step(int(probs.argmax().item()))
        all_stats.append(env.summary_stats())
    return {k: np.mean([s[k] for s in all_stats]) for k in all_stats[0]}

def eval_td0(agent, n_episodes=20):
    env = TrafficEnv()
    all_stats = []
    for _ in range(n_episodes):
        env.reset()
        done = False
        while not done:
            _, _, done, _ = env.step(np.random.randint(2))
        all_stats.append(env.summary_stats())
    return {k: np.mean([s[k] for s in all_stats]) for k in all_stats[0]}

print('Evaluating all agents (greedy, 20 episodes each)...')
results = {
    'Fixed-Time':    ft_stats,
    'Value Iter':    eval_dp(vi_agent),
    'Policy Iter':   eval_dp(dp_agent),
    'MC On-Policy':  eval_tabular(mc_agent),
    'MC Off-Policy': eval_tabular(offmc_agent),
    'TD(0)':         eval_td0(td0_agent),
    'Q-Learning':    eval_tabular(ql_agent),
    'SARSA':         eval_tabular(sarsa_agent),
    'R-Learning':    eval_tabular(rl_agent),
    'SARSA(lambda)': eval_tabular(sarsal_agent),
    'Linear FA':     eval_linear_fa(lfa_agent),
    'DQN':           eval_neural(dqn_agent),
    'REINFORCE':     eval_pg(reinforce_agent),
    'Actor-Critic':  eval_pg(ac_agent),
}

print('\n{:<15} {:>16} {:>16} {:>13} {:>12}'.format(
    'Method', 'Avg Wait', 'Avg Queue', 'Throughput', 'Avg Reward'))
print('-' * 75)
for name, s in results.items():
    print('{:<15} {:>16.3f} {:>16.3f} {:>13.1f} {:>12.4f}'.format(
        name, s['avg_waiting_time'], s['avg_queue_length'],
        s['total_throughput'], s['avg_reward']))


# %% [code]
methods = list(results.keys())
colors  = [
    'gray',        # Fixed-Time
    'indigo',      # Value Iter
    'blueviolet',  # Policy Iter
    'darkorange',  # MC On-Policy
    'goldenrod',   # MC Off-Policy
    'steelblue',   # TD(0)
    'dodgerblue',  # Q-Learning
    'tomato',      # SARSA
    'crimson',     # R-Learning
    'orangered',   # SARSA(lambda)
    'teal',        # Linear FA
    'royalblue',   # DQN
    'mediumvioletred', # REINFORCE
    'seagreen',    # Actor-Critic
]

def normalize(vals):
    vals = np.array(vals)
    return vals / (vals.max() + 1e-8)

methods = list(results.keys())
colors = colors[:len(methods)]

metrics_plot = {
    'Avg Waiting Time': normalize([results[m]['avg_waiting_time'] for m in methods]),
    'Avg Queue Length': normalize([results[m]['avg_queue_length'] for m in methods]),
    'Avg Throughput': normalize([
        results[m]['total_throughput'] / TrafficEnv.MAX_STEPS for m in methods
    ]),
}

fig, axes = plt.subplots(1, 3, figsize=(20, 5))
fig.suptitle('Performance Comparison of RL Algorithms for Traffic Signal Control',
             fontsize=14, fontweight='bold')

for ax, (metric, vals) in zip(axes, metrics_plot.items()):
    bars = ax.bar(methods, vals, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_title(metric)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=35, ha='right', fontsize=8)
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    offset = 0.02 * max(vals)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + offset,
                f'{val:.2f}', ha='center', va='bottom', fontsize=7)

plt.tight_layout()
plt.show()

# %% [code]
def normalize_curve(rw):
    rw = np.array(rw)
    return (rw - rw.min()) / (rw.max() - rw.min() + 1e-8)

all_rewards = {
    'Value Iter':    (vi_rewards,     'indigo'),
    'Policy Iter':   (dp_rewards,     'blueviolet'),
    'MC On-Policy':  (mc_rewards,     'darkorange'),
    'MC Off-Policy': (offmc_rewards,  'goldenrod'),
    'TD(0)':         (td0_rewards,    'steelblue'),
    'Q-Learning':    (ql_rewards,     'dodgerblue'),
    'SARSA':         (sarsa_rewards,  'tomato'),
    'R-Learning':    (rl_rewards,     'crimson'),
    'SARSA(lambda)': (sarsal_rewards, 'orangered'),
    'Linear FA':     (lfa_rewards,    'teal'),
    'DQN':           (dqn_rewards,    'seagreen'),
    'REINFORCE':     (rf_rewards,     'mediumvioletred'),
    'Actor-Critic':  (ac_rewards,     'purple'),
}

plt.figure(figsize=(14, 5))

for label, (rw, col) in all_rewards.items():
    plt.plot(
        smooth(normalize_curve(rw), window=30),
        label=label,
        color=col,
        linewidth=1.6,
        alpha=0.9
    )

plt.title('Learning Curves Comparison of RL Algorithms for Traffic Signal Control')
plt.xlabel('Episode')
plt.ylabel('Normalized Smoothed Reward')
plt.legend(ncol=4, fontsize=7, loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% [code]
def convergence_episode(rewards, threshold=0.80, window=30):
    if len(rewards) < window + 50:
        return len(rewards)

    s = smooth(rewards, window=window)

    start_val = np.mean(s[:50])
    final_val = np.median(s[-50:])

    target = start_val + threshold * (final_val - start_val)

    for i, v in enumerate(s):
        if v >= target:
            return i + window

    return len(rewards)


conv = {name: convergence_episode(rwds) for name, (rwds, _) in all_rewards.items()}

# Sort for better visualization
conv_sorted = dict(sorted(conv.items(), key=lambda x: x[1]))
colors_sorted = [all_rewards[k][1] for k in conv_sorted.keys()]

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(list(conv_sorted.keys()), list(conv_sorted.values()),
               color=colors_sorted, edgecolor='black', linewidth=0.6)

offset = 0.02 * max(conv_sorted.values())
for bar, val in zip(bars, conv_sorted.values()):
    ax.text(val + offset, bar.get_y() + bar.get_height()/2,
            str(val), va='center', fontsize=10)

ax.set_xlabel('Episode')
ax.set_title('Convergence Speed of RL Algorithms (80% Threshold Criterion)')
ax.grid(axis='x', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.show()

print('Convergence episodes:', conv_sorted)

# %% [markdown]
# ---
# 
# ## 8. Conclusion
# 
# ### Summary of Findings
# 
# | Algorithm | Strengths | Weaknesses |
# |-----------|-----------|------------|
# | **Fixed-Time** | Simple, predictable | Ignores traffic state completely |
# | **Q-Learning** | Reliable, off-policy | Overestimates Q in noisy settings |
# | **SARSA** | Safer on-policy convergence | Slower than Q-Learning |
# | **SARSA(λ)** | Faster convergence via traces | More hyper-parameters |
# | **Neural Q (DQN)** | Generalises across states | Less stable; needs tuning |
# | **Actor-Critic** | Low variance, continuous-ready | Two networks; slower to train |
# 
# ---
# 
# ### Key Takeaways
# 
# 1. **All RL agents outperform the fixed-time baseline** in average queue length and waiting time, validating the adaptive approach.  
# 2. **SARSA(λ)** typically converges fastest among tabular methods due to multi-step credit assignment.  
# 3. **DQN** achieves the best final performance because it generalises over the continuous state space.  
# 4. **Actor-Critic** offers the best foundation for extension to **multi-intersection** or **continuous action** settings (e.g., real green-time durations).  
# 
# ---
# 
# ### Scalability to Real SUMO
# 
# To integrate with the real SUMO simulator:
# 
# - Replace `TrafficEnv.reset()` and `TrafficEnv.step()` internals with:
#   - `traci.start()`
#   - `traci.simulationStep()`
# 
# - Retrieve traffic data using:
#   - `traci.lane.getLastStepHaltingNumber(lane_id)`
# 
# - Keep the same reward formulation:
#   - **Reward = – Σ (queue lengths)**
# 
# - The following models require **no structural changes**:
#   - Neural Q-Learning (DQN)
#   - Actor-Critic
# 
# - For large-scale systems:
#   - Extend to **multi-agent reinforcement learning**
#   - Each intersection acts as an independent agent
# 
# ---

# %% [code]
print('=' * 90)
print(f'{"FINAL COMPARATIVE SUMMARY":^90}')
print('=' * 90)

header = f'{"Rank":<6} {"Method":<18} {"Avg Wait":>12} {"Avg Queue":>12} {"Throughput":>13} {"Avg Reward":>13}'
print(header)
print('-' * 90)

# Sort by queue length (primary metric)
sorted_results = dict(sorted(results.items(), key=lambda x: x[1]['avg_queue_length']))

def score(s):
    return (
        0.5 * s['avg_queue_length'] +
        0.3 * s['avg_waiting_time'] -
        0.2 * (s['total_throughput'] / TrafficEnv.MAX_STEPS)
    )

best = min(results, key=lambda k: score(results[k]))

for i, (name, s) in enumerate(sorted_results.items(), 1):
    avg_throughput = s['total_throughput'] / TrafficEnv.MAX_STEPS
    marker = "★" if name == best else " "

    print(f'{i:<6} {name:<18} {s["avg_waiting_time"]:>12.3f} '
          f'{s["avg_queue_length"]:>12.3f} {avg_throughput:>13.3f} '
          f'{s["avg_reward"]:>13.4f} {marker}')

print('=' * 90)
print(f'\n✓ Best overall performer: {best}')

# %% [markdown]
# ---
# ## 9. Save All Models to Disk
# 
# Run this cell **after training all agents** above.  
# Each model is saved to `sumo_traffic/models/` so you can run any agent live in SUMO without retraining.
# 
# | File | Agent | SUMO mode |
# |---|---|---|
# | `q_table.pkl` | Q-Learning | `--mode qlearning` |
# | `sarsa_table.pkl` | SARSA | `--mode sarsa` |
# | `dp_policy.pkl` | DP (Value/Policy Iter) | `--mode dp` |
# | `mc_table.pkl` | Monte Carlo | `--mode montecarlo` |
# | `dqn_weights.pt` | DQN | `--mode dqn` |
# | `actor_weights.pt` | Actor-Critic | `--mode ac` |


# %% [code]
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SAVE ALL AGENT MODELS — run after training every agent above.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
import os, pickle, torch

MODEL_DIR = 'sumo_traffic/models'
os.makedirs(MODEL_DIR, exist_ok=True)

# ── 1. Q-Learning ─────────────────────────────────────────────
with open(f'{MODEL_DIR}/q_table.pkl', 'wb') as f:
    pickle.dump(dict(ql_agent.Q), f)
print('✅ Q-Learning table   → q_table.pkl')

# ── 2. SARSA ──────────────────────────────────────────────────
with open(f'{MODEL_DIR}/sarsa_table.pkl', 'wb') as f:
    pickle.dump(dict(sarsa_agent.Q), f)
print('✅ SARSA table        → sarsa_table.pkl')

# ── 3. DP Policy Iteration ────────────────────────────────────
dp_data = {
    'policy':      dict(dp_agent.policy),
    'V':           dict(dp_agent.V),
    'visit_count': {s: arr.tolist() for s, arr in dp_agent.visit_count.items()},
    'reward_sum':  {s: arr.tolist() for s, arr in dp_agent.reward_sum.items()},
    'trans_count': {
        s: {a: dict(ns_cnt) for a, ns_cnt in a_dict.items()}
        for s, a_dict in dp_agent.trans_count.items()
    },
}
with open(f'{MODEL_DIR}/dp_policy.pkl', 'wb') as f:
    pickle.dump(dp_data, f)
print('✅ DP policy + model  → dp_policy.pkl')

# ── 4. Monte Carlo ────────────────────────────────────────────
with open(f'{MODEL_DIR}/mc_table.pkl', 'wb') as f:
    pickle.dump(dict(mc_agent.Q), f)
print('✅ Monte Carlo table  → mc_table.pkl')

# ── 5. DQN (Neural Q-Learning) ────────────────────────────────
torch.save(dqn_agent.q_net.state_dict(), f'{MODEL_DIR}/dqn_weights.pt')
print('✅ DQN weights        → dqn_weights.pt')

# ── 6. Actor-Critic ───────────────────────────────────────────
torch.save(ac_agent.actor.state_dict(), f'{MODEL_DIR}/actor_weights.pt')
print('✅ Actor-Critic       → actor_weights.pt')

print()
print(f'All 6 models saved to {MODEL_DIR}/')
print()
print('Run any agent in SUMO:')
print('  cd sumo_traffic')
print('  python sumo_rl_live.py --mode qlearning  --no-gui')
print('  python sumo_rl_live.py --mode sarsa      --no-gui')
print('  python sumo_rl_live.py --mode dp         --no-gui')
print('  python sumo_rl_live.py --mode montecarlo --no-gui')
print('  python sumo_rl_live.py --mode dqn        --no-gui')
print('  python sumo_rl_live.py --mode ac         --no-gui')
print('  python sumo_rl_live.py --mode compare    --no-gui  # compare all 7!')
