import gymnasium as gym
import pygame
import time
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os

class CartPoleWithNoop(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode="human"):
        self.base = gym.make("CartPole-v1", render_mode=render_mode)
        self.action_space = spaces.Discrete(3)  # 0=noop, 1=left, 2=right
        self.observation_space = self.base.observation_space

    def reset(self, **kwargs):
        return self.base.reset(**kwargs)

    def step(self, action):
        if action == 0:
            # Advance one step with force = 0, instead of averaging two real steps
            x, x_dot, theta, theta_dot = self.base.unwrapped.state

            # Apply CartPole dynamics with 0 force
            gravity = self.base.unwrapped.gravity
            masscart = self.base.unwrapped.masscart
            masspole = self.base.unwrapped.masspole
            total_mass = masscart + masspole
            length = self.base.unwrapped.length  # actually half pole length
            polemass_length = masspole * length
            force = 0.0  # <--- noop, no force applied
            costheta = np.cos(theta)
            sintheta = np.sin(theta)

            temp = (
                               force + polemass_length * theta_dot ** 2 * sintheta) / total_mass
            thetaacc = (gravity * sintheta - costheta * temp) / (
                    length * (
                        4.0 / 3.0 - masspole * costheta ** 2 / total_mass)
            )
            xacc = temp - polemass_length * thetaacc * costheta / total_mass

            tau = self.base.unwrapped.tau
            x = x + tau * x_dot
            x_dot = x_dot + tau * xacc
            theta = theta + tau * theta_dot
            theta_dot = theta_dot + tau * thetaacc
            self.base.unwrapped.state = (x, x_dot, theta, theta_dot)

            # Compute termination
            terminated = bool(
                x < -self.base.unwrapped.x_threshold
                or x > self.base.unwrapped.x_threshold
                or theta < -self.base.unwrapped.theta_threshold_radians
                or theta > self.base.unwrapped.theta_threshold_radians
            )
            truncated = False  # let base handle max steps separately

            reward = 1.0
            obs = np.array(self.base.unwrapped.state, dtype=np.float32)
            return obs, reward, terminated, truncated, {}
        elif action == 1:
            return self.base.step(0)  # left
        elif action == 2:
            return self.base.step(1)  # right

    def render(self):
        return self.base.render()

    def close(self):
        self.base.close()


# --- Dataset for BC ---
class ExpertDataset(Dataset):
    def __init__(self, obs, acts):
        self.obs = obs.astype(np.float32)
        self.acts = acts.astype(np.int64)

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        return self.obs[idx], self.acts[idx]


# --- Policy Network ---
class PolicyNet(nn.Module):
    def __init__(self, obs_dim, hidden_dim=64, act_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim)
        )

    def forward(self, x):
        return self.net(x)

    def act(self, obs):
        with torch.no_grad():
            logits = self.forward(torch.tensor(obs, dtype=torch.float32))
            return torch.argmax(logits).item()


# --- Collect human demonstrations and append to previous ---
def collect_human_data(env, fps=20, n_episodes=3, save_file="human_demo_cartpole.npz", min_score=50):
    keys = {pygame.K_LEFT: 1, pygame.K_RIGHT: 2}

    # Load previous data if exists
    if os.path.exists(save_file):
        data = np.load(save_file, allow_pickle=True)
        all_obs = data['obs'].tolist()
        all_actions = data['acts'].tolist()
        scores = data['scores'].tolist()
        print(f"Loaded previous human demonstrations: {len(all_obs)} samples")
    else:
        all_obs, all_actions, scores = [], [], []
        print("No previous human demonstrations found. Starting fresh.")

    # Play new episodes
    for ep in range(n_episodes):
        ep_obs, ep_actions = [], []
        obs, info = env.reset()
        terminated = truncated = False
        total_reward = 0
        print(f"Episode {ep+1}: use LEFT/RIGHT arrows to control")

        while not (terminated or truncated):
            action = 0  # default noop
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    terminated, truncated = True, True
                elif event.type == pygame.KEYDOWN:
                    if event.key in keys:
                        action = keys[event.key]

            # only keep samples where action != 0
            if action != 0:
                ep_obs.append(obs)
                ep_actions.append(action)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if total_reward >= 500:
                truncated = True

            env.render()
            time.sleep(1.0 / fps)

        print(f"Human Episode {ep+1} reward = {total_reward}")
        time.sleep(2.0)

        # Keep only good episodes
        if total_reward >= min_score and len(ep_obs) > 0:
            print(f"✔ Keeping episode {ep+1}")
            all_obs.extend(ep_obs)
            all_actions.extend(ep_actions)
            scores.append(total_reward)
        else:
            print(f"✘ Dropping episode {ep+1} (score {total_reward} < {min_score} or only no-ops)")

    # Save updated dataset
    np.savez(save_file,
             obs=np.array(all_obs),
             acts=np.array(all_actions),
             scores=np.array(scores))
    print(f"Saved {len(all_obs)} total human samples to {save_file}")
    print("Human scores:", scores)
    print("Human average:", np.mean(scores) if scores else 0)
    return np.array(all_obs), np.array(all_actions), scores


# --- Train BC policy ---
def train_bc(obs, acts, epochs=20, batch_size=32, lr=1e-3):
    print(f"Training BC on {len(obs)} samples...")
    dataset = ExpertDataset(obs, acts)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = PolicyNet(obs_dim=obs.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        total_loss = 0
        for batch_obs, batch_acts in dataloader:
            logits = model(batch_obs)
            loss = criterion(logits, batch_acts)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_obs.size(0)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss / len(dataset):.4f}")

    return model


# --- Run trained BC policy ---
def run_trained_policy(env, policy, fps=20, n_episodes=3):
    bc_scores = []
    for ep in range(n_episodes):
        obs, info = env.reset()
        terminated = truncated = False
        total_reward = 0
        while not (terminated or truncated):
            action = policy.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            env.render()
            time.sleep(1.0 / fps)
        bc_scores.append(total_reward)
        print(f"BC Episode {ep+1} ended, total reward: {total_reward}")
    print("BC average reward:", np.mean(bc_scores))
    return bc_scores

def cleanup_dataset(save_file="human_demo_cartpole.npz", min_score=100):
    """Remove episodes with total reward < min_score from saved human demos."""
    if not os.path.exists(save_file):
        print("No dataset found to clean.")
        return

    data = np.load(save_file, allow_pickle=True)
    obs = data["obs"].tolist()
    acts = data["acts"].tolist()
    scores = data["scores"].tolist()

    print(f"Loaded {len(scores)} episodes from dataset.")

    new_obs, new_acts, new_scores = [], [], []
    idx = 0
    for score in scores:
        ep_len = int(score)
        ep_obs = obs[idx: idx + ep_len]
        ep_acts = acts[idx: idx + ep_len]
        idx += ep_len

        if score >= min_score:
            new_obs.extend(ep_obs)
            new_acts.extend(ep_acts)
            new_scores.append(score)
        else:
            print(f"✘ Dropping episode with score {score}")

    # Save back only good episodes
    np.savez(save_file,
             obs=np.array(new_obs),
             acts=np.array(new_acts),
             scores=np.array(new_scores))

    print(f"✔ Cleaned dataset: {len(new_scores)} episodes kept, {len(new_obs)} samples total.")

# --- Main ---
if __name__ == "__main__":
    env = CartPoleWithNoop(render_mode="human")

    # 1. Play and collect human demos
    obs, acts, human_scores = collect_human_data(env, fps=20, n_episodes=3)

    mask = acts != 0
    obs = obs[mask]
    acts = acts[mask]
    print(
        f"Filtered dataset: {len(obs)} samples kept (no-op actions removed).")

    cleanup_dataset("human_demo_cartpole.npz", min_score=100)

    # 2. Train behavior cloning policy
    policy = train_bc(obs, acts, epochs=50, batch_size=256)

    # 3. Run trained BC policy
    print("Running trained BC policy...")
    bc_scores = run_trained_policy(env, policy, fps=20, n_episodes=3)

    print("\nSummary:")
    print(f"Total human episodes: {len(human_scores)}, average reward: {np.mean(human_scores):.2f}")
    print(f"BC episodes: {len(bc_scores)}, average reward: {np.mean(bc_scores):.2f}")

    env.close()
    pygame.quit()
