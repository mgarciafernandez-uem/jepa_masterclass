import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# -----------------------------
# Reproducibility
# -----------------------------
SEED = 7
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# -----------------------------
# Two-room maze environment
# -----------------------------
class TwoRoomMaze:
	"""
	Gridworld with two rooms separated by a wall with one door.
	Observations are RGB images rendered from the grid.
	Actions: 0=up, 1=down, 2=left, 3=right, 4=stay
	"""

	def __init__(self, size: int = 9, max_steps: int = 80):
		assert size >= 7 and size % 2 == 1, "Use odd size >= 7"
		self.size = size
		self.max_steps = max_steps
		self.n_actions = 5
		self.action_to_delta = {
			0: (-1, 0),
			1: (1, 0),
			2: (0, -1),
			3: (0, 1),
			4: (0, 0),
		}
		self._build_static_map()
		self.agent = (1, 1)
		self.goal = (size - 2, size - 2)
		self.t = 0

	def _build_static_map(self):
		s = self.size
		self.wall = np.zeros((s, s), dtype=np.uint8)
		self.wall[0, :] = 1
		self.wall[-1, :] = 1
		self.wall[:, 0] = 1
		self.wall[:, -1] = 1

		mid = s // 2
		self.wall[:, mid] = 1
		door_row = s // 2
		self.wall[door_row, mid] = 0

	def _sample_free(self) -> Tuple[int, int]:
		while True:
			r = np.random.randint(1, self.size - 1)
			c = np.random.randint(1, self.size - 1)
			if self.wall[r, c] == 0:
				return (r, c)

	def reset(self):
		self.agent = self._sample_free()
		self.goal = self._sample_free()
		while self.goal == self.agent:
			self.goal = self._sample_free()
		self.t = 0
		return self.render()

	def step(self, action: int):
		dr, dc = self.action_to_delta[int(action)]
		nr, nc = self.agent[0] + dr, self.agent[1] + dc
		if self.wall[nr, nc] == 0:
			self.agent = (nr, nc)
		self.t += 1
		done = self.t >= self.max_steps or self.agent == self.goal
		reward = 1.0 if self.agent == self.goal else -0.01
		return self.render(), reward, done, {}

	def render(self, tile: int = 16) -> np.ndarray:
		s = self.size
		img = np.ones((s, s, 3), dtype=np.uint8) * 245
		img[self.wall == 1] = np.array([45, 45, 45], dtype=np.uint8)

		gr, gc = self.goal
		img[gr, gc] = np.array([220, 60, 60], dtype=np.uint8)

		ar, ac = self.agent
		img[ar, ac] = np.array([60, 100, 230], dtype=np.uint8)

		img = np.kron(img, np.ones((tile, tile, 1), dtype=np.uint8))
		return img


# -----------------------------
# Data generation
# -----------------------------
def to_tensor(frame: np.ndarray, size: int = 64) -> torch.Tensor:
	x = torch.from_numpy(frame).float() / 255.0  # HWC
	x = x.permute(2, 0, 1).unsqueeze(0)  # 1,C,H,W
	x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
	return x.squeeze(0)


def random_policy(action_dim: int) -> int:
	return np.random.randint(0, action_dim)


def collect_transitions(env: TwoRoomMaze, episodes: int = 700) -> List[Tuple[torch.Tensor, int, torch.Tensor]]:
	data = []
	for _ in range(episodes):
		obs = env.reset()
		done = False
		while not done:
			a = random_policy(env.n_actions)
			nxt, _, done, _ = env.step(a)
			data.append((to_tensor(obs), a, to_tensor(nxt)))
			obs = nxt
	return data


class TransitionDataset(Dataset):
	def __init__(self, transitions):
		self.transitions = transitions

	def __len__(self):
		return len(self.transitions)

	def __getitem__(self, idx):
		s, a, s2 = self.transitions[idx]
		return s, torch.tensor(a, dtype=torch.long), s2


# -----------------------------
# Action-conditioned JEPA
# -----------------------------
class Encoder(nn.Module):
	def __init__(self, z_dim: int = 128):
		super().__init__()
		self.net = nn.Sequential(
			nn.Conv2d(3, 32, 4, 2, 1),
			nn.ReLU(inplace=True),
			nn.Conv2d(32, 64, 4, 2, 1),
			nn.ReLU(inplace=True),
			nn.Conv2d(64, 128, 4, 2, 1),
			nn.ReLU(inplace=True),
			nn.Conv2d(128, 256, 4, 2, 1),
			nn.ReLU(inplace=True),
			nn.AdaptiveAvgPool2d((1, 1)),
		)
		self.proj = nn.Linear(256, z_dim)

	def forward(self, x):
		h = self.net(x).flatten(1)
		z = self.proj(h)
		return F.normalize(z, dim=-1)


class ActionConditionedPredictor(nn.Module):
	def __init__(self, z_dim: int = 128, action_dim: int = 5, hidden: int = 256):
		super().__init__()
		self.action_emb = nn.Embedding(action_dim, z_dim)
		self.mlp = nn.Sequential(
			nn.Linear(2 * z_dim, hidden),
			nn.ReLU(inplace=True),
			nn.Linear(hidden, hidden),
			nn.ReLU(inplace=True),
			nn.Linear(hidden, z_dim),
		)

	def forward(self, z_t, a_t):
		a = self.action_emb(a_t)
		x = torch.cat([z_t, a], dim=-1)
		out = self.mlp(x)
		return F.normalize(out, dim=-1)


class JEPA(nn.Module):
	def __init__(self, z_dim: int = 128, action_dim: int = 5, ema_decay: float = 0.99):
		super().__init__()
		self.online_encoder = Encoder(z_dim)
		self.target_encoder = Encoder(z_dim)
		self.predictor = ActionConditionedPredictor(z_dim, action_dim)
		self.ema_decay = ema_decay
		self._init_target()

	@torch.no_grad()
	def _init_target(self):
		for p_t, p_o in zip(self.target_encoder.parameters(), self.online_encoder.parameters()):
			p_t.data.copy_(p_o.data)
			p_t.requires_grad = False

	@torch.no_grad()
	def update_target(self):
		m = self.ema_decay
		for p_t, p_o in zip(self.target_encoder.parameters(), self.online_encoder.parameters()):
			p_t.data.mul_(m).add_(p_o.data, alpha=1 - m)

	def forward(self, s_t, a_t, s_tp1):
		z_t = self.online_encoder(s_t)
		z_pred = self.predictor(z_t, a_t)
		with torch.no_grad():
			z_tgt = self.target_encoder(s_tp1)
		return z_pred, z_tgt


@dataclass
class TrainConfig:
	batch_size: int = 128
	lr: float = 1e-4
	weight_decay: float = 1e-5
	epochs: int = 20
	z_dim: int = 128
	ema_decay: float = 0.99
	device: str = "cuda" if torch.cuda.is_available() else "cpu"


def train_jepa(model: JEPA, loader: DataLoader, cfg: TrainConfig):
	model.to(cfg.device)
	opt = torch.optim.AdamW(
		list(model.online_encoder.parameters()) + list(model.predictor.parameters()),
		lr=cfg.lr,
		weight_decay=cfg.weight_decay,
	)

	epoch_losses = []
	for ep in range(cfg.epochs):
		model.train()
		losses = []
		for s, a, s2 in loader:
			s = s.to(cfg.device)
			a = a.to(cfg.device)
			s2 = s2.to(cfg.device)

			z_pred, z_tgt = model(s, a, s2)
			loss = 2 - 2 * (z_pred * z_tgt).sum(dim=-1).mean()  # cosine distance

			opt.zero_grad(set_to_none=True)
			loss.backward()
			nn.utils.clip_grad_norm_(model.parameters(), 1.0)
			opt.step()
			model.update_target()
			losses.append(loss.item())

		mean_loss = np.mean(losses)
		epoch_losses.append(mean_loss)
		print(f"Epoch {ep + 1:02d}/{cfg.epochs} | JEPA loss: {mean_loss:.4f}")

	# Plot loss with log scale
	plt.figure(figsize=(10, 6))
	plt.semilogy(range(1, len(epoch_losses) + 1), epoch_losses, marker='o', linestyle='-', linewidth=2)
	plt.xlabel('Epoch')
	plt.ylabel('Loss (log scale)')
	plt.title('Training Loss')
	plt.grid(True, alpha=0.3)
	os.makedirs("artifacts", exist_ok=True)
	plt.savefig("artifacts/loss_log_scale.png", dpi=150, bbox_inches='tight')
	print("Saved loss plot: artifacts/loss_log_scale.png")
	plt.close()


# -----------------------------
# Video examples
# -----------------------------
@torch.no_grad()
def nearest_action_planner(model: JEPA, state: torch.Tensor, next_state: torch.Tensor, action_dim: int, device: str):
	"""
	Select action whose predicted latent is closest to target next-state latent.
	Used only for demonstration.
	"""
	model.eval()
	s = state.unsqueeze(0).to(device)
	sp = next_state.unsqueeze(0).to(device)
	z = model.online_encoder(s)
	z_target = model.target_encoder(sp)

	best_a, best_d = 0, 1e9
	for a in range(action_dim):
		aa = torch.tensor([a], device=device, dtype=torch.long)
		z_pred = model.predictor(z, aa)
		d = (2 - 2 * (z_pred * z_target).sum(dim=-1)).item()
		if d < best_d:
			best_d = d
			best_a = a
	return best_a


def rollout_video(env: TwoRoomMaze, model: JEPA, out_path: str, steps: int = 60, fps: int = 8, device: str = "cpu"):
	frames = []
	obs = env.reset()
	frames.append(obs)

	for _ in range(steps):
		# Build a heuristic target by sampling one random action outcome and asking JEPA to infer action.
		s_t = to_tensor(obs)
		a_probe = random_policy(env.n_actions)
		probe_obs, _, _, _ = env.step(a_probe)
		s_probe = to_tensor(probe_obs)

		# Undo probe by resetting local agent state is not available; keep probe trajectory for demo simplicity.
		a = nearest_action_planner(model, s_t, s_probe, env.n_actions, device)
		obs, _, done, _ = env.step(a)
		frames.append(obs)
		if done:
			break

	os.makedirs(os.path.dirname(out_path), exist_ok=True)
	imageio.mimsave(out_path, frames, fps=fps)
	print(f"Saved video: {out_path}")


def random_rollout_video(env: TwoRoomMaze, out_path: str, steps: int = 60, fps: int = 8):
	frames = []
	obs = env.reset()
	frames.append(obs)
	for _ in range(steps):
		a = random_policy(env.n_actions)
		obs, _, done, _ = env.step(a)
		frames.append(obs)
		if done:
			break
	os.makedirs(os.path.dirname(out_path), exist_ok=True)
	imageio.mimsave(out_path, frames, fps=fps)
	print(f"Saved video: {out_path}")


def main():
	env = TwoRoomMaze(size=9, max_steps=80)
	print("Collecting transitions...")
	transitions = collect_transitions(env, episodes=700)
	ds = TransitionDataset(transitions)
	loader = DataLoader(ds, batch_size=128, shuffle=True, num_workers=0, drop_last=True)

	cfg = TrainConfig()
	model = JEPA(z_dim=cfg.z_dim, action_dim=env.n_actions, ema_decay=cfg.ema_decay)

	print("Training Action-Conditioned JEPA...")
	train_jepa(model, loader, cfg)

	# Save model
	os.makedirs("artifacts", exist_ok=True)
	ckpt_path = "artifacts/acjepa_two_room.pt"
	torch.save(
		{
			"online_encoder": model.online_encoder.state_dict(),
			"target_encoder": model.target_encoder.state_dict(),
			"predictor": model.predictor.state_dict(),
		},
		ckpt_path,
	)
	print(f"Saved checkpoint: {ckpt_path}")

	# Generate video examples
	random_rollout_video(env, "artifacts/videos/random_policy.gif", steps=70, fps=8)
	for i in range(5):
		rollout_video(env, model, f"artifacts/videos/acjepa_demo_{i}.gif", steps=70, fps=8, device=cfg.device)
	


if __name__ == "__main__":
	main()
