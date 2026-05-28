"""JEPA-style masked MNIST example.

Trains a small joint-embedding predictive architecture to reconstruct
masked MNIST images and plots training losses plus qualitative examples.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


@dataclass
class Config:
	batch_size: int = 128
	epochs: int = 200
	lr: float = 1e-4
	latent_dim: int = 128
	hidden_dim: int = 256
	mask_size: int = 14
	device: str = "cuda" if torch.cuda.is_available() else "cpu"


class Encoder(nn.Module):
	def __init__(self, latent_dim: int):
		super().__init__()
		self.net = nn.Sequential(
			nn.Conv2d(1, 32, 3, stride=2, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(32, 64, 3, stride=2, padding=1),
			nn.ReLU(inplace=True),
			nn.Flatten(),
			nn.Linear(64 * 7 * 7, 256),
			nn.ReLU(inplace=True),
			nn.Linear(256, latent_dim),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.net(x)


class Predictor(nn.Module):
	def __init__(self, latent_dim: int, hidden_dim: int):
		super().__init__()
		self.net = nn.Sequential(
			nn.Linear(latent_dim, hidden_dim),
			nn.ReLU(inplace=True),
			nn.Linear(hidden_dim, latent_dim),
		)

	def forward(self, z: torch.Tensor) -> torch.Tensor:
		return self.net(z)


class Decoder(nn.Module):
	def __init__(self, latent_dim: int):
		super().__init__()
		self.fc = nn.Sequential(
			nn.Linear(latent_dim, 256),
			nn.ReLU(inplace=True),
			nn.Linear(256, 64 * 7 * 7),
			nn.ReLU(inplace=True),
		)
		self.deconv = nn.Sequential(
			nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
			nn.Sigmoid(),
		)

	def forward(self, z: torch.Tensor) -> torch.Tensor:
		x = self.fc(z).view(-1, 64, 7, 7)
		return self.deconv(x)


def make_random_square_mask(batch: torch.Tensor, mask_size: int) -> torch.Tensor:
	masked = batch.clone()
	_, _, h, w = batch.shape
	for i in range(batch.size(0)):
		top = random.randint(0, h - mask_size)
		left = random.randint(0, w - mask_size)
		masked[i, :, top : top + mask_size, left : left + mask_size] = 0.0
	return masked


@torch.no_grad()
def ema_update(target: nn.Module, source: nn.Module, decay: float = 0.99) -> None:
	for t, s in zip(target.parameters(), source.parameters()):
		t.data.mul_(decay).add_(s.data, alpha=1.0 - decay)


def train(cfg: Config):
	transform = transforms.ToTensor()
	train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
	test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
	train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=2, pin_memory=True)
	test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=2, pin_memory=True)

	context_encoder = Encoder(cfg.latent_dim).to(cfg.device)
	target_encoder = Encoder(cfg.latent_dim).to(cfg.device)
	predictor = Predictor(cfg.latent_dim, cfg.hidden_dim).to(cfg.device)
	decoder = Decoder(cfg.latent_dim).to(cfg.device)
	target_encoder.load_state_dict(context_encoder.state_dict())
	for p in target_encoder.parameters():
		p.requires_grad = False

	opt = torch.optim.Adam(
		list(context_encoder.parameters()) + list(predictor.parameters()) + list(decoder.parameters()),
		lr=cfg.lr,
	)

	mse_losses = []
	jepa_losses = []

	for _ in range(cfg.epochs):
		context_encoder.train()
		predictor.train()
		decoder.train()
		running_mse = 0.0
		running_jepa = 0.0
		for x, _ in train_loader:
			x = x.to(cfg.device)
			masked = make_random_square_mask(x, cfg.mask_size)

			with torch.no_grad():
				z_target = target_encoder(x)

			z_context = context_encoder(masked)
			z_pred = predictor(z_context)
			recon = decoder(z_pred)

			jepa_loss = F.mse_loss(z_pred, z_target)
			mse_loss = F.mse_loss(recon, x)
			loss = jepa_loss + mse_loss

			opt.zero_grad(set_to_none=True)
			loss.backward()
			opt.step()
			ema_update(target_encoder, context_encoder)

			running_mse += mse_loss.item() * x.size(0)
			running_jepa += jepa_loss.item() * x.size(0)

		mse_losses.append(running_mse / len(train_ds))
		jepa_losses.append(running_jepa / len(train_ds))

	return context_encoder, predictor, decoder, test_loader, mse_losses, jepa_losses


@torch.no_grad()
def visualize(context_encoder, predictor, decoder, test_loader, cfg: Config):
	context_encoder.eval()
	predictor.eval()
	decoder.eval()
	x, _ = next(iter(test_loader))
	x = x[:12].to(cfg.device)
	masked = make_random_square_mask(x, cfg.mask_size)
	z = predictor(context_encoder(masked))
	recon = decoder(z)

	fig, axes = plt.subplots(3, x.size(0), figsize=(1.6 * x.size(0), 5))
	for i in range(x.size(0)):
		axes[0, i].imshow(x[i, 0].cpu(), cmap="gray")
		axes[1, i].imshow(masked[i, 0].cpu(), cmap="gray")
		axes[2, i].imshow(recon[i, 0].cpu(), cmap="gray")
		for r in range(3):
			axes[r, i].axis("off")
	axes[0, 0].set_ylabel("Original")
	axes[1, 0].set_ylabel("Masked")
	axes[2, 0].set_ylabel("Fixed")
	plt.tight_layout()
	plt.savefig('jepa_examples.png')


def plot_losses(mse_losses, jepa_losses):
	plt.figure(figsize=(7, 4))
	plt.plot(mse_losses, label="Reconstruction MSE")
	plt.plot(jepa_losses, label="JEPA latent MSE")
	plt.yscale("log")
	plt.xlabel("Epoch")
	plt.ylabel("Loss")
	plt.title("Training losses")
	plt.legend()
	plt.tight_layout()
	plt.savefig('jepa_losses.png')


def main():
	cfg = Config()
	torch.manual_seed(0)
	random.seed(0)
	context_encoder, predictor, decoder, test_loader, mse_losses, jepa_losses = train(cfg)
	plot_losses(mse_losses, jepa_losses)
	visualize(context_encoder, predictor, decoder, test_loader, cfg)


if __name__ == "__main__":
	main()
