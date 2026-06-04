import pygame
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


class ACJEPA(nn.Module):
	"""
	Tiny action-conditioned JEPA-style predictor:
	- encodes current state
	- conditions on action
	- predicts next-state embedding
	- decodes to next state
	"""

	def __init__(self, state_dim=2, action_dim=4, latent_dim=32):
		super().__init__()
		self.encoder = nn.Sequential(
			nn.Linear(state_dim, 64),
			nn.ReLU(),
			nn.Linear(64, latent_dim),
		)
		self.action_encoder = nn.Sequential(
			nn.Linear(action_dim, 32),
			nn.ReLU(),
			nn.Linear(32, latent_dim),
		)
		self.predictor = nn.Sequential(
			nn.Linear(latent_dim * 2, 64),
			nn.ReLU(),
			nn.Linear(64, latent_dim),
		)
		self.decoder = nn.Sequential(
			nn.Linear(latent_dim, 64),
			nn.ReLU(),
			nn.Linear(64, state_dim),
		)

	def forward(self, state, action_one_hot):
		z = self.encoder(state)
		a = self.action_encoder(action_one_hot)
		z_next_pred = self.predictor(torch.cat([z, a], dim=-1))
		state_next_pred = self.decoder(z_next_pred)
		return z_next_pred, state_next_pred


def action_from_keys(keys):
	# Priority order for single action per frame
	if keys[pygame.K_UP]:
		return 0
	if keys[pygame.K_DOWN]:
		return 1
	if keys[pygame.K_LEFT]:
		return 2
	if keys[pygame.K_RIGHT]:
		return 3
	return None


def apply_action(pos, action, speed, w, h):
	x, y = pos
	if action == 0:
		y -= speed
	elif action == 1:
		y += speed
	elif action == 2:
		x -= speed
	elif action == 3:
		x += speed
	x = max(0, min(w, x))
	y = max(0, min(h, y))
	return [x, y]


def one_hot(action, n=4):
	t = torch.zeros(1, n)
	t[0, action] = 1.0
	return t


def to_tensor_pos(pos, w, h):
	# normalize to [0,1]
	return torch.tensor([[pos[0] / w, pos[1] / h]], dtype=torch.float32)


def denorm_pos(t, w, h):
	x = float(t[0, 0].item()) * w
	y = float(t[0, 1].item()) * h
	return [max(0, min(w, x)), max(0, min(h, y))]


def main():
	pygame.init()
	W, H = 900, 600
	screen = pygame.display.set_mode((W, H))
	pygame.display.set_caption("AC-JEPA Keyboard Next-Movement Demo")
	clock = pygame.time.Clock()
	font = pygame.font.SysFont("consolas", 20)

	model = ACJEPA()
	optimizer = optim.Adam(model.parameters(), lr=1e-3)
	loss_fn = nn.MSELoss()

	pos = [W // 2, H // 2]
	speed = 8
	running = True
	last_loss = 0.0
	last_pred = pos[:]
	loss_history = []

	while running:
		for event in pygame.event.get():
			if event.type == pygame.QUIT:
				running = False

		keys = pygame.key.get_pressed()
		action = action_from_keys(keys)

		# prediction for visualization
		if action is not None:
			state_t = to_tensor_pos(pos, W, H)
			act_t = one_hot(action)
			with torch.no_grad():
				_, pred_next_t = model(state_t, act_t)
			last_pred = denorm_pos(pred_next_t, W, H)

			# actual next state from keyboard movement
			next_pos = apply_action(pos, action, speed, W, H)
			next_state_t = to_tensor_pos(next_pos, W, H)

			# online training step
			model.train()
			optimizer.zero_grad()
			z_next_pred, pred_next_t = model(state_t, act_t)
			with torch.no_grad():
				z_next_true = model.encoder(next_state_t)

			# JEPA-style embedding loss + state reconstruction loss
			loss_embed = loss_fn(z_next_pred, z_next_true)
			loss_state = loss_fn(pred_next_t, next_state_t)
			loss = loss_embed + 0.5 * loss_state
			loss.backward()
			optimizer.step()
			last_loss = float(loss.item())
			loss_history.append(last_loss)

			pos = next_pos

		# draw
		screen.fill((22, 22, 28))

		# predicted next position (cyan ghost)
		pygame.draw.circle(screen, (0, 220, 255), (int(last_pred[0]), int(last_pred[1])), 10, width=2)
		# current actual position (green)
		pygame.draw.circle(screen, (80, 255, 120), (int(pos[0]), int(pos[1])), 10)

		help_text = "Arrows: move | Cyan ring: predicted next position | ESC/close: quit"
		loss_text = f"online loss: {last_loss:.6f}"
		screen.blit(font.render(help_text, True, (230, 230, 230)), (20, 20))
		screen.blit(font.render(loss_text, True, (230, 210, 120)), (20, 50))

		pygame.display.flip()
		clock.tick(60)

		if keys[pygame.K_ESCAPE]:
			running = False

	pygame.quit()

	if loss_history:
		plt.figure(figsize=(8, 4))
		plt.plot(loss_history, color="orange", linewidth=1.5)
		plt.title("Online Training Loss")
		plt.xlabel("Update step")
		plt.ylabel("Loss")
		plt.grid(True, alpha=0.3)
		plt.tight_layout()
		plt.savefig("acjepa_loss.png", dpi=150)
		plt.close()


if __name__ == "__main__":
	main()
