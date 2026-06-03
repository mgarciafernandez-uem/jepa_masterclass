import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
import os
import urllib.request


# ---------------------------------------------------------------------------
# Dataset: Moving MNIST
# ---------------------------------------------------------------------------

MNIST_URL = "http://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy"
DATA_PATH = "mnist_test_seq.npy"


def download_moving_mnist():
    if not os.path.exists(DATA_PATH):
        print("Downloading Moving MNIST …")
        urllib.request.urlretrieve(MNIST_URL, DATA_PATH)
        print("Done.")


class MovingMNISTDataset(Dataset):
    """
    Moving MNIST: shape (20, 10000, 64, 64) → T=20 frames, 10000 sequences.
    We return sequences of length seq_len as float tensors in [0, 1].
    """

    def __init__(self, split="train", seq_len=10):
        download_moving_mnist()
        data = np.load(DATA_PATH)          # (20, 10000, 64, 64)
        data = data.transpose(1, 0, 2, 3)  # (10000, 20, 64, 64)
        n = len(data)
        split_idx = int(0.9 * n)
        if split == "train":
            data = data[:split_idx]
        else:
            data = data[split_idx:]
        self.data = torch.from_numpy(data).float() / 255.0
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = self.data[idx, : self.seq_len]   # (T, 64, 64)
        return seq.unsqueeze(1)                # (T, 1, 64, 64)


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------

class FrameEncoder(nn.Module):
    """Encodes a single frame (1×64×64) to a spatial latent map (C×8×8)."""

    def __init__(self, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),   # 32×32
            nn.GELU(),
            nn.Conv2d(32, 64, 4, 2, 1),  # 16×16
            nn.GELU(),
            nn.Conv2d(64, 128, 4, 2, 1), # 8×8
            nn.GELU(),
            nn.Conv2d(128, latent_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


class ConvGRUCell(nn.Module):
    """ConvGRU cell for spatial-temporal prediction."""

    def __init__(self, channels):
        super().__init__()
        self.conv_zr = nn.Conv2d(channels * 2, channels * 2, 3, padding=1)
        self.conv_h = nn.Conv2d(channels * 2, channels, 3, padding=1)

    def forward(self, x, h):
        if h is None:
            h = torch.zeros_like(x)
        combined = torch.cat([x, h], dim=1)
        z, r = torch.chunk(self.conv_zr(combined), 2, dim=1)
        z = torch.sigmoid(z)
        r = torch.sigmoid(r)
        cand = torch.tanh(self.conv_h(torch.cat([x, r * h], dim=1)))
        h_new = (1.0 - z) * h + z * cand
        return h_new


class TemporalPredictor(nn.Module):
    """
    Given context latents (B, T_ctx, C, H, W), predict next T_pred spatial latents.
    """

    def __init__(self, latent_dim=128, hidden_dim=256, n_pred=5):
        super().__init__()
        self.n_pred = n_pred
        self.cell = ConvGRUCell(latent_dim)
        self.head = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(latent_dim, latent_dim, 1),
        )

    def forward(self, ctx_latents):
        # ctx_latents: (B, T_ctx, C, H, W)
        h = None
        for t in range(ctx_latents.size(1)):
            h = self.cell(ctx_latents[:, t], h)

        preds = []
        inp = ctx_latents[:, -1]              # last context map
        for _ in range(self.n_pred):
            h = self.cell(inp, h)
            pred = self.head(h)               # (B, C, H, W)
            preds.append(pred)
            inp = pred
        return torch.stack(preds, dim=1)      # (B, n_pred, C, H, W)


class FrameDecoder(nn.Module):
    """Decodes a latent map back to a frame (1×64×64)."""

    def __init__(self, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 64, 4, 2, 1),  # 16×16
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),   # 32×32
            nn.GELU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1),    # 64×64
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


class VideoJEPA(nn.Module):
    def __init__(self, latent_dim=128, hidden_dim=256, n_ctx=5, n_pred=5):
        super().__init__()
        self.n_ctx = n_ctx
        self.n_pred = n_pred
        self.encoder = FrameEncoder(latent_dim)
        self.target_encoder = FrameEncoder(latent_dim)  # EMA target
        self.predictor = TemporalPredictor(latent_dim, hidden_dim, n_pred)
        self.decoder = FrameDecoder(latent_dim)

        # Initialise target encoder as copy of encoder
        for p_t, p in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            p_t.data.copy_(p.data)
            p_t.requires_grad = False

    @torch.no_grad()
    def update_target_encoder(self, momentum=0.996):
        for p_t, p in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            p_t.data = momentum * p_t.data + (1 - momentum) * p.data

    def forward(self, frames):
        """
        frames: (B, T, 1, 64, 64)
        Returns predicted latents and target latents for the prediction frames.
        """
        B, T, C, H, W = frames.shape
        ctx_frames = frames[:, : self.n_ctx]      # (B, n_ctx, 1, H, W)
        tgt_frames = frames[:, self.n_ctx :]       # (B, n_pred, 1, H, W)

        # Encode context with online encoder
        ctx_flat = ctx_frames.reshape(B * self.n_ctx, C, H, W)
        ctx_latents = self.encoder(ctx_flat).view(B, self.n_ctx, -1, 8, 8)

        # Predict future latents
        pred_latents = self.predictor(ctx_latents)  # (B, n_pred, C, H, W)

        # Encode targets with (frozen) target encoder
        tgt_flat = tgt_frames.reshape(B * self.n_pred, C, H, W)
        with torch.no_grad():
            tgt_latents = self.target_encoder(tgt_flat).view(B, self.n_pred, -1, 8, 8)

        return pred_latents, tgt_latents


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for frames in loader:
        frames = frames.to(device)
        pred_latents, tgt_latents = model(frames)
        pred_loss = nn.functional.smooth_l1_loss(pred_latents, tgt_latents)

        # Auxiliary reconstruction loss stabilises encoder on MovingMNIST.
        B, T, C, H, W = frames.shape
        all_maps = model.encoder(frames.view(B * T, C, H, W))
        recon = model.decoder(all_maps)
        recon_loss = nn.functional.mse_loss(recon, frames.view(B * T, C, H, W))

        loss = pred_loss + 0.2 * recon_loss
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.update_target_encoder()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    for frames in loader:
        frames = frames.to(device)
        pred_latents, tgt_latents = model(frames)
        loss = nn.functional.smooth_l1_loss(pred_latents, tgt_latents)
        total_loss += loss.item()
    return total_loss / len(loader)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def visualise_predictions(model, dataset, device, n_examples=4, save_path="predictions.png"):
    model.eval()
    indices = np.random.choice(len(dataset), n_examples, replace=False)
    fig = plt.figure(figsize=(16, n_examples * 3))
    T_total = model.n_ctx + model.n_pred

    for row, idx in enumerate(indices):
        frames = dataset[idx].unsqueeze(0).to(device)  # (1, T, 1, H, W)
        pred_latents, _ = model(frames)

        # Decode predicted latents to frames
        pred_maps = pred_latents.view(model.n_pred, pred_latents.size(2), pred_latents.size(3), pred_latents.size(4))
        pred_frames = model.decoder(pred_maps).cpu()   # (n_pred, 1, H, W)

        gt_frames = frames[0].cpu()                    # (T, 1, H, W)

        for col in range(T_total):
            ax = fig.add_subplot(n_examples, T_total, row * T_total + col + 1)
            if col < model.n_ctx:
                ax.imshow(gt_frames[col, 0], cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"ctx {col}", fontsize=7)
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("steelblue"); spine.set_linewidth(2)
            else:
                pred_idx = col - model.n_ctx
                ax.imshow(pred_frames[pred_idx, 0], cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"pred {pred_idx}", fontsize=7)
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("tomato"); spine.set_linewidth(2)

    plt.suptitle("Video JEPA – blue: context  |  red: predicted", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    print(f"Saved prediction grid → {save_path}")
    plt.savefig('predictions_video_jepa.png')

def plot_losses(train_losses, val_losses, save_path="losses.png"):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 4))
    plt.plot(epochs, train_losses, label="Train loss")
    plt.plot(epochs, val_losses, label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Smooth L1 loss")
    plt.title("Video JEPA – training curves")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    print(f"Saved loss plot → {save_path}")
    plt.savefig('losses_video_jepa.png')


@torch.no_grad()
def save_sequence_video(model, dataset, device, save_path="video_jepa_sequence.gif", fps=2):
    model.eval()
    idx = np.random.randint(len(dataset))
    frames = dataset[idx].unsqueeze(0).to(device)
    pred_latents, _ = model(frames)
    pred_maps = pred_latents.view(model.n_pred, pred_latents.size(2), pred_latents.size(3), pred_latents.size(4))
    pred_frames = model.decoder(pred_maps).cpu()
    gt_frames = frames[0].cpu()

    seq_frames = torch.cat([gt_frames[: model.n_ctx], pred_frames], dim=0)

    fig, ax = plt.subplots(figsize=(3, 3))
    ax.set_xticks([])
    ax.set_yticks([])
    im = ax.imshow(seq_frames[0, 0], cmap="gray", vmin=0, vmax=1)

    def update(i):
        im.set_data(seq_frames[i, 0])
        ax.set_title(f"frame {i}")
        return (im,)

    ani = animation.FuncAnimation(fig, update, frames=seq_frames.size(0), interval=1000 // fps, blit=True)
    ani.save(save_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    print(f"Saved sequence video → {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Hyper-parameters
    LATENT_DIM = 128
    HIDDEN_DIM = 256
    N_CTX = 5
    N_PRED = 5
    SEQ_LEN = N_CTX + N_PRED
    BATCH_SIZE = 64
    EPOCHS = 150
    LR = 1e-3
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {DEVICE}")

    train_ds = MovingMNISTDataset("train", seq_len=SEQ_LEN)
    val_ds = MovingMNISTDataset("val", seq_len=SEQ_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = VideoJEPA(LATENT_DIM, HIDDEN_DIM, N_CTX, N_PRED).to(DEVICE)
    optimizer = optim.AdamW(
        list(model.encoder.parameters()) +
        list(model.predictor.parameters()) +
        list(model.decoder.parameters()),
        lr=LR, weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    train_losses, val_losses = [], []
    for epoch in range(1, EPOCHS + 1):
        tr_loss = train(model, train_loader, optimizer, DEVICE)
        vl_loss = evaluate(model, val_loader, DEVICE)
        scheduler.step()
        train_losses.append(tr_loss)
        val_losses.append(vl_loss)
        print(f"Epoch {epoch:3d}/{EPOCHS}  train={tr_loss:.4f}  val={vl_loss:.4f}")

    torch.save(model.state_dict(), "video_jepa.pt")
    print("Model saved → video_jepa.pt")

    plot_losses(train_losses, val_losses)
    visualise_predictions(model, val_ds, DEVICE)
    for i in range(5):
        save_sequence_video(model, val_ds, DEVICE, save_path=f"video_jepa_sequence_{i + 1}.gif", fps=2)


    


if __name__ == "__main__":
    main()
