"""
Conditional Driving Scene Generation with Control Inputs
=========================================================
Generates driving scenes conditioned on ego-vehicle control signals:
  - steering angle  (float, normalized [-1, 1])
  - speed           (float, normalized [0, 1])
  - action          (discrete: STRAIGHT, LEFT, RIGHT, BRAKE)

This is the key component of a REACTIVE world model:
the model responds to control inputs on-the-fly, producing
different futures depending on what action the agent takes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ---------------------------------------------------------------------------
# Action space
# ---------------------------------------------------------------------------

ACTIONS = {
    "STRAIGHT": 0,
    "LEFT":     1,
    "RIGHT":    2,
    "BRAKE":    3,
}
N_ACTIONS = len(ACTIONS)


# ---------------------------------------------------------------------------
# Synthetic Controlled Driving Dataset
# ---------------------------------------------------------------------------

class ControlledDrivingDataset(Dataset):
    """
    Synthetic driving sequences where scene dynamics depend on control inputs.
    - STRAIGHT: lane markings scroll down at constant speed
    - LEFT/RIGHT: road shifts laterally
    - BRAKE: markings scroll slowly, vehicles get closer faster
    """
    def __init__(self, n_sequences=2000, seq_len=4, img_size=64):
        self.n = n_sequences
        self.seq_len = seq_len
        self.img_size = img_size

    def _render(self, road_cx, lane_offset, vehicle_y, vehicle_x):
        img = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        road_w = self.img_size // 3
        cx = int(np.clip(road_cx, road_w//2, self.img_size - road_w//2))
        img[:, max(0, cx - road_w//2): min(self.img_size, cx + road_w//2)] = 0.35
        offset = int(lane_offset) % 12
        for y in range(-offset, self.img_size, 12):
            if 0 <= y < self.img_size:
                img[y:min(y+6, self.img_size), cx-2:cx+2] = 0.9
        vy = int(np.clip(vehicle_y, 4, self.img_size - 4))
        vx = int(np.clip(vehicle_x, 4, self.img_size - 4))
        img[vy-4:vy+4, vx-3:vx+3] = 0.8
        return img

    def _make_sequence(self, action):
        speed = np.random.uniform(3, 7)
        steer = {0: 0.0, 1: -0.3, 2: 0.3, 3: 0.0}[action]
        brake = (action == ACTIONS["BRAKE"])

        road_cx = self.img_size // 2
        lane_offset = 0.0
        vehicle_y = np.random.randint(self.img_size // 4, self.img_size // 2)
        vehicle_x = np.random.randint(road_cx - 10, road_cx + 10)

        frames, steers, speeds = [], [], []
        eff_speed = speed * (0.3 if brake else 1.0)
        for t in range(self.seq_len):
            frames.append(self._render(road_cx, lane_offset, vehicle_y, vehicle_x))
            steers.append(steer)
            speeds.append(eff_speed / 8.0)
            # Update state
            lane_offset += eff_speed
            road_cx += steer * 3
            vehicle_y += eff_speed * 1.2

        frames = torch.tensor(np.stack(frames)).unsqueeze(1)  # (T, 1, H, W)
        frames = (frames - 0.5) / 0.5
        controls = torch.tensor([[s, sp] for s, sp in zip(steers, speeds)],
                                 dtype=torch.float32)  # (T, 2)
        action_t = torch.tensor(action, dtype=torch.long)
        return frames, controls, action_t

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        action = np.random.randint(N_ACTIONS)
        frames, controls, action_t = self._make_sequence(action)
        return frames[:-1], controls[:-1], action_t, frames[1:]


# ---------------------------------------------------------------------------
# Control Encoder
# ---------------------------------------------------------------------------

class ControlEncoder(nn.Module):
    """Encodes (steering, speed, action) into a conditioning vector."""
    def __init__(self, control_dim=2, action_dim=N_ACTIONS, out_dim=64):
        super().__init__()
        self.action_emb = nn.Embedding(action_dim, 32)
        self.mlp = nn.Sequential(
            nn.Linear(control_dim + 32, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, control, action):
        # control: (B, T, 2), action: (B,)
        B, T, _ = control.shape
        a_emb = self.action_emb(action).unsqueeze(1).expand(-1, T, -1)
        c = torch.cat([control, a_emb], dim=-1)
        return self.mlp(c)  # (B, T, out_dim)


# ---------------------------------------------------------------------------
# Conditional World Model
# ---------------------------------------------------------------------------

class ConditionalWorldModel(nn.Module):
    """
    Reactive world model: predicts next frames conditioned on control inputs.
    Given context frames + (steering, speed, action), generates the next frame.
    """
    def __init__(self, latent_dim=128, control_out=64):
        super().__init__()
        # Frame encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, latent_dim),
        )
        # Control encoder
        self.control_enc = ControlEncoder(out_dim=control_out)
        # Fusion
        self.fusion = nn.Linear(latent_dim + control_out, latent_dim)
        # Temporal transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=4, dim_feedforward=256, batch_first=True
        )
        self.temporal = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.pos_emb = nn.Embedding(32, latent_dim)
        # Frame decoder
        self.fc_dec = nn.Linear(latent_dim, 128 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, frames, controls, action):
        B, T, C, H, W = frames.shape
        # Encode frames
        z_frames = self.encoder(frames.view(B * T, C, H, W)).view(B, T, -1)
        # Encode controls
        z_ctrl = self.control_enc(controls, action)
        # Fuse
        z = self.fusion(torch.cat([z_frames, z_ctrl], dim=-1))
        # Temporal + positional
        pos = torch.arange(T, device=frames.device)
        z = z + self.pos_emb(pos).unsqueeze(0)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=frames.device)
        z_out = self.temporal(z, mask=mask, is_causal=True)
        # Decode
        frames_pred = self.decoder(
            self.fc_dec(z_out.view(B * T, -1)).view(B * T, 128, 8, 8)
        ).view(B, T, C, H, W)
        return frames_pred

    @torch.no_grad()
    def react(self, context_frames, action_name, n_future=4):
        """
        Reactive rollout: generate n_future frames for a given control action.
        context_frames: (1, T, 1, H, W)
        action_name: one of 'STRAIGHT', 'LEFT', 'RIGHT', 'BRAKE'
        """
        self.eval()
        action = torch.tensor([ACTIONS[action_name]], device=context_frames.device)
        B, T, C, H, W = context_frames.shape
        steer = {"STRAIGHT": 0.0, "LEFT": -0.3, "RIGHT": 0.3, "BRAKE": 0.0}[action_name]
        speed = 0.3 if action_name == "BRAKE" else 0.7

        generated = list(context_frames.unbind(dim=1))
        for _ in range(n_future):
            seq = torch.stack(generated, dim=1)
            T_cur = seq.shape[1]
            ctrl = torch.tensor([[[steer, speed]] * T_cur], dtype=torch.float32,
                                 device=context_frames.device)
            pred = self.forward(seq, ctrl, action)
            generated.append(pred[:, -1, :, :, :])

        return torch.stack(generated[T:], dim=1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(epochs=10, batch_size=16, lr=1e-3,
          device='cuda' if torch.cuda.is_available() else 'cpu'):
    print(f"Training on {device}")
    dataset = ControlledDrivingDataset(n_sequences=2000, seq_len=4, img_size=64)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = ConditionalWorldModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for frames, controls, action, target in loader:
            frames, controls = frames.to(device), controls.to(device)
            action, target = action.to(device), target.to(device)
            pred = model(frames, controls, action)
            loss = F.mse_loss(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg = epoch_loss / len(loader)
        losses.append(avg)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg:.4f}")

    Path("outputs").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "outputs/conditional_wm.pt")

    # Visualize: same context, different actions
    frames, controls, action, target = next(iter(loader))
    context = frames[:1].to(device)

    fig, axes = plt.subplots(len(ACTIONS), 5, figsize=(15, 12))
    for row, (action_name, _) in enumerate(ACTIONS.items()):
        future = model.react(context, action_name, n_future=4)
        for col in range(5):
            ax = axes[row, col]
            if col == 0:
                ax.imshow(context[0, -1, 0].cpu().numpy(), cmap='gray')
                ax.set_title("Context")
            else:
                ax.imshow(future[0, col-1, 0].cpu().numpy(), cmap='gray')
                ax.set_title(f"t+{col}")
            ax.axis('off')
        axes[row, 0].set_ylabel(action_name, fontsize=10, rotation=0,
                                 labelpad=50, va='center')

    plt.suptitle("Reactive World Model: Same Context, Different Actions", fontsize=13)
    plt.tight_layout()
    plt.savefig("outputs/reactive_generation.png", dpi=150)
    print("Saved to outputs/reactive_generation.png")
    return model


if __name__ == "__main__":
    train(epochs=10)
