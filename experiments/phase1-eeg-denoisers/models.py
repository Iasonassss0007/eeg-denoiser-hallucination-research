import torch
from torch import nn


def _bn(channels):
    return nn.BatchNorm1d(channels, eps=1e-3, momentum=0.01)


class SimpleCNN(nn.Module):
    def __init__(self, length=512, in_channels=1):
        super().__init__()
        layers = []
        for _ in range(4):
            layers.extend(
                [
                    nn.Conv1d(in_channels, 64, kernel_size=3, stride=1, padding=1),
                    _bn(64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                ]
            )
            in_channels = 64
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(64 * length, length)
        self._init()

    def _init(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        h = self.features(x)
        return self.head(h.flatten(1))


class _ResBlock(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size, stride=1, padding=pad),
            _bn(32),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size, stride=1, padding=pad),
            _bn(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size, stride=1, padding=pad),
            _bn(32),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.block(x) + x


class ComplexCNN(nn.Module):
    def __init__(self, length=512, in_channels=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, stride=1, padding=2),
            _bn(32),
            nn.ReLU(),
        )
        self.branch3 = nn.Sequential(_ResBlock(3), _ResBlock(3))
        self.branch5 = nn.Sequential(_ResBlock(5), _ResBlock(5))
        self.branch7 = nn.Sequential(_ResBlock(7), _ResBlock(7))
        self.fuse = nn.Sequential(
            nn.Conv1d(96, 32, kernel_size=1, stride=1, padding=0),
            _bn(32),
            nn.ReLU(),
        )
        self.head = nn.Linear(32 * length, length)
        self._init()

    def _init(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        h = self.stem(x)
        h = torch.cat([self.branch3(h), self.branch5(h), self.branch7(h)], dim=1)
        h = self.fuse(h)
        return self.head(h.flatten(1))


class CGANGenerator(nn.Module):
    """Conditional GAN generator reusing SimpleCNN with an extra Gaussian noise channel."""

    def __init__(self, length=512):
        super().__init__()
        self.backbone = SimpleCNN(length=length, in_channels=2)

    def forward(self, x, z=None):
        if z is None:
            z = torch.randn_like(x)
        return self.backbone(torch.cat([x, z], dim=1))


class CGANDiscriminator(nn.Module):
    """Small 1D CNN discriminator scoring (noisy input, clean or generated output) pairs."""

    def __init__(self):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv1d(2, 32, kernel_size=5, stride=2, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv1d(128, 128, kernel_size=5, stride=2, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            sn(nn.Linear(128, 1)),
        )

    def forward(self, x, y):
        if y.dim() == 2:
            y = y.unsqueeze(1)
        return self.net(torch.cat([x, y], dim=1))


class DiffusionComplexCNN(nn.Module):
    """Conditional DDPM noise predictor reusing ComplexCNN with 2 input channels and timestep embedding."""

    def __init__(self, length=512, time_dim=32):
        super().__init__()
        self.backbone = ComplexCNN(length=length, in_channels=2)
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

    def _timestep_embedding(self, t):
        half = self.time_dim // 2
        freqs = torch.exp(
            -torch.arange(half, device=t.device, dtype=torch.float32)
            * (torch.log(torch.tensor(10000.0, device=t.device)) / max(half - 1, 1))
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    def forward(self, x_cond, x_t, t):
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)
        h = self.backbone.stem(torch.cat([x_cond, x_t], dim=1))
        t_emb = self.time_mlp(self._timestep_embedding(t)).unsqueeze(-1)
        h = h + t_emb
        h = torch.cat(
            [self.backbone.branch3(h), self.backbone.branch5(h), self.backbone.branch7(h)],
            dim=1,
        )
        h = self.backbone.fuse(h)
        return self.backbone.head(h.flatten(1))
