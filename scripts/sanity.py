import torch
from torch import nn

from har.data import get_splits
from har.model import HarCNN

torch.manual_seed(0)
(train, _, _), _, _ = get_splits()
idx = torch.randperm(len(train[1]))[:32]
x, y = torch.from_numpy(train[0])[idx], torch.from_numpy(train[1])[idx]

model = HarCNN(dropout=0.0)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for i in range(101):
    loss = nn.functional.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if i % 20 == 0:
        print(f"{i:3d} loss {loss.item():.4f}")
