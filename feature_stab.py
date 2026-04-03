import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Dataset
# =========================
transform = transforms.Compose([
    transforms.ToTensor(),
])

trainset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

# =========================
# Classifier (CNN)
# =========================
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(8*8*128, 256), nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)

# =========================
# RL Policy (Patch selector)
# =========================
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3*32*32, 256),
            nn.ReLU(),
            nn.Linear(256, 32*32)  # choose patch center
        )

    def forward(self, x):
        logits = self.net(x)
        return logits

# =========================
# Apply perturbation
# =========================
def apply_patch(x, actions, patch_size=6):
    x = x.clone()
    B = x.size(0)

    for i in range(B):
        a = actions[i].item()
        y = a // 32
        x_coord = a % 32

        y1 = max(0, y - patch_size//2)
        y2 = min(32, y + patch_size//2)
        x1 = max(0, x_coord - patch_size//2)
        x2 = min(32, x_coord + patch_size//2)

        x[i, :, y1:y2, x1:x2] = 0.0

    return x

# =========================
# Initialize
# =========================
model = CNN().to(device)
policy = Policy().to(device)

optimizer_model = optim.Adam(model.parameters(), lr=1e-3)
optimizer_policy = optim.Adam(policy.parameters(), lr=1e-3)

criterion = nn.CrossEntropyLoss(reduction="none")

# =========================
# Training loop
# =========================
epochs = 10

for epoch in range(epochs):
    model.train()
    policy.train()

    total_cls_loss = 0
    total_reward = 0

    for x, y in trainloader:
        x, y = x.to(device), y.to(device)

        # ===== Policy selects action =====
        logits = policy(x)
        probs = torch.softmax(logits, dim=1)

        dist = torch.distributions.Categorical(probs)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)

        # ===== Apply perturbation =====
        x_pert = apply_patch(x, actions)

        # ===== Classifier forward =====
        outputs = model(x_pert)
        losses = criterion(outputs, y)

        # ===== Classifier update =====
        cls_loss = losses.mean()
        optimizer_model.zero_grad()
        cls_loss.backward(retain_graph=True)
        optimizer_model.step()

        # ===== Policy update (REINFORCE) =====
        rewards = losses.detach()
        baseline = rewards.mean()
        advantages = rewards - baseline

        policy_loss = -(log_probs * advantages).mean()

        optimizer_policy.zero_grad()
        policy_loss.backward()
        optimizer_policy.step()

        total_cls_loss += cls_loss.item()
        total_reward += rewards.mean().item()

    print(f"[Epoch {epoch+1}] Cls Loss: {total_cls_loss:.2f} | Policy Reward: {total_reward:.2f}")

# =========================
# Evaluation
# =========================
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for x, y in testloader:
        x, y = x.to(device), y.to(device)

        logits = policy(x)
        actions = torch.argmax(logits, dim=1)

        x_pert = apply_patch(x, actions)

        outputs = model(x_pert)
        preds = outputs.argmax(dim=1)

        correct += (preds == y).sum().item()
        total += y.size(0)

print(f"\nRobust Accuracy (RL perturbation): {correct/total:.4f}")
