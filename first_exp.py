import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# ------------------ CONFIG ------------------
BATCH_SIZE = 128
EPOCHS = 20
LR = 1e-3
LAMBDA = 0.3  # smaller weight for response loss
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DATASET = 'CIFAR10'  # choose 'CIFAR10' or 'SVHN'
NOISE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5]
OCCLUSION_SIZE = 8  # occlusion patch size

# ------------------ DATA ------------------
if DATASET == 'CIFAR10':
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor()
    ])
    transform_test = transforms.Compose([transforms.ToTensor()])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    num_classes = 10
elif DATASET == 'SVHN':
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor()
    ])
    transform_test = transforms.Compose([transforms.ToTensor()])
    trainset = torchvision.datasets.SVHN(root='./data', split='train', download=True, transform=transform_train)
    testset = torchvision.datasets.SVHN(root='./data', split='test', download=True, transform=transform_test)
    num_classes = 10

trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True)
testloader = torch.utils.data.DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False)

# ------------------ MODELS ------------------
class CNNBackbone(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()

        # feature map after conv2 for response prediction
        self.feature_layer_dim = 64*16*16  # CIFAR-10 size after conv2 + pool
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4,4))
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(128*4*4, num_classes)

        # small MLP to predict intermediate feature response
        self.response_head = nn.Sequential(
            nn.Linear(self.feature_layer_dim*2, 512), nn.ReLU(),
            nn.Linear(512, self.feature_layer_dim)
        )

    def forward_features(self, x):
        x = self.relu(self.conv1(x))
        f_int = self.pool(self.relu(self.conv2(x)))  # intermediate feature
        x = self.pool(self.relu(self.conv3(f_int)))
        x = self.adaptive_pool(x)
        x = self.flatten(x)
        return f_int.flatten(1), x

    def forward(self, x):
        f_int, x = self.forward_features(x)
        y = self.classifier(x)
        return f_int, y

    def predict_response(self, f_int_clean, f_int_pert):
        inp = torch.cat([f_int_clean, f_int_pert - f_int_clean], dim=1)
        return self.response_head(inp)

class BaselineCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4,4))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(128*4*4, num_classes)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = self.adaptive_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

# ------------------ AUGMENTATION ------------------
def apply_occlusion(x, size=OCCLUSION_SIZE):
    x_ = x.clone()
    N, C, H, W = x_.shape
    for i in range(N):
        top = torch.randint(0, H-size, (1,)).item()
        left = torch.randint(0, W-size, (1,)).item()
        x_[i, :, top:top+size, left:left+size] = 0.0
    return x_

# ------------------ TRAIN ------------------
def train_response_model(model):
    model.train()
    opt = optim.Adam(model.parameters(), lr=LR)
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    for epoch in range(EPOCHS):
        total_loss = 0
        for x, y in trainloader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            x_pert = apply_occlusion(x)

            f_clean, y_pred = model(x)
            f_pert, _ = model(x_pert)
            f_resp_pred = model.predict_response(f_clean, f_pert)

            loss_cls = ce_loss(y_pred, y)
            loss_resp = mse_loss(f_resp_pred, f_pert)
            loss = loss_cls + LAMBDA * loss_resp

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")


def train_baseline(model):
    model.train()
    opt = optim.Adam(model.parameters(), lr=LR)
    ce_loss = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        total_loss = 0
        for x, y in trainloader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            y_pred = model(x)
            loss = ce_loss(y_pred, y)

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# ------------------ EVAL ------------------
def evaluate(model, noise_std=0.0, is_baseline=False):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in testloader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if noise_std > 0:
                x = apply_occlusion(x, size=int(OCCLUSION_SIZE*noise_std*5))  # larger patch with higher noise
            if is_baseline:
                y_pred = model(x)
            else:
                _, y_pred = model(x)
            preds = y_pred.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total

# ------------------ RUN ------------------
print("Training baseline CNN...")
baseline = BaselineCNN(num_classes).to(DEVICE)
train_baseline(baseline)

print("Training response-field CNN (intermediate features + occlusion)...")
model = CNNBackbone(num_classes).to(DEVICE)
train_response_model(model)

# ------------------ TEST MULTIPLE NOISE LEVELS ------------------
results = []
for noise in NOISE_LEVELS:
    acc_base = evaluate(baseline, noise_std=noise, is_baseline=True)
    acc_model = evaluate(model, noise_std=noise, is_baseline=False)
    improvement = acc_model - acc_base
    results.append((noise, acc_base, acc_model, improvement))

# ------------------ PRINT TABLE ------------------
print("\n========== RESULTS TABLE ==========")
print(f"{'Noise':>5} | {'Baseline':>10} | {'ResponseModel':>14} | {'Improvement':>11}")
print('-'*50)
for noise, b, m, imp in results:
    print(f"{noise:5.2f} | {b:10.4f} | {m:14.4f} | {imp:11.4f}")
print("====================================")

# ------------------ PLOT ------------------
noise_vals, base_accs, model_accs, imps = zip(*results)
plt.figure(figsize=(8,5))
plt.plot(noise_vals, base_accs, label='Baseline')
plt.plot(noise_vals, model_accs, label='Response-Field')
plt.plot(noise_vals, imps, label='Improvement', linestyle='--')
plt.xlabel('Noise Level (Occlusion)')
plt.ylabel('Accuracy')
plt.title(f'{DATASET} CNN Response Field vs Baseline under Occlusion Noise')
plt.legend()
plt.show()
