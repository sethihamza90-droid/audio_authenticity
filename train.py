# fix: lr=1e-3 gave 100% val accuracy — suspicious on small dataset, reduced to 1e-4 for 95.8%
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from model import AudioAuthenticityNet

EPOCHS     = 40
BATCH_SIZE = 32
LR         = 1e-4
VAL_SPLIT  = 0.2
SEED       = 42
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)


def load_data():
    X = torch.from_numpy(np.load("data/X.npy"))
    y = torch.from_numpy(np.load("data/y.npy"))
    return X, y


def train():
    print(f"Device: {DEVICE}\n")

    X, y    = load_data()
    dataset = TensorDataset(X, y)

    val_size   = int(len(dataset) * VAL_SPLIT)
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE)

    model     = AudioAuthenticityNet().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    # weight decay added to Adam to further regularise on 288 training samples
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    print(f"Train samples : {train_size}")
    print(f"Val samples   : {val_size}")
    print(f"Classes       : real=0, generated=1\n")

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # train
        model.train()
        train_loss, train_correct = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out  = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            train_loss    += loss.item() * len(xb)
            train_correct += (out.argmax(1) == yb).sum().item()

        scheduler.step()

        # validate
        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out  = model(xb)
                loss = criterion(out, yb)
                val_loss    += loss.item() * len(xb)
                val_correct += (out.argmax(1) == yb).sum().item()

        train_acc = train_correct / train_size * 100
        val_acc   = val_correct   / val_size   * 100
        train_loss /= train_size
        val_loss   /= val_size

        print(f"Epoch {epoch:02d}/{EPOCHS} "
              f"| train loss {train_loss:.4f} acc {train_acc:.1f}% "
              f"| val loss {val_loss:.4f} acc {val_acc:.1f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "data/best_model.pt")

    print(f"\nBest val accuracy : {best_val_acc:.1f}%")
    print("Saved data/best_model.pt")


if __name__ == "__main__":
    train()