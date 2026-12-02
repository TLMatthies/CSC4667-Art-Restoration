"""U-Net training and evaluation for the comparison notebook.

The dataset, model, loss and training loop are copied from Tim's model-selection.ipynb.
The defaults are the configuration selected there: ReLU, 24 base channels, positive weight 10,
learning rate 1e-3, weight decay 1e-4, flip augmentation, at most 50 epochs and early stopping
after 10 epochs without improvement. Models are trained from scratch.
"""

import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from metrics import pixel_counts, scores

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"  # mixed precision on the GPU
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05, 0.10, ..., 0.95


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class MuralDataset(Dataset):
    """RGB images and one-channel binary damage masks. All MuralDH images are 512x512."""

    def __init__(self, pairs, augment=False):
        self.pairs = pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, label_path = self.pairs[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(label_path) as source:
            mask = source.convert("L")

        # Image and mask receive the same random flips
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        # HWC uint8 image -> CHW float tensor in [0, 1]; mask values above 127 are damage
        image = torch.from_numpy(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        mask = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32)).unsqueeze(0)
        return image, mask


def make_loader(pairs, augment=False, shuffle=False, seed=0, batch_size=2):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(MuralDataset(pairs, augment), batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, generator=generator, pin_memory=DEVICE.type == "cuda")


# ---------------------------------------------------------------------------
# Model and loss
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """Two convolution-normalization-ReLU stages."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    """Three-level U-Net producing one logit per pixel. Encoder widths are c, 2c, 4c, 8c."""

    def __init__(self, channels=24):
        super().__init__()
        c = channels
        self.pool = nn.MaxPool2d(2)
        self.enc1, self.enc2 = DoubleConv(3, c), DoubleConv(c, 2*c)
        self.enc3, self.bridge = DoubleConv(2*c, 4*c), DoubleConv(4*c, 8*c)
        self.up3 = nn.ConvTranspose2d(8*c, 4*c, 2, 2)
        self.dec3 = DoubleConv(8*c, 4*c)
        self.up2 = nn.ConvTranspose2d(4*c, 2*c, 2, 2)
        self.dec2 = DoubleConv(4*c, 2*c)
        self.up1 = nn.ConvTranspose2d(2*c, c, 2, 2)
        self.dec1 = DoubleConv(2*c, c)
        self.output = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        skip1 = self.enc1(x)
        skip2 = self.enc2(self.pool(skip1))
        skip3 = self.enc3(self.pool(skip2))
        x = self.bridge(self.pool(skip3))
        x = self.dec3(torch.cat([self.up3(x), skip3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), skip2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), skip1], dim=1))
        return self.output(x)  # raw logits


def segmentation_loss(logits, targets, positive_weight):
    """Equal parts weighted BCE (for class imbalance) and soft Dice loss (for overlap)."""
    weight = logits.new_tensor([positive_weight])
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weight)
    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * targets).sum((1, 2, 3))
    total = probabilities.sum((1, 2, 3)) + targets.sum((1, 2, 3))
    dice_loss = 1 - ((2 * intersection + 1) / (total + 1)).mean()
    return 0.5 * bce + 0.5 * dice_loss


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_epoch(loader, model, positive_weight, optimizer=None, scaler=None):
    """One pass over the loader; trains when an optimizer is given.

    Returns the mean loss and the pooled [tp, fp, fn] at probability threshold 0.5.
    """
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    counts = np.zeros(3)

    for images, targets in loader:
        images, targets = images.to(DEVICE), targets.to(DEVICE)
        with torch.set_grad_enabled(training):
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                logits = model(images)
                loss = segmentation_loss(logits, targets, positive_weight)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        loss_sum += loss.item() * len(images)
        prediction = (torch.sigmoid(logits.detach()) >= 0.5).cpu().numpy()
        counts += pixel_counts(prediction, targets.cpu().numpy() >= 0.5)

    return loss_sum / len(loader.dataset), counts


def train_unet(train_pairs, val_pairs, seed, checkpoint_path, positive_weight=10.0, channels=24,
               learning_rate=1e-3, weight_decay=1e-4, max_epochs=50, patience=10):
    """Train a fresh U-Net and save the epoch with the best validation IoU to checkpoint_path.

    Returns the best epoch and the number of epochs trained.
    """
    seed_everything(seed)
    train_loader = make_loader(train_pairs, augment=True, shuffle=True, seed=seed)
    val_loader = make_loader(val_pairs)

    model = UNet(channels).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    best_iou, best_epoch, stale_epochs = -1.0, 0, 0
    for epoch in range(1, max_epochs + 1):
        started = time.time()
        train_loss, _ = run_epoch(train_loader, model, positive_weight, optimizer, scaler)
        val_loss, val_counts = run_epoch(val_loader, model, positive_weight)
        val_iou = scores(*val_counts)["IoU"]
        scheduler.step(val_iou)
        print(f"  epoch {epoch:02d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
              f"| val IoU {val_iou:.4f} | {time.time() - started:.0f}s")

        if val_iou > best_iou:
            best_iou, best_epoch, stale_epochs = val_iou, epoch, 0
            torch.save({"model": model.state_dict(), "channels": channels, "epoch": epoch,
                        "val_iou_at_0.5": val_iou}, checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    return best_epoch, epoch


def load_unet(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model = UNet(checkpoint["channels"]).to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Threshold choice and evaluation
# ---------------------------------------------------------------------------

def counts_per_threshold(model, pairs, thresholds):
    """Pooled [tp, fp, fn] over the image pairs for every probability threshold."""
    counts = {t: np.zeros(3, dtype=np.int64) for t in thresholds}
    model.eval()
    with torch.inference_mode():
        for images, targets in make_loader(pairs):
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                probabilities = torch.sigmoid(model(images.to(DEVICE))).float().cpu().numpy()
            ground_truth = targets.numpy() >= 0.5
            for t in thresholds:
                counts[t] += pixel_counts(probabilities >= t, ground_truth)
    return counts


def choose_threshold(model, val_pairs, thresholds=THRESHOLDS):
    """The probability threshold with the highest pooled IoU on the validation images."""
    counts = counts_per_threshold(model, val_pairs, thresholds)
    return max(thresholds, key=lambda t: scores(*counts[t])["IoU"])


def test_counts(model, test_pairs, threshold):
    """Pooled [tp, fp, fn] on the test images at the chosen threshold."""
    return counts_per_threshold(model, test_pairs, [threshold])[threshold]
