
import os
import yaml
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from pathlib import Path

# ------------------- Utilities -------------------
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def collate_fn(batch):
    frames = torch.stack([b[0] for b in batch], dim=0)  # (B,T,C,H,W)
    labels = torch.stack([b[1] for b in batch], dim=0)
    return frames, labels

def make_sampler(dataset):
    # WeightedRandomSampler to handle class imbalance
    labels = []
    for f in dataset.files:
        d = np.load(str(f))
        labels.append(int(d['label']))  # convert to int here
    labels = np.array(labels, dtype=np.int64)  # ensure integer type

    class_sample_counts = np.bincount(labels, minlength=2)
    weights = 1.0 / (class_sample_counts[labels] + 1e-6)  # avoid div by 0
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    return sampler


def evaluate_epoch(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for frames, labels in loader:
            frames, labels = frames.to(device), labels.to(device)
            logits = model(frames)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).long()
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().astype(int).tolist())
    acc = accuracy_score(all_labels, all_preds)
    return acc

# ------------------- Dataset wrapper -------------------
class FileListDataset(DeepfakeNPZDataset):
    def __init__(self, files, num_frames, transform=None, preload=False):
        self.files = files
        self.num_frames = num_frames
        self.transform = transform
        self.preload = preload

# ------------------- Training -------------------
def train(cfg):
    seed_everything(cfg.get("seed", 42))

    #Device setup
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("CUDA not available, using CPU")

    #Dataset folders
    root = Path(cfg.get("preprocessed_root", "./preprocessed"))
    train_folder = root / "train"
    val_folder = root / "val"

    def collect(folder, cls):
        p = Path(folder) / cls
        return list(p.glob("*.npz")) if p.exists() else []

    train_files = collect(train_folder, "real") + collect(train_folder, "fake")
    val_files = collect(val_folder, "real") + collect(val_folder, "fake")

    print(f"Found {len(train_files)} training files, {len(val_files)} validation files")

    # Datasets
    train_ds = FileListDataset(train_files, cfg['preprocess']['num_frames'],
                               transform=TemporalCrop(cfg['preprocess']['num_frames']))
    val_ds = FileListDataset(val_files, cfg['preprocess']['num_frames'],
                             transform=TemporalCrop(cfg['preprocess']['num_frames']))

    #Dataloaders
    sampler = make_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], sampler=sampler,
                              num_workers=cfg['num_workers'], collate_fn=collate_fn,
                              pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False,
                            num_workers=cfg['num_workers'], collate_fn=collate_fn,
                            pin_memory=True)

    # Model
    model = CNN_GRU_Detector(backbone_name=cfg['model']['backbone'],
                             pretrained=True,
                             hidden_size=cfg['model']['hidden_size']).to(device)

    #Optimizer & Loss
    opt = AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    criterion = nn.BCEWithLogitsLoss()

    #Scheduler
    sched_cfg = cfg['train']
    if sched_cfg['lr_scheduler'] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'])
    elif sched_cfg['lr_scheduler'] == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=sched_cfg['step_size'], gamma=sched_cfg['gamma'])
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)

    # Mixed precision
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available() and sched_cfg['use_amp'])

    #Checkpoints
    ckpt_dir = Path(cfg.get('checkpoint_dir', './checkpoints'))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = -1
    patience = sched_cfg['early_stopping_patience']
    no_improve = 0

    # ------------------- Training loop -------------------
    for epoch in range(cfg['epochs']):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['epochs']}")
        for frames, labels in pbar:
            frames, labels = frames.to(device), labels.to(device)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(frames)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
            pbar.set_postfix(loss=np.mean(losses))

        val_acc = evaluate_epoch(model, val_loader, device)
        print(f"Epoch {epoch+1}/{cfg['epochs']} val_acc={val_acc:.4f}")
        scheduler.step(val_acc if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) else None)

        # Save best model
        if val_acc > best_val:
            best_val = val_acc
            no_improve = 0
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        'optimizer_state': opt.state_dict(), 'val_acc': val_acc},
                       ckpt_dir / 'best.pth')
            print("Saved best checkpoint.")
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping triggered.")
                break

    print(f"Training complete. Best val_acc={best_val:.4f}")

if __name__ == "__main__":
    config_path = "./configs/config.yaml"
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {
            'preprocessed_root': "/content/drive/MyDrive/preprocessed",
            'batch_size': 4,
            'epochs': 30,
            'num_workers': 2,
            'lr': 1e-4,
            'weight_decay': 1e-4,
            'checkpoint_dir': '/content/drive/MyDrive/checkpoints',
            'preprocess': {'num_frames': 32},
            'model': {'backbone': 'resnet18', 'hidden_size': 256},
            'train': {'lr_scheduler': 'cosine', 'use_amp': True,
                      'early_stopping_patience': 5, 'step_size': 3, 'gamma': 0.5}
        }

    train(cfg)
