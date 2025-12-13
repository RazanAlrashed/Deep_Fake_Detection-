import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix, roc_curve, auc
from tqdm import tqdm
import matplotlib.pyplot as plt
# Setup

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Paths

preprocessed_root = "/content/drive/MyDrive/preprocessed"
checkpoint_path = "/content/drive/MyDrive/checkpoints/best.pth"
results_dir = Path("/content/drive/MyDrive/results")
results_dir.mkdir(parents=True, exist_ok=True)

# Dataset Class

class DeepfakeNPZDataset(Dataset):
    def __init__(self, files):
        self.files = files
        if len(self.files) == 0:
            raise ValueError("No .npz files provided")
        print(f"Loaded {len(self.files)} samples")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f = self.files[idx]
        d = np.load(str(f))
        frames, label = d['frames'].astype(np.float32), int(d['label'])
        frames = torch.from_numpy(frames)
        return frames, torch.tensor(label, dtype=torch.float32)

# Collect test files recursively
test_folder = Path(preprocessed_root) / "test"
all_npz_files = list(test_folder.rglob("*.npz"))
if len(all_npz_files) == 0:
    raise ValueError(f"No .npz files found recursively under {test_folder}")
print(f"Found {len(all_npz_files)} npz files in subfolders")

# Create dataset
ds = DeepfakeNPZDataset(all_npz_files)

# Load Model

model = CNN_GRU_Detector(backbone_name="resnet18", pretrained=False, hidden_size=256)
ckpt = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(ckpt["model_state"])
model.to(device)
model.eval()
print("Model loaded successfully.")

# Dataloader
def collate_fn(batch):
    frames = torch.stack([b[0] for b in batch], dim=0)
    labels = torch.stack([b[1] for b in batch], dim=0)
    return frames, labels

loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn)

# Evaluation
y_true, y_scores = [], []

with torch.no_grad():
    for frames, labels in tqdm(loader):
        frames = frames.to(device)
        logits = model(frames)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        y_scores.extend(probs.tolist())
        y_true.extend(labels.numpy().astype(int).tolist())

y_pred = [1 if s > 0.5 else 0 for s in y_scores]

# Metrics
acc = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
roc_auc_val = roc_auc_score(y_true, y_scores)
cm = confusion_matrix(y_true, y_pred)

print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc_val:.4f}")
print("Confusion Matrix:\n", cm)

# Plots
fpr, tpr, _ = roc_curve(y_true, y_scores)
roc_auc_val = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC={roc_auc_val:.3f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig(results_dir / "test_roc.png")
plt.close()

plt.figure(figsize=(4,4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()
classes = ["Real","Fake"]
ticks = np.arange(len(classes))
plt.xticks(ticks, classes, rotation=45)
plt.yticks(ticks, classes)
for i,j in np.ndindex(cm.shape):
    plt.text(j,i,format(cm[i,j],'d'), ha='center', color='white' if cm[i,j]>cm.max()/2. else 'black')
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(results_dir / "test_cm.png")
plt.close()

print(f"All evaluation results and plots saved to: {results_dir}")
