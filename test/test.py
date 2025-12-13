import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix, roc_curve, auc
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
results_dir = Path(cfg.get("results_dir","./results"))
results_dir.mkdir(parents=True, exist_ok=True)

# Load model checkpoint
model = CNN_GRU_Detector(backbone_name=cfg['model']['backbone'], pretrained=False, hidden_size=cfg['model']['hidden_size'])
ckpt = torch.load(Path(cfg['checkpoint_dir'])/"best.pth", map_location=device)
model.load_state_dict(ckpt['model_state'])
model.to(device)

def collate_fn(batch):
    frames = torch.stack([b[0] for b in batch], dim=0)
    labels = torch.stack([b[1] for b in batch], dim=0)
    return frames, labels

def evaluate_model(model, loader, device):
    model.eval()
    y_true=[]
    y_scores=[]
    with torch.no_grad():
        for frames, labels in loader:
            frames = frames.to(device)
            logits = model(frames)
            probs = torch.sigmoid(logits).cpu().numpy()
            y_scores.extend(probs.tolist())
            y_true.extend(labels.numpy().astype(int).tolist())
    y_pred=[1 if s>0.5 else 0 for s in y_scores]
    acc=accuracy_score(y_true,y_pred)
    precision, recall, f1,_=precision_recall_fscore_support(y_true,y_pred,average='binary')
    try:
        roc_auc = roc_auc_score(y_true, y_scores)
    except:
        roc_auc=float("nan")
    cm = confusion_matrix(y_true, y_pred)
    return dict(acc=acc, precision=precision, recall=recall, f1=f1, roc_auc=roc_auc, cm=cm, y_true=y_true, y_scores=y_scores)

def plot_roc(y_true,y_scores,save_path):
    fpr,tpr,_=roc_curve(y_true,y_scores)
    roc_auc=auc(fpr,tpr)
    plt.figure()
    plt.plot(fpr,tpr,label=f"AUC={roc_auc:.3f}")
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc='lower right')
    plt.savefig(save_path)
    plt.close()

def plot_cm(cm, save_path):
    plt.figure(figsize=(4,4))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    classes=["Real","Fake"]
    ticks=np.arange(len(classes))
    plt.xticks(ticks,classes,rotation=45)
    plt.yticks(ticks,classes)
    thresh=cm.max()/2.
    for i,j in np.ndindex(cm.shape):
        plt.text(j,i,format(cm[i,j],'d'), horizontalalignment='center', color='white' if cm[i,j]>thresh else 'black')
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

for split in ["val","test"]:
    folder = Path(cfg['preprocessed_root'])/split
    files = []
    for cls in ["real","fake"]:
        p = folder/cls
        if p.exists(): files += list(p.glob("*.npz"))
    if len(files)==0:
        print(f"No files for {split}")
        continue
    ds = DeepfakeNPZDataset(folder,num_frames=cfg['preprocess']['num_frames'])
    ds.files = files
    loader = DataLoader(ds,batch_size=cfg['batch_size'],shuffle=False,num_workers=cfg['num_workers'],collate_fn=collate_fn)
    metrics=evaluate_model(model,loader,device)
    print(f"{split} -> Acc {metrics['acc']:.4f}, Precision {metrics['precision']:.4f}, Recall {metrics['recall']:.4f}, F1 {metrics['f1']:.4f}, ROC-AUC {metrics['roc_auc']:.4f}")
    np.savez_compressed(results_dir/f"{split}_metrics.npz",**metrics)
    plot_roc(metrics['y_true'], metrics['y_scores'], str(results_dir/f"{split}_roc.png"))
    plot_cm(metrics['cm'], str(results_dir/f"{split}_cm.png"))
    print(f"Saved plots for {split} in {results_dir}")
