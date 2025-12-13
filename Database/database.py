import torch
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
import random

class DeepfakeNPZDataset(Dataset):
    def __init__(self, folder, num_frames=32, transform=None, preload=False):
        self.folder = Path(folder)
        self.files = list(self.folder.glob("*.npz"))
        self.num_frames = num_frames
        self.transform = transform
        self.preload = preload
        self.cache = {}
        if self.preload:
            for f in self.files:
                d = np.load(str(f))
                self.cache[str(f)] = (d['frames'].astype(np.float32), int(d['label']))
            print(f"Preloaded {len(self.cache)} files into memory.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f = self.files[idx]
        if self.preload and str(f) in self.cache:
            frames, label = self.cache[str(f)]
        else:
            d = np.load(str(f))
            frames, label = d['frames'].astype(np.float32), int(d['label'])
        frames = torch.from_numpy(frames)
        if self.transform:
            frames = self.transform(frames)
        return frames, torch.tensor(label, dtype=torch.float32)

class TemporalCrop:
    def __init__(self, num_frames=32):
        self.num_frames = num_frames
    def __call__(self, frames):
        T = frames.shape[0]
        if T == self.num_frames:
            return frames
        elif T > self.num_frames:
            start = random.randint(0, T - self.num_frames)
            return frames[start:start+self.num_frames]
        else:
            pad = self.num_frames - T
            last = frames[-1].unsqueeze(0).repeat(pad,1,1,1)
            return torch.cat([frames, last], dim=0)
