import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class HAM10000Dataset(Dataset):
    def __init__(self, csv_file, img_dirs, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dirs = img_dirs
        self.transform = transform
        self.label_map = {v: i for i, v in enumerate(self.df['dx'].unique())}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.df.iloc[idx]['image_id']
        img_path = None
        for folder in self.img_dirs:
            candidate = os.path.join(folder, img_id + '.jpg')
            if os.path.exists(candidate):
                img_path = candidate
                break
        image = Image.open(img_path).convert('RGB')
        label = self.label_map[self.df.iloc[idx]['dx']]
        if self.transform:
            image = self.transform(image)
        return image, label