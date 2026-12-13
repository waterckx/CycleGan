import os
import random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _list_images(folder):
    exts = (".jpg", ".jpeg", ".png")
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(exts)
    )


class UnpairedImageDataset(Dataset):
    """Unpaired A/B image dataset for 128x128 CycleGAN (summer2winter_yosemite)."""

    def __init__(self, root, split="train"):
        self.is_train = split == "train"
        self.paths_a = _list_images(os.path.join(root, f"{split}A"))
        self.paths_b = _list_images(os.path.join(root, f"{split}B"))

        if self.is_train:
            self.transform = transforms.Compose([
                transforms.Resize((143, 143)),
                transforms.RandomCrop(128),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])        


    def __len__(self):
        return max(len(self.paths_a), len(self.paths_b))
    def __getitem__(self, idx):
        path_a = self.paths_a[idx % len(self.paths_a)]
        path_b = random.choice(self.paths_b) if self.is_train else self.paths_b[idx % len(self.paths_b)]
        img_a = self.transform(Image.open(path_a).convert("RGB")) # no to tensor?
        img_b = self.transform(Image.open(path_b).convert("RGB")) # no to tensor?
        return img_a, img_b


def denorm(tensor):
    return ((tensor + 1.0)/ 2.0).clamp(0.0,1.0)