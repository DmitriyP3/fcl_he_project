"""Image -> CLS feature of the frozen ViT of the active profile (core/profile.py: ViT-Tiny in v1,
ViT-Small in v2), as in scripts/prepare_features.py."""
from __future__ import annotations

import numpy as np


class Featurizer:

    def __init__(self):
        import timm
        import torch
        import torchvision.transforms as T
        self.torch, self.T = torch, T
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        import os
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from core.profile import BACKBONE
        self.model = timm.create_model(BACKBONE, pretrained=True, num_classes=0).eval().to(self.device)

    def transform(self, channels):
        T = self.T
        return T.Compose([
            T.Resize((224, 224)),
            T.Grayscale(num_output_channels=3) if channels == 1 else T.Lambda(lambda x: x),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    @staticmethod
    def to_medmnist(img, channels, downscale=True):
        """Convert a raw image to the input the model was trained on: the MedMNIST resolution of the
        profile (v1: 28x28, v2: 224x224), 1 or 3 channels."""
        import os
        import sys

        from PIL import Image
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from core.profile import MEDMNIST_SIZE
        img = img.convert("L" if channels == 1 else "RGB")
        if downscale and img.size != (MEDMNIST_SIZE, MEDMNIST_SIZE):
            img = img.resize((MEDMNIST_SIZE, MEDMNIST_SIZE), Image.BICUBIC)
        return img

    def features(self, pil_images, channels, batch=64):
        tf = self.transform(channels)
        out = []
        with self.torch.no_grad():
            for s in range(0, len(pil_images), batch):
                x = self.torch.stack([tf(im) for im in pil_images[s:s + batch]]).to(self.device)
                f = self.torch.nn.functional.normalize(self.model(x), dim=1)
                out.append(f.cpu().numpy().astype(np.float32))
        return np.concatenate(out)
