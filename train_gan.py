"""Small DCGAN trainer for 64x64 defect image crops.
Dataset: put training images (PNG/JPG) in data/gan_images/.
This script learns from supplied images; it does not work meaningfully with an empty folder.
"""
from pathlib import Path
import argparse, os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "gan_images"
OUT = BASE / "outputs" / "gan"
MODEL = BASE / "models" / "dcgan_generator.pth"
IMG_SIZE, LATENT, FEATURES = 64, 100, 64

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if not DATA.exists() or not any(p.suffix.lower() in {".png",".jpg",".jpeg",".webp"} for p in DATA.rglob("*")):
        raise SystemExit("No images found. Add real/cropped training images under data/gan_images/ first.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tfm = transforms.Compose([transforms.Resize(IMG_SIZE), transforms.CenterCrop(IMG_SIZE),
                              transforms.ToTensor(), transforms.Normalize((0.5,)*3,(0.5,)*3)])
    # ImageFolder expects class subfolders directly under data/gan_images/.
    ds = datasets.ImageFolder(str(DATA), transform=tfm)
    if len(ds) == 0:
        raise SystemExit("For ImageFolder, create data/gan_images/defect/ and put images inside that subfolder.")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)
    G = nn.Sequential(
        nn.ConvTranspose2d(LATENT, FEATURES*8, 4, 1, 0, bias=False), nn.BatchNorm2d(FEATURES*8), nn.ReLU(True),
        nn.ConvTranspose2d(FEATURES*8, FEATURES*4, 4, 2, 1, bias=False), nn.BatchNorm2d(FEATURES*4), nn.ReLU(True),
        nn.ConvTranspose2d(FEATURES*4, FEATURES*2, 4, 2, 1, bias=False), nn.BatchNorm2d(FEATURES*2), nn.ReLU(True),
        nn.ConvTranspose2d(FEATURES*2, FEATURES, 4, 2, 1, bias=False), nn.BatchNorm2d(FEATURES), nn.ReLU(True),
        nn.ConvTranspose2d(FEATURES, 3, 4, 2, 1, bias=False), nn.Tanh())
    D = nn.Sequential(
        nn.Conv2d(3, FEATURES, 4, 2, 1, bias=False), nn.LeakyReLU(.2, inplace=True),
        nn.Conv2d(FEATURES, FEATURES*2, 4, 2, 1, bias=False), nn.BatchNorm2d(FEATURES*2), nn.LeakyReLU(.2, inplace=True),
        nn.Conv2d(FEATURES*2, FEATURES*4, 4, 2, 1, bias=False), nn.BatchNorm2d(FEATURES*4), nn.LeakyReLU(.2, inplace=True),
        nn.Conv2d(FEATURES*4, FEATURES*8, 4, 2, 1, bias=False), nn.BatchNorm2d(FEATURES*8), nn.LeakyReLU(.2, inplace=True),
        nn.Conv2d(FEATURES*8, 1, 4, 1, 0, bias=False), nn.Sigmoid())
    G, D = G.to(device), D.to(device)
    criterion = nn.BCELoss()
    optG = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))
    OUT.mkdir(parents=True, exist_ok=True); MODEL.parent.mkdir(parents=True, exist_ok=True)
    fixed = torch.randn(16, LATENT, 1, 1, device=device)
    for epoch in range(args.epochs):
        for real, _ in loader:
            real = real.to(device); b = real.size(0)
            real_y = torch.ones(b, device=device); fake_y = torch.zeros(b, device=device)
            D.zero_grad(set_to_none=True)
            loss_real = criterion(D(real).view(-1), real_y)
            noise = torch.randn(b, LATENT, 1, 1, device=device)
            fake = G(noise)
            loss_fake = criterion(D(fake.detach()).view(-1), fake_y)
            lossD = loss_real + loss_fake; lossD.backward(); optD.step()
            G.zero_grad(set_to_none=True)
            lossG = criterion(D(fake).view(-1), real_y); lossG.backward(); optG.step()
        with torch.no_grad(): save_image((G(fixed)+1)/2, OUT/f"epoch_{epoch+1:03d}.png", nrow=4)
        print(f"Epoch {epoch+1}/{args.epochs} | D={lossD.item():.3f} | G={lossG.item():.3f}")
    torch.save(G.state_dict(), MODEL)
    print(f"Saved generator weights to {MODEL}")
    print("Review generated samples visually. A low loss alone does not prove image quality.")
if __name__ == "__main__": main()
