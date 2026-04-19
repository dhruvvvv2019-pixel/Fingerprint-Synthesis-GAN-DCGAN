import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

latent_dim = 100
batch_size = 64
epochs = 20
img_size = 64

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

dataset = datasets.ImageFolder("dataset/", transform=transform)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(512, 1, 4, 1, 0),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).view(x.size(0), 1)

G = Generator().to(device)
D = Discriminator().to(device)

loss_fn = nn.BCELoss()
opt_G = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))

os.makedirs("outputs/dcgan", exist_ok=True)

for epoch in range(epochs):
    for imgs, _ in loader:
        imgs = imgs.to(device)
        batch = imgs.size(0)

        real = torch.ones(batch, 1).to(device)
        fake = torch.zeros(batch, 1).to(device)

        z = torch.randn(batch, latent_dim, 1, 1).to(device)
        fake_imgs = G(z)

        loss_D = loss_fn(D(imgs), real) + loss_fn(D(fake_imgs.detach()), fake)
        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        loss_G = loss_fn(D(fake_imgs), real)
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

    if (epoch+1) % 5 == 0:
        with torch.no_grad():
            z = torch.randn(16, latent_dim, 1, 1).to(device)
            fake_imgs = (G(z) + 1) / 2
            for i, img in enumerate(fake_imgs):
                save_image(img, f"outputs/dcgan/epoch_{epoch+1}_{i}.png")

torch.save(G.state_dict(), "dcgan_generator.pth")