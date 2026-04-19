import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

latent_dim = 100
img_size = 64
batch_size = 64
epochs = 20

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
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, img_size*img_size),
            nn.Tanh()
        )

    def forward(self, z):
        img = self.model(z)
        return img.view(z.size(0), 1, img_size, img_size)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(img_size*img_size, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        return self.model(img)

G = Generator().to(device)
D = Discriminator().to(device)

loss_fn = nn.BCELoss()
opt_G = torch.optim.Adam(G.parameters(), lr=0.0002)
opt_D = torch.optim.Adam(D.parameters(), lr=0.0002)

os.makedirs("outputs/gan", exist_ok=True)

for epoch in range(epochs):
    for imgs, _ in loader:
        imgs = imgs.to(device)
        batch = imgs.size(0)

        real = torch.ones(batch, 1).to(device)
        fake = torch.zeros(batch, 1).to(device)

        z = torch.randn(batch, latent_dim).to(device)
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
            z = torch.randn(16, latent_dim).to(device)
            fake_imgs = (G(z) + 1) / 2
            for i, img in enumerate(fake_imgs):
                save_image(img, f"outputs/gan/epoch_{epoch+1}_{i}.png")

torch.save(G.state_dict(), "gan_generator.pth")