import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os

# ------------------------
# Device
# ------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------
# Hyperparameters
# ------------------------
image_size = 784  # 28x28
hidden_size = 256
noise_size = 100
num_epochs = 50
batch_size = 64
lr = 0.0002
sample_dir = 'samples'

# Create folder to save images
os.makedirs(sample_dir, exist_ok=True)

# ------------------------
# MNIST Dataset
# ------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # scale [-1,1]
])

train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    transform=transform,
    download=True
)

dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# ------------------------
# Models
# ------------------------
class Generator(nn.Module):
    def __init__(self, noise_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(noise_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return x

class Discriminator(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x

generator = Generator(noise_size, hidden_size, image_size).to(device)
discriminator = Discriminator(image_size, hidden_size).to(device)

# ------------------------
# Loss and Optimizers
# ------------------------
loss_fn = nn.BCELoss()
d_optimizer = optim.Adam(discriminator.parameters(), lr=lr)
g_optimizer = optim.Adam(generator.parameters(), lr=lr)

# ------------------------
# Training Loop
# ------------------------
for epoch in range(num_epochs):
    for i, (real_images, _) in enumerate(dataloader):
        batch_size_curr = real_images.size(0)
        real_images = real_images.view(batch_size_curr, -1).to(device)

        # Labels
        real_labels = torch.ones(batch_size_curr, 1).to(device)
        fake_labels = torch.zeros(batch_size_curr, 1).to(device)

        # -----------------------
        # Train Discriminator
        # -----------------------
        noise = torch.randn(batch_size_curr, noise_size).to(device)
        fake_images = generator(noise)

        d_real = discriminator(real_images)
        d_fake = discriminator(fake_images.detach())

        d_loss = loss_fn(d_real, real_labels) + loss_fn(d_fake, fake_labels)

        d_optimizer.zero_grad()
        d_loss.backward()
        d_optimizer.step()

        # -----------------------
        # Train Generator
        # -----------------------
        d_fake = discriminator(fake_images)
        g_loss = loss_fn(d_fake, real_labels)  # trick discriminator

        g_optimizer.zero_grad()
        g_loss.backward()
        g_optimizer.step()

        # -----------------------
        # Print progress
        # -----------------------
        if (i + 1) % 200 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(dataloader)}], "
                  f"D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}")

    # Save generated images at the end of each epoch
    with torch.no_grad():
        test_noise = torch.randn(64, noise_size).to(device)
        generated = generator(test_noise).view(-1, 1, 28, 28)
        save_image(generated, os.path.join(sample_dir, f'epoch_{epoch+1}.png'), normalize=True)

print("Training finished. Generated images are saved in the 'samples/' folder.")
