from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from torchvision.utils import save_image, make_grid
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import os
import torchvision.transforms as transforms
from torch.utils.data import Dataset
from PIL import Image


class ResidualConvBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, is_res: bool = False
    ) -> None:
        super().__init__()

        # Check if input and output channels are the same for the residual connection
        self.same_channels = in_channels == out_channels

        # Flag for whether or not to use residual connection
        self.is_res = is_res

        # First convolutional layer
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1),   # 3x3 kernel with stride 1 and padding 1
            nn.BatchNorm2d(out_channels),   # Batch normalization
            nn.GELU(),   # GELU activation function
        )

        # Second convolutional layer
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, 1, 1),   # 3x3 kernel with stride 1 and padding 1
            nn.BatchNorm2d(out_channels),   # Batch normalization
            nn.GELU(),   # GELU activation function
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # If using residual connection
        if self.is_res:
            # Apply first convolutional layer
            x1 = self.conv1(x)

            # Apply second convolutional layer
            x2 = self.conv2(x1)

            # Reuse the projected features when the channel counts differ.
            # This keeps the residual deterministic and preserves checkpoint keys.
            out = (x if self.same_channels else x1) + x2

            # Normalize output tensor
            return out / 1.414

        # If not using residual connection, return output of second convolutional layer
        else:
            x1 = self.conv1(x)
            x2 = self.conv2(x1)
            return x2

    # Method to get the number of output channels for this block
    def get_out_channels(self):
        return self.conv2[0].out_channels

    # Method to set the number of output channels for this block
    def set_out_channels(self, out_channels):
        self.conv1[0].out_channels = out_channels
        self.conv2[0].in_channels = out_channels
        self.conv2[0].out_channels = out_channels

        

class UnetUp(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UnetUp, self).__init__()
        
        # Create a list of layers for the upsampling block
        # The block consists of a ConvTranspose2d layer for upsampling, followed by two ResidualConvBlock layers
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, 2, 2),
            ResidualConvBlock(out_channels, out_channels),
            ResidualConvBlock(out_channels, out_channels),
        ]
        
        # Use the layers to create a sequential model
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip):
        # Concatenate the input tensor x with the skip connection tensor along the channel dimension
        x = torch.cat((x, skip), 1)
        
        # Pass the concatenated tensor through the sequential model and return the output
        x = self.model(x)
        return x

    
class UnetDown(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UnetDown, self).__init__()
        
        # Create a list of layers for the downsampling block
        # Each block consists of two ResidualConvBlock layers, followed by a MaxPool2d layer for downsampling
        layers = [ResidualConvBlock(in_channels, out_channels), ResidualConvBlock(out_channels, out_channels), nn.MaxPool2d(2)]
        
        # Use the layers to create a sequential model
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        # Pass the input through the sequential model and return the output
        return self.model(x)

class EmbedFC(nn.Module):
    def __init__(self, input_dim, emb_dim):
        super(EmbedFC, self).__init__()
        '''
        This class defines a generic one layer feed-forward neural network for embedding input data of
        dimensionality input_dim to an embedding space of dimensionality emb_dim.
        '''
        self.input_dim = input_dim
        
        # define the layers for the network
        layers = [
            nn.Linear(input_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        ]
        
        # create a PyTorch sequential model consisting of the defined layers
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        # flatten the input tensor
        x = x.view(-1, self.input_dim)
        # apply the model layers to the flattened tensor
        return self.model(x)
    
def unorm(x):
    # unity norm. results in range of [0,1]
    # assume x (h,w,3)
    xmax = x.max((0,1))
    xmin = x.min((0,1))
    return(x - xmin)/(xmax - xmin)

def norm_all(store, n_t, n_s):
    # runs unity norm on all timesteps of all samples
    nstore = np.zeros_like(store)
    for t in range(n_t):
        for s in range(n_s):
            nstore[t,s] = unorm(store[t,s])
    return nstore

def norm_torch(x_all):
    # runs unity norm on all timesteps of all samples
    # input is (n_samples, 3,h,w), the torch image format
    x = x_all.cpu().numpy()
    xmax = x.max((2,3))
    xmin = x.min((2,3))
    xmax = np.expand_dims(xmax,(2,3)) 
    xmin = np.expand_dims(xmin,(2,3))
    nstore = (x - xmin)/(xmax - xmin)
    return torch.from_numpy(nstore)

def gen_tst_context(n_cfeat):
    """
    Generate test context vectors
    """
    vec = torch.tensor([
    [1,0,0,0,0], [0,1,0,0,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1],  [0,0,0,0,0],      # human, non-human, food, spell, side-facing
    [1,0,0,0,0], [0,1,0,0,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1],  [0,0,0,0,0],      # human, non-human, food, spell, side-facing
    [1,0,0,0,0], [0,1,0,0,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1],  [0,0,0,0,0],      # human, non-human, food, spell, side-facing
    [1,0,0,0,0], [0,1,0,0,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1],  [0,0,0,0,0],      # human, non-human, food, spell, side-facing
    [1,0,0,0,0], [0,1,0,0,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1],  [0,0,0,0,0],      # human, non-human, food, spell, side-facing
    [1,0,0,0,0], [0,1,0,0,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1],  [0,0,0,0,0]]      # human, non-human, food, spell, side-facing
    )
    return len(vec), vec

def plot_grid(x,n_sample,n_rows,save_dir,w):
    # x:(n_sample, 3, h, w)
    ncols = n_sample//n_rows
    grid = make_grid(norm_torch(x), nrow=ncols)  # curiously, nrow is number of columns.. or number of items in the row.
    save_image(grid, save_dir + f"run_image_w{w}.png")
    print('saved image at ' + save_dir + f"run_image_w{w}.png")
    return grid

def plot_sample(x_gen_store,n_sample,nrows,save_dir, fn,  w, save=False):
    ncols = n_sample//nrows
    sx_gen_store = np.moveaxis(x_gen_store,2,4)                               # change to Numpy image format (h,w,channels) vs (channels,h,w)
    nsx_gen_store = norm_all(sx_gen_store, sx_gen_store.shape[0], n_sample)   # unity norm to put in range [0,1] for np.imshow
    
    # create gif of images evolving over time, based on x_gen_store
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, sharex=True, sharey=True,figsize=(ncols,nrows))
    def animate_diff(i, store):
        print(f'gif animating frame {i} of {store.shape[0]}', end='\r')
        plots = []
        for row in range(nrows):
            for col in range(ncols):
                axs[row, col].clear()
                axs[row, col].set_xticks([])
                axs[row, col].set_yticks([])
                plots.append(axs[row, col].imshow(store[i,(row*ncols)+col]))
        return plots
    ani = FuncAnimation(fig, animate_diff, fargs=[nsx_gen_store],  interval=200, blit=False, repeat=True, frames=nsx_gen_store.shape[0]) 
    plt.close()
    if save:
        ani.save(save_dir + f"{fn}_w{w}.gif", dpi=100, writer=PillowWriter(fps=5))
        print('saved gif at ' + save_dir + f"{fn}_w{w}.gif")
    return ani


class CustomDataset(Dataset):
    def __init__(self, sfilename, lfilename, transform, null_context=False):
        self.sprites = np.load(sfilename)
        self.slabels = np.load(lfilename)
        print(f"sprite shape: {self.sprites.shape}")
        print(f"labels shape: {self.slabels.shape}")
        self.transform = transform
        self.null_context = null_context
        self.sprites_shape = self.sprites.shape
        self.slabel_shape = self.slabels.shape
                
    # Return the number of images in the dataset
    def __len__(self):
        return len(self.sprites)
    
    # Get the image and label at a given index
    def __getitem__(self, idx):
        # Return the image and label as a tuple
        if self.transform:
            image = self.transform(self.sprites[idx])
            if self.null_context:
                label = torch.tensor(0).to(torch.int64)
            else:
                label = torch.tensor(self.slabels[idx]).to(torch.int64)
        return (image, label)

    def getshapes(self):
        # return shapes of data and labels
        return self.sprites_shape, self.slabel_shape

transform = transforms.Compose([
    transforms.ToTensor(),                # from [0,255] to range [0.0,1.0]
    transforms.Normalize((0.5,), (0.5,))  # range [-1,1]

])


COURSE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = COURSE_DIR / "models"
DATA_DIR = COURSE_DIR / "data"
SPRITE_CLASSES = ("Hero", "Non-hero", "Food", "Spell", "Side-facing")


class ContextUnet(nn.Module):
    """Predict noise given a noisy sprite, a timestep and optional context."""

    def __init__(self, in_channels=3, n_feat=64, n_cfeat=5, height=16):
        super().__init__()
        self.in_channels = in_channels
        self.n_feat = n_feat
        self.n_cfeat = n_cfeat
        self.h = height
        self.init_conv = ResidualConvBlock(in_channels, n_feat, is_res=True)
        self.down1 = UnetDown(n_feat, n_feat)
        self.down2 = UnetDown(n_feat, 2 * n_feat)
        self.to_vec = nn.Sequential(nn.AvgPool2d(height // 4), nn.GELU())
        self.timeembed1 = EmbedFC(1, 2 * n_feat)
        self.timeembed2 = EmbedFC(1, n_feat)
        self.contextembed1 = EmbedFC(n_cfeat, 2 * n_feat)
        self.contextembed2 = EmbedFC(n_cfeat, n_feat)
        self.up0 = nn.Sequential(
            nn.ConvTranspose2d(2 * n_feat, 2 * n_feat, height // 4, height // 4),
            nn.GroupNorm(8, 2 * n_feat),
            nn.ReLU(),
        )
        self.up1 = UnetUp(4 * n_feat, n_feat)
        self.up2 = UnetUp(2 * n_feat, n_feat)
        self.out = nn.Sequential(
            nn.Conv2d(2 * n_feat, n_feat, 3, 1, 1),
            nn.GroupNorm(8, n_feat),
            nn.ReLU(),
            nn.Conv2d(n_feat, in_channels, 3, 1, 1),
        )

    def forward(self, x, t, c=None):
        initial = self.init_conv(x)
        down1 = self.down1(initial)
        down2 = self.down2(down1)
        if c is None:
            c = x.new_zeros((x.size(0), self.n_cfeat))

        time1 = self.timeembed1(t)[:, :, None, None]
        time2 = self.timeembed2(t)[:, :, None, None]
        context1 = self.contextembed1(c)[:, :, None, None]
        context2 = self.contextembed2(c)[:, :, None, None]

        up1 = self.up0(self.to_vec(down2))
        up2 = self.up1(context1 * up1 + time1, down2)
        up3 = self.up2(context2 * up2 + time2, down1)
        return self.out(torch.cat((up3, initial), dim=1))


class NoiseSchedule:
    def __init__(self, timesteps, beta_start, beta_end, device):
        self.timesteps = timesteps
        self.beta = torch.linspace(beta_start, beta_end, timesteps + 1, device=device)
        self.beta[0] = 0
        self.alpha = 1 - self.beta
        self.alpha_bar = self.alpha.cumprod(dim=0)
        self.signal_scale = self.alpha_bar.sqrt()
        self.noise_scale = (1 - self.alpha_bar).sqrt()
        self.step_std = self.beta.sqrt()
        self.inverse_alpha_scale = self.alpha.rsqrt()
        self.reverse_noise_scale = self.beta[1:] / self.noise_scale[1:]

    def perturb(self, x, t, noise):
        """Draw x_t directly from the forward process given x_0 and noise."""
        return (self.signal_scale[t, None, None, None] * x
                + self.noise_scale[t, None, None, None] * noise)

    def ddpm_step(self, x, t, predicted_noise, noise=0):
        mean = (x - self.reverse_noise_scale[t - 1] * predicted_noise) * self.inverse_alpha_scale[t]
        return mean + self.step_std[t] * noise

    def ddim_step(self, x, t, previous_t, predicted_noise):
        clean = (x - self.noise_scale[t] * predicted_noise) / self.signal_scale[t]
        return self.signal_scale[previous_t] * clean + self.noise_scale[previous_t] * predicted_noise


@torch.inference_mode()
def sample_sprites(model, schedule, n_sample, *, context=None, ddim_steps=None,
                   inject_noise=True, seed=7, save_rate=100):
    """Sample with DDPM, or deterministic DDIM on a shorter schedule."""
    model.eval()
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    size = (n_sample, model.in_channels, model.h, model.h)
    images = torch.randn(size, generator=rng, device=device)
    images = images.contiguous(memory_format=torch.channels_last)
    if context is not None:
        context = context.to(images)
        if context.shape != (n_sample, model.n_cfeat):
            raise ValueError("Provide one context vector per sprite")

    timesteps = schedule.timesteps
    if ddim_steps is None:
        times = list(range(timesteps, -1, -1))
    else:
        if not 1 <= ddim_steps <= timesteps:
            raise ValueError("DDIM step count must be between 1 and the number of timesteps")
        times = torch.linspace(timesteps, 0, ddim_steps + 1).round().int().tolist()

    frames = [(timesteps, images.cpu())]
    for i, t in enumerate(times[:-1]):
        previous_t = times[i + 1]
        normalized_t = images.new_full((n_sample,), t / timesteps)
        predicted_noise = model(images, normalized_t, context)
        if ddim_steps is None:
            noise = (torch.randn(size, generator=rng, device=device)
                     if inject_noise and t > 1 else 0)
            images = schedule.ddpm_step(images, t, predicted_noise, noise)
        else:
            images = schedule.ddim_step(images, t, previous_t, predicted_noise)
        if previous_t % save_rate == 0:
            frames.append((previous_t, images.cpu()))
    return images, frames


def load_sprite_model(filename, device):
    model = ContextUnet().to(device=device, memory_format=torch.channels_last)
    state = torch.load(MODEL_DIR / filename, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def sprite_loader(n_sprites, batch_size, seed=42):
    rng = np.random.default_rng(seed)
    originals = np.load(DATA_DIR / "sprites_1788_16x16.npy", mmap_mode="r")
    labels = np.load(DATA_DIR / "sprite_labels_nc_1788_16x16.npy", mmap_mode="r")
    indices = rng.choice(len(originals), size=n_sprites, replace=False)
    images = torch.from_numpy(originals[indices]).float().mul_(2 / 255).sub_(1)
    images = images.permute(0, 3, 1, 2)
    contexts = torch.from_numpy(labels[indices]).float()
    dataset = torch.utils.data.TensorDataset(images, contexts)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )


def train_sprites(model, schedule, loader, epochs, lr, *, context_drop=None,
                  checkpoint_path=None):
    """Fit the noise predictor. A context drop probability also enables conditioning."""
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        model.train()
        optimizer.param_groups[0]["lr"] = lr * (1 - epoch / epochs)
        total_loss = 0
        for images, labels in loader:
            images = images.to(device=device, memory_format=torch.channels_last)
            context = None
            if context_drop is not None:
                keep = torch.rand(len(images), 1, device=device) >= context_drop
                context = labels.to(images) * keep

            noise = torch.randn_like(images)
            steps = torch.randint(1, schedule.timesteps + 1, (len(images),), device=device)
            perturbed = schedule.perturb(images, steps, noise)
            prediction = model(perturbed, steps / schedule.timesteps, context)
            loss = nn.functional.mse_loss(prediction, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)

        history.append(total_loss / len(loader.dataset))
        print(f"Epoch {epoch + 1}/{epochs} | Noise MSE: {history[-1]:.5f}", flush=True)
        if checkpoint_path is not None and ((epoch + 1) % 4 == 0 or epoch + 1 == epochs):
            torch.save(model.state_dict(), checkpoint_path)

    return history


def show_sprites(images, title, *, columns=8, labels=None):
    images = images.detach().cpu().mul(0.5).add(0.5).clamp(0, 1)
    rows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(1.35 * columns, 1.45 * rows),
                             squeeze=False)
    fig.suptitle(title)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < len(images):
            ax.imshow(images[i].permute(1, 2, 0).numpy(), interpolation="nearest")
            if labels is not None:
                ax.set_title(labels[i], fontsize=9)
    fig.tight_layout()
    plt.show()


def show_denoising(frames, title, examples=8):
    images = torch.cat([images[:examples] for _, images in frames])
    labels = [f"t = {t}" if i == 0 else "" for t, _ in frames for i in range(examples)]
    show_sprites(images, title, columns=examples, labels=labels)


def animate_denoising(frames, examples=8):
    """Return a self-contained GIF that can be saved in notebook output."""
    from io import BytesIO

    from IPython.display import Image as NotebookImage
    from PIL import ImageDraw

    images = []
    for t, sprites in frames:
        rgb = sprites[:examples].mul(0.5).add(0.5).clamp(0, 1)
        grid = make_grid(rgb, nrow=min(examples, 8), padding=2, pad_value=1)
        frame = Image.fromarray(grid.mul(255).byte().permute(1, 2, 0).numpy())
        frame = frame.resize((frame.width * 4, frame.height * 4), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (frame.width, frame.height + 22), "white")
        canvas.paste(frame, (0, 22))
        ImageDraw.Draw(canvas).text((4, 4), f"t = {t}", fill="black")
        images.append(canvas)
    buffer = BytesIO()
    images[0].save(buffer, format="GIF", save_all=True, append_images=images[1:],
                   duration=350, loop=0)
    return NotebookImage(data=buffer.getvalue(), format="gif", embed=True)
