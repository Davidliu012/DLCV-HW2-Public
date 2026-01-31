import torch
import torchvision
import matplotlib.pyplot as plt
import torch.nn.functional as F
import math
from torchvision import transforms
from torch.utils.data import DataLoader
import numpy as np
from torch import nn

import os

from torchvision.utils import save_image

IMG_SIZE = 28

in_channels = 3  # Input image channels (e.g., RGB)
out_channels = 3  # Output image channels
height = 28  # Height of the input image
width = 28  # Width of the input image
time_embed_dim = 64  # Time embedding dimension
cond_embed_dim = 2  # Condition embedding dimension

import argparse


parser = argparse.ArgumentParser()
parser.add_argument(
    "--output_folder",
    type=str,
    nargs="?",
    help="dir to write results to",
    default="outputs/txt2img-samples",
)
args = parser.parse_args()

OUTPUT_DIR = args.output_folder
os.makedirs(OUTPUT_DIR, exist_ok=True)


class ConditionEmbedding(nn.Module):

    def __init__(self, condition_dim, embedding_dim):

        super(ConditionEmbedding, self).__init__()

        self.silu = nn.SiLU()  # SiLU activation layer

        self.linear = nn.Linear(condition_dim, embedding_dim)  # Linear transformation

    def forward(self, condition):

        # Apply SiLU activation before the linear layer

        return self.silu(self.linear(condition))


# Sinusoidal time embedding function


def sinusoidal_time_embedding(timesteps, embedding_dim):

    # Move the timesteps tensor to the same device as the embedding computations

    device = timesteps.device  # Get the device of the timesteps tensor
    half_dim = embedding_dim // 2

    # Create the exponential decay based on half_dim

    emb = torch.exp(
        torch.arange(half_dim, dtype=torch.float32, device=device)
        * -(math.log(10000.0) / half_dim)
    )

    emb = timesteps[:, None].to(device) * emb[None, :]  # Shape: [batch_size, half_dim]

    return torch.cat(
        [torch.sin(emb), torch.cos(emb)], dim=-1
    )  # Shape: [batch_size, embedding_dim]


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        time_embed_dim,
        cond_embed_dim,
        kernel_size=3,
        padding=1,
        num_groups=32,
        dropout=0.0,
    ):

        super(ConvBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)

        self.residual_conv = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
            if in_channels != out_channels
            else nn.Identity()
        )

        self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

        self.silu = nn.SiLU()

        self.time_embed = nn.Linear(time_embed_dim, out_channels)
        self.cond_embed = nn.Linear(cond_embed_dim, out_channels)

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x, t_embed, cond_embed, unconditional=False):

        residual = self.residual_conv(x)

        x = self.conv1(x)
        x = self.norm1(x)
        x = x + self.time_embed(t_embed).unsqueeze(-1).unsqueeze(-1)

        if not unconditional:
            x = x + self.cond_embed(cond_embed).unsqueeze(-1).unsqueeze(-1)

        x = self.silu(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.silu(x)

        x = x + residual
        return x


class UNetConditional(nn.Module):

    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        base_channels=128,
        time_embed_dim=64,
        cond_embed_dim=2,
    ):

        super(UNetConditional, self).__init__()

        embedding_dim = time_embed_dim

        self.embedding_dim = embedding_dim

        # Time embedding

        self.time_embedding = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
        )

        # Condition embedding

        self.condition_embedding = ConditionEmbedding(cond_embed_dim, embedding_dim)

        # Encoder

        self.enc1 = ConvBlock(in_channels, base_channels, embedding_dim, embedding_dim)

        self.enc2 = ConvBlock(
            base_channels, base_channels * 2, embedding_dim, embedding_dim
        )

        self.enc3 = ConvBlock(
            base_channels * 2, base_channels * 4, embedding_dim, embedding_dim
        )

        # Decoder

        self.dec1 = ConvBlock(
            base_channels * 8, base_channels * 4, embedding_dim, embedding_dim
        )

        self.dec2 = ConvBlock(
            base_channels * 4, base_channels * 2, embedding_dim, embedding_dim
        )

        self.dec3 = ConvBlock(
            base_channels * 2, base_channels, embedding_dim, embedding_dim
        )

        # Bottleneck

        self.bottleneck = ConvBlock(
            base_channels * 4, base_channels * 8, embedding_dim, embedding_dim
        )

        # Max Pooling and Upsampling layers

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.upsample1 = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 2, kernel_size=2, stride=2
        )

        self.upsample2 = nn.ConvTranspose2d(
            base_channels * 2, base_channels, kernel_size=2, stride=2
        )

        # Output layer for noise prediction

        self.output_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x, timesteps, conditions, unconditional=False):

        # Get time embedding

        t_embed = sinusoidal_time_embedding(timesteps, self.embedding_dim)

        t_embed = self.time_embedding(t_embed)

        # Get condition embedding

        cond_embed = self.condition_embedding(conditions)

        # Encoder

        enc1 = self.enc1(
            x, t_embed, cond_embed, unconditional
        )  # -> [batch, base_channels, 28, 28]

        enc2 = self.enc2(
            self.pool(enc1), t_embed, cond_embed, unconditional
        )  # -> [batch, base_channels*2, 14, 14]

        enc3 = self.enc3(
            self.pool(enc2), t_embed, cond_embed, unconditional
        )  # -> [batch, base_channels*4, 7, 7]

        # Bottleneck

        bottleneck = self.bottleneck(
            enc3, t_embed, cond_embed, unconditional
        )  # -> [batch, base_channels*8, 7, 7]

        # Decoder with skip connections

        dec1 = self.dec1(
            bottleneck, t_embed, cond_embed, unconditional
        )  # -> [batch, base_channels*4, 7, 7]

        dec2 = self.dec2(
            torch.cat([self.upsample1(dec1), enc2], dim=1),
            t_embed,
            cond_embed,
            unconditional,
        )  # -> [batch, base_channels*2, 14, 14]

        dec3 = self.dec3(
            torch.cat([self.upsample2(dec2), enc1], dim=1),
            t_embed,
            cond_embed,
            unconditional,
        )  # -> [batch, base_channels, 28, 28]

        # Final output (skip connection from enc1)

        output = self.output_conv(dec3)  # -> [batch, out_channels, 28, 28]

        return output


def cosine_beta_schedule(timesteps, start=0.0001, end=0.02):
    return torch.tensor(
        [
            end + (start - end) / 2 * (1 + math.cos(math.pi * t / timesteps))
            for t in range(timesteps)
        ]
    )


def get_index_from_list(vals, t, x_shape):
    batch_size = t.shape[0]
    out = vals.gather(-1, t.cpu())

    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

# Initialize the model

model = UNetConditional(
    in_channels=in_channels,
    out_channels=out_channels,
    time_embed_dim=time_embed_dim,
    cond_embed_dim=cond_embed_dim,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

checkpoint = torch.load("p1_best_model.pt")
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

T = 1000

betas = cosine_beta_schedule(timesteps=T)


@torch.no_grad()
def sample_timestep(x, t, cond):
    betas_t = get_index_from_list(betas, t, x.shape)

    sqrt_one_minus_alphas_cumprod_t = get_index_from_list(
        sqrt_one_minus_alphas_cumprod, t, x.shape
    )

    sqrt_recip_alphas_t = get_index_from_list(sqrt_recip_alphas, t, x.shape)

    # Call model (current image - noise prediction)
    omega = 1

    predicted_noise = (1 + omega) * model(
        x, t, cond, unconditional=False
    ) - omega * model(x, t, cond, unconditional=True)

    # predicted_noise = model(x, t, cond, unconditional=False)

    model_mean = sqrt_recip_alphas_t * (
        x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
    )

    posterior_variance_t = get_index_from_list(posterior_variance, t, x.shape)

    if t == 0:
        return model_mean

    else:
        noise = torch.randn_like(x)
        return model_mean + torch.sqrt(posterior_variance_t) * noise


alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, axis=0)
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)


def static_threshold(x0_t):
    x0_t = torch.clamp(x0_t, -1, 1)
    return x0_t


@torch.no_grad()
def ddim_sample_timestep(x, t, prev_t, cond, eta=1.0):
    if prev_t < 0:
        alpha_next_t = torch.tensor([[[[1]]]]).to("cuda")
        sqrt_alpha_next_t = torch.tensor([[[[1]]]]).to("cuda")
    else:
        alpha_next_t = get_index_from_list(alphas_cumprod, prev_t, x.shape)
        sqrt_alpha_next_t = get_index_from_list(sqrt_alphas_cumprod, prev_t, x.shape)

    alpha_t = get_index_from_list(alphas_cumprod, t, x.shape)
    sqrt_alpha_t = get_index_from_list(sqrt_alphas_cumprod, t, x.shape)
    sqrt_one_minus_alpha_t = get_index_from_list(
        sqrt_one_minus_alphas_cumprod, t, x.shape
    )

    # Call model (current image - noise prediction)
    omega = 1

    predicted_noise = (1 + omega) * model(
        x, t, cond, unconditional=False
    ) - omega * model(x, t, cond, unconditional=True)
    #     predicted_noise = model(x, t, cond, unconditional=False)

    predicted_x0 = (x - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t
    predicted_x0 = static_threshold(predicted_x0)

    variance = (
        eta
        * torch.sqrt((1 - alpha_next_t) / (1 - alpha_t))
        * torch.sqrt(1 - alpha_t / alpha_next_t)
    )

    var_squared = variance**2

    direction = torch.sqrt(1 - alpha_next_t - var_squared) * predicted_noise

    x = sqrt_alpha_next_t * predicted_x0 + direction + torch.randn_like(x) * variance

    return x


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def sample_save_images(
    output_folder_mnistm=f"{OUTPUT_DIR}/mnistm",
    output_folder_svhn=f"{OUTPUT_DIR}/svhn",
    seed=39,
):

    # Set the random seed for reproducibility

    set_seed(seed)

    # Ensure the output directories exist

    os.makedirs(output_folder_mnistm, exist_ok=True)
    os.makedirs(output_folder_svhn, exist_ok=True)

    img_size = IMG_SIZE
    num_images = 50  # 50 images per digit for each distribution
    stepsize = int(T / 1)

    # Prepare for two conditions: 0 = mnistm, 1 = svhn
    for condition, output_folder in zip(
        [0, 1], [output_folder_mnistm, output_folder_svhn]
    ):

        for digit_id in range(10):  # For each digit 0 to 9

            print(f"Generating for digit {digit_id}, condition {condition}")
            for image_num in range(1, num_images + 1):
                img = torch.randn((1, 3, img_size, img_size), device=device)

                reverse_time_steps = range(0, T)[::-1]
                for i in reverse_time_steps:
                    if (i + 1) % 15 == 0:
                        t = torch.full((1,), i, device=device, dtype=torch.long)
                        prev_t = torch.full(
                            (1,), i - 15, device=device, dtype=torch.long
                        )

                        #                         img = sample_timestep(
                        #                             img,
                        #                             t,
                        #                             torch.tensor(
                        #                                 [digit_id, condition], device=device, dtype=torch.long
                        #                             ).float(),
                        #                         )

                        img = ddim_sample_timestep(
                            img,
                            t,
                            prev_t,
                            torch.tensor(
                                [digit_id, condition], device=device, dtype=torch.long
                            ).float(),
                        )

                # Convert tensor to the range [0, 1] and save the image
                img = torch.clamp(img, -1.0, 1.0)
                img_filename = f"{digit_id}_{image_num:03}.png"
                img_path = os.path.join(output_folder, img_filename)

                # Save the image using save_image from torchvision
                save_image((img + 1) / 2, img_path)  # Normalize to [0, 1] for saving
            print(f"Saved {num_images} images for digit {digit_id} in {output_folder}")


sample_save_images(seed=39)
