import torch
import torch.nn.functional as F
from UNet import UNet
from torchvision.utils import save_image
import os

import argparse


parser = argparse.ArgumentParser()
parser.add_argument(
    "--noise_dir",
    type=str,
    nargs="?",
    help="dir to write results to",
    default="outputs/txt2img-samples",
)
parser.add_argument(
    "--output_dir",
    type=str,
    nargs="?",
    help="dir to write results to",
    default="outputs/txt2img-samples",
)
parser.add_argument(
    "--model_weight_dir",
    type=str,
    nargs="?",
    help="dir to write results to",
    default="outputs/txt2img-samples",
)
args = parser.parse_args()

NOISE_DIR = args.noise_dir
OUTPUT_DIR = args.output_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)
MODEL_WEIGHT_DIR = args.model_weight_dir

# Load the UNet model and weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
model = UNet().to(device)
model.load_state_dict(torch.load(f"{MODEL_WEIGHT_DIR}"))
model.eval()


# Define the beta scheduler and compute alphas for DDIM
def beta_scheduler(n_timestep=1000, linear_start=1e-4, linear_end=2e-2):
    betas = torch.linspace(
        linear_start, linear_end, n_timestep, dtype=torch.float64
    ).to(device)
    return betas


betas = beta_scheduler()
alphas = 1.0 - betas
sqrt_alphas = torch.sqrt(alphas)

alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod)


numbers = [num for num in range(0, 1000, 20)]

reversed_timesteps = numbers[::-1]
reversed_timesteps = torch.tensor(reversed_timesteps).to(device)
print(reversed_timesteps)


def static_threshold(x0_t):
    x0_t = torch.clamp(x0_t, -1, 1)
    return x0_t


# Define the DDIM sampling function with uniform timestep schedule
def ddim_sampling(model, noise, eta=0.0, reversed_timesteps=reversed_timesteps):
    x = noise.to(device)
    with torch.no_grad():
        for step_id, t in enumerate(reversed_timesteps):
            if t == 0:
                alpha_next_t = 1
                sqrt_alpha_next_t = 1
            else:
                next_t = reversed_timesteps[step_id + 1]
                alpha_next_t = alphas_cumprod[next_t]
                sqrt_alpha_next_t = sqrt_alphas_cumprod[next_t]

            alpha_t = alphas_cumprod[t]
            sqrt_alpha_t = sqrt_alphas_cumprod[t]
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)
            predicted_noise = model(x, t + 1)

            predicted_x0 = (x - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t
            predicted_x0 = static_threshold(predicted_x0)

            variance = (
                eta
                * torch.sqrt((1 - alpha_next_t) / (1 - alpha_t))
                * torch.sqrt(1 - alpha_t / alpha_next_t)
            )

            var_squared = variance**2

            direction = torch.sqrt(1 - alpha_next_t - var_squared) * predicted_noise

            x = (
                sqrt_alpha_next_t * predicted_x0
                + direction
                + torch.randn_like(x) * variance
            )

    return x

# Specify your folder path
folder_path = f"{NOISE_DIR}"

# Loop through files in the folder
file_list = []
for filename in os.listdir(folder_path):
    if os.path.isfile(os.path.join(folder_path, filename)):
        # Get the name before the "." (extension)
        name = os.path.splitext(filename)[0]
        file_list.append(name)

for file_name in file_list:
    # Load the initial noise
    input_dir = os.path.join(NOISE_DIR, file_name + ".pt")
    noise = torch.load(input_dir)

    # Generate an image using DDIM with eta and 50 timesteps
    eta = 0  # Adjust eta for exploration
    generated_image = ddim_sampling(model, noise, eta=eta)

    # Apply min-max normalization to [0, 1]
    min_val = generated_image.min()
    max_val = generated_image.max()
    normalized_image = (generated_image - min_val) / (max_val - min_val)

    output_file_dir = os.path.join(OUTPUT_DIR, file_name + ".png")
    save_image(normalized_image, output_file_dir)  # Save the image as PNG
