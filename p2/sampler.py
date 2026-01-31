import torch
import torch.nn.functional as F
from UNet import UNet
from torchvision.utils import save_image

# Load the UNet model and weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)
model.load_state_dict(torch.load("/content/face/UNet.pt"))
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


# Uniform timestep schedule: Select 50 uniformly spaced timesteps from 1000
def get_uniform_timesteps(n_timestep=1000, n_sample_steps=50):
    return torch.linspace(0, n_timestep - 1, n_sample_steps, dtype=torch.long).to(
        device
    )


timesteps = get_uniform_timesteps(1000, 50)


# Define the DDIM sampling function with uniform timestep schedule
def ddim_sampling(model, noise, eta=0.0, timesteps=timesteps):
    x = noise.to(device)
    with torch.no_grad():
        for step_id, t in enumerate(reversed(timesteps)):
            if t == 0:
                break
            next_t = timesteps[step_id + 1]
            alpha_t = alphas[t]
            alpha_next_t = alphas[next_t]
            sqrt_alpha_t = sqrt_alphas[t]
            sqrt_alpha_next_t = sqrt_alphas[next_t]
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)

            predicted_noise = model(x, t)

            predicted_x0 = (x - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t

            variance = eta * torch.sqrt((1 - alpha_next_t)/(1 - alpha_t)) * torch.sqrt(1 - alpha_t / alpha_next_t)

            var_squared = variance ** 2

            direction = torch.sqrt(1 - sqrt_alpha_t - var_squared) * predicted_noise

            x = sqrt_alpha_next_t * predicted_x0 + direction + torch.randn_like(x) * variance

    return x


# Load the initial noise
noise = torch.load("/content/face/noise/00.pt")

# Generate an image using DDIM with eta and 50 timesteps
eta = 0  # Adjust eta for exploration
generated_image = ddim_sampling(model, noise, eta=eta)

# Save the generated image
generated_image = (generated_image.clamp(-1, 1) + 1) / 2  # Normalize to [0, 1]
save_image(
    generated_image, "generated_image_uniform_50_steps.png"
)  # Save the image as PNG

print("Image saved as 'generated_image_uniform_50_steps.png'")

import paddle


def slerp(z1, z2, alpha):
    theta = paddle.acos(paddle.sum(z1 * z2) / (paddle.norm(z1) * paddle.norm(z2)))
    sin_theta = paddle.sin(theta)
    z = (paddle.sin((1 - alpha) * theta) / sin_theta) * z1 + (paddle.sin(alpha * theta) / sin_theta) * z2
    return z

alphas = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
z1 = torch.load(f"/kaggle/input/dlvc-p2-data/face/noise/00.pt")
z2 = torch.load(f"/kaggle/input/dlvc-p2-data/face/noise/01.pt")

for alpha in alphas:
    z = slerp(z1, z2, alpha)
    generated_image = ddim_sampling(model, z, eta=0)
    generated_image = (generated_image.clamp(-1, 1) + 1) / 2
    save_image(generated_image, f"generated_image_slerp_{alpha}.png")


