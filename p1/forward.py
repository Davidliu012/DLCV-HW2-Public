import torch
import torchvision
import matplotlib.pyplot as plt
import torch.nn.functional as F
import math
from torchvision import transforms
from torch.utils.data import DataLoader
import numpy as np

def linear_beta_schedule(timesteps, start=0.0001, end=0.02):
    return torch.linspace(start, end, timesteps)


def coisine_beta_schedule(timesteps, start=0.0001, end=0.02):
    # for one t: end + (start - end) / 2 * (1 + math.cos(math.pi * t / timesteps))
    return torch.tensor([end + (start - end) / 2 * (1 + math.cos(math.pi * t / timesteps)) for t in range(timesteps)])


print(linear_beta_schedule(200))
print(coisine_beta_schedule(200))

BATCH_SIZE = 128


def load_transformed_dataset():
    data_transforms = [
        transforms.ToTensor(),  # Scales data into [0,1]
        transforms.Lambda(lambda t: (t * 2) - 1),  # Scale between [-1, 1]
    ]
    data_transform = transforms.Compose(data_transforms)

    # train = torchvision.datasets.StanfordCars(
    #     root=".", download=True, transform=data_transform
    # )

    # test = torchvision.datasets.StanfordCars(
    #     root=".", download=True, transform=data_transform, split="test"
    # )
    # return torch.utils.data.ConcatDataset([train, test])
    # change to my own dataset
    dataset = torchvision.datasets.ImageFolder(
        root="data",
        transform=data_transform
    )

    return dataset


def show_tensor_image(image):
    reverse_transforms = transforms.Compose(
        [
            transforms.Lambda(lambda t: (t + 1) / 2),
            transforms.Lambda(lambda t: t.permute(1, 2, 0)),  # CHW to HWC
            transforms.Lambda(lambda t: t * 255.0),
            transforms.Lambda(lambda t: t.numpy().astype(np.uint8)),
            transforms.ToPILImage(),
        ]
    )

    # Take first image of batch
    if len(image.shape) == 4:
        image = image[0, :, :, :]
    plt.imshow(reverse_transforms(image))


data = load_transformed_dataset()
dataloader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
