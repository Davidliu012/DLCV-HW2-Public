import argparse
import os
import json
import torch
import cv2
from omegaconf import OmegaConf
from tqdm import tqdm
from torchvision import transforms
from pytorch_lightning import seed_everything
from transformers import CLIPTokenizer, CLIPTextModel
from torch import nn
from ldm.util import instantiate_from_config
from ldm.models.diffusion.dpm_solver import DPMSolverSampler
from PIL import Image
from torch.utils.data import Dataset, DataLoader, RandomSampler

import argparse
import os
import json
import torch
import cv2
from omegaconf import OmegaConf
from tqdm import tqdm
from torchvision import transforms
from pytorch_lightning import seed_everything
from transformers import CLIPTokenizer, CLIPTextModel
from torch import nn
from ldm.util import instantiate_from_config
from ldm.models.diffusion.dpm_solver import DPMSolverSampler
from PIL import Image


def load_model_from_config(config, ckpt, verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if len(m) > 0 and verbose:
        print("missing keys:", m)
    if len(u) > 0 and verbose:
        print("unexpected keys:", u)

    model = nn.DataParallel(model)  # Wrap model for data parallelism
    model.to("cuda")
    model.eval()
    return model


class AbstractEncoder(nn.Module):
    def __init__(self):
        super().__init__()

    def encode(self, *args, **kwargs):
        raise NotImplementedError


class TextCLIPEmbedder(AbstractEncoder):
    def __init__(
        self,
        new_token,
        init_similar_word,
        version="openai/clip-vit-large-patch14",
        device="cuda",
        max_length=77,
    ):
        super().__init__()
        self.device = device
        self.tokenizer = CLIPTokenizer.from_pretrained(version)
        self.transformer = CLIPTextModel.from_pretrained(version).to(device)
        self.max_length = max_length

        # Add the new token and resize embeddings
        self.tokenizer.add_tokens([new_token])
        self.transformer.resize_token_embeddings(len(self.tokenizer))

        # Initialize the new token embedding with a similar word's embedding
        similar_word_id = self.tokenizer.convert_tokens_to_ids(init_similar_word)
        print("Invert: ", self.tokenizer.convert_ids_to_tokens(similar_word_id))
        self.similar_word_id = similar_word_id
        self.new_token_id = self.tokenizer.convert_tokens_to_ids(new_token)

        # Clone the embedding to make it a trainable parameter
        initial_embedding = (
            self.transformer.text_model.embeddings.token_embedding.weight[
                similar_word_id
            ]
            .clone()
            .detach()
        )
        self.init_embedding = initial_embedding
        self.new_token_embedding = nn.Parameter(initial_embedding, requires_grad=True)

        # Replace the original embedding weight with our trainable parameter
        self.transformer.text_model.embeddings.token_embedding.weight.data[
            self.new_token_id
        ] = self.new_token_embedding.data

        # Freeze all other parts of the transformer
        self.freeze()

    def freeze(self):
        # Freeze all model parameters except for the new token embedding
        self.transformer.eval()
        for param in self.transformer.parameters():
            param.requires_grad = False

        # Reassign the trainable parameter for the new token embedding
        self.transformer.text_model.embeddings.token_embedding.weight[
            self.new_token_id
        ] = self.new_token_embedding

    def forward(self, text):
        # Tokenize and encode the input text
        batch_encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_length=True,
            padding="max_length",
            return_tensors="pt",
        )
        tokens = batch_encoding["input_ids"].to(self.device)
        outputs = self.transformer(input_ids=tokens)
        return outputs.last_hidden_state

    def encode(self, text):
        # Replace the original embedding weight with our trainable parameter
        self.transformer.text_model.embeddings.token_embedding.weight.data[
            self.new_token_id
        ] = self.new_token_embedding.data
        
        return self(text)

    def save_model(self, save_dir="./new_version"):
        os.makedirs(save_dir, exist_ok=True)
        self.tokenizer.save_pretrained(save_dir)
        self.transformer.save_pretrained(save_dir)


# Custom Dataset class to load images
class ImageDataset(Dataset):
    def __init__(self, image_folder, transform=None):
        self.image_folder = image_folder
        self.transform = transform
        self.image_paths = [
            os.path.join(image_folder, img)
            for img in os.listdir(image_folder)
            if img.endswith(".jpg")
        ]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/stable-diffusion/v1-inference.yaml",
        help="path to config file",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="models/ldm/stable-diffusion-v1/model.ckpt",
        help="path to model checkpoint",
    )
    parser.add_argument("--seed", type=int, default=42, help="seed for reproducibility")
    parser.add_argument(
        "--textual_inversion_config",
        type=str,
        default="/kaggle/input/textual-inversion-dataset/textual_inversion/input.json",
        help="textual inversion config",
    )
    args = parser.parse_args()

    # Seed everything
    seed_everything(args.seed)

    # Load textual inversion settings
    with open(args.textual_inversion_config, "r") as file:
        textual_inversion_settings = json.load(file)

    training_target_id = "0"
    new_token = textual_inversion_settings[training_target_id]["token_name"]
    print(f"New token: {new_token}")
    init_similar_word = "dog"

    # Load Latent Diffusion Model
    config = OmegaConf.load(args.config)
    conditional_ldm = load_model_from_config(config, args.ckpt)

    # Set up CLIP text encoder with textual inversion
    text_encoder = TextCLIPEmbedder(new_token, init_similar_word)
    
    
    if training_target_id == "1":
        prompts = [
            f"a photo of a {new_token}",
            f"a photo of in the style of {new_token}",
            f"a rendition of the {new_token}",
            f"a photo of a nice {new_token}",
            f"a bright photo of the {new_token}",
            f"a rendering of a {new_token}",
            f"a cropped photo of the {new_token}",
            f"a photo of a cool {new_token}",
            f"a good photo of the {new_token}",
            f"a close-up photo of the {new_token}",
            f"a photo of the clean {new_token}",
        ]
        
    else:
        prompts = [
            f"a photo of a {new_token}",
            f"a rendition of the {new_token}",
            f"a photo of a nice {new_token}",
            f"a bright photo of the {new_token}",
            f"a rendering of a {new_token}",
            f"a cropped photo of the {new_token}",
            f"a photo of a cool {new_token}",
            f"a good photo of the {new_token}",
            f"a close-up photo of the {new_token}",
            f"a photo of the clean {new_token}",
        ]

    # Data transforms for image preprocessing
    data_transforms = transforms.Compose(
        [
            transforms.Resize((512, 512)),
            transforms.ToTensor(),  # Scale to [0, 1]
            transforms.Lambda(lambda t: (t * 2) - 1),  # Scale to [-1, 1]
        ]
    )

    # Set up image folder and dataset
    image_folder = f"/kaggle/input/textual-inversion-dataset/textual_inversion/{training_target_id}"
    dataset = ImageDataset(image_folder, transform=data_transforms)

    # DataLoader with batch size of 4 and random sampling
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        sampler=RandomSampler(dataset),
        num_workers=2,  # Adjust number of workers based on system capacity
    )

    # Training loop (5000 iterations by default)
    optimizer = torch.optim.Adam([text_encoder.new_token_embedding], lr=5e-3)

    num_iterations = 6000
    for i in tqdm(range(num_iterations)):
        # Sample a batch of 2 images
        images = next(iter(dataloader)).to(text_encoder.device)
        # Sample a random integer t for the entire batch
        # print("Batch size: ", images.size(0))
        t = torch.randint(0, 1000, (images.size(0),), device=text_encoder.device).long()

        # Encode images and create noisy images
        z_clean = conditional_ldm.module.get_first_stage_encoding(
            conditional_ldm.module.encode_first_stage(images)
        ).detach()
        noise = torch.randn_like(z_clean)
        z_noisy = conditional_ldm.module.q_sample(z_clean, t, noise)

        # Randomize text conditions
        random_indices = torch.randint(
            0, len(prompts), (images.size(0),), device=text_encoder.device
        )
        # print(random_indices)
        text_conditions = text_encoder.encode(
            [prompts[idx.item()] for idx in random_indices]
        ).to(text_encoder.device)

        # Model prediction
        noise_prediction = conditional_ldm.module.apply_model(
            z_noisy, t, text_conditions
        )

        # Calculate loss
        loss = torch.nn.functional.mse_loss(noise_prediction, noise)

        optimizer.zero_grad()
        loss.backward(retain_graph=True)
        optimizer.step()

        # Ensure the original transformer embedding reflects the update

        # Check if new_token_embedding has changed
        # print("New token embedding:", text_encoder.new_token_embedding.data)

        # Log loss and optionally save intermediate results
        if i % 20 == 0:
            print(f"Iteration {i}/{num_iterations}, Loss: {loss.item()}")

        # if i % 1000 == 0:
        #     text_encoder.save_model(f"./new_version_checkpoint_{i}")

    # Save the final model and tokenizer
    text_encoder.save_model()


if __name__ == "__main__":
    main()
