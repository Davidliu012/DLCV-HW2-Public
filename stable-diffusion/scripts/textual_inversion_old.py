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

        # Initialize new token embedding with similar word embedding
        print(init_similar_word)
        similar_word_id = self.tokenizer.convert_tokens_to_ids(init_similar_word)
        print(new_token)
        new_token_id = self.tokenizer.convert_tokens_to_ids(new_token)
        embedding_layer = self.transformer.get_input_embeddings()

        with torch.no_grad():
            embedding_layer.weight[new_token_id] = embedding_layer.weight[
                similar_word_id
            ].clone()

        # Set embedding and token ID for updating
        self.embedding_layer = embedding_layer
        self.new_token_id = new_token_id

        # Freeze all parameters except new token embedding
        self.freeze()
        self.unfreeze_new_token_embedding()

    def freeze(self):
        self.transformer.eval()
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze_new_token_embedding(self):
        self.embedding_layer.weight[self.new_token_id].requires_grad = True

    def forward(self, text):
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
        return self(text)

    def save_model(self, save_dir="./new_version"):
        os.makedirs(save_dir, exist_ok=True)
        self.tokenizer.save_pretrained(save_dir)
        self.transformer.save_pretrained(save_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        type=str,
        default="a painting of a virus monster playing guitar",
        help="the prompt to render",
    )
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

    training_target_id = "1"
    new_token = textual_inversion_settings[training_target_id]["token_name"]
    print(f"New token: {new_token}")
    init_similar_word = "story"

    # Load Latent Diffusion Model
    config = OmegaConf.load(args.config)
    conditional_ldm = load_model_from_config(config, args.ckpt)

    # Set up CLIP text encoder with textual inversion
    text_encoder = TextCLIPEmbedder(new_token, init_similar_word)
    prompts = [
        f"a photo of a {new_token}",
        f"a rendtition of the {new_token}",
        f"a photo of a nice {new_token}",
        f"a bright photo of the {new_token}",
        f"a good photo of the {new_token}",
        f"a close-up photo of the {new_token}",
    ]

    # Data transforms for image preprocessing
    data_transforms = transforms.Compose(
        [
            transforms.Resize((512, 512)),
            transforms.ToTensor(),  # Scale to [0, 1]
            transforms.Lambda(lambda t: (t * 2) - 1),  # Scale to [-1, 1]
        ]
    )

    # Load and preprocess images (expecting JPEG format)
    image_folder = f"/kaggle/input/textual-inversion-dataset/textual_inversion/{training_target_id}"
    images = [
        data_transforms(Image.open(os.path.join(image_folder, img)).convert("RGB"))
        for img in os.listdir(image_folder)
        if img.endswith(".jpg")
    ]
    images = [img.to(text_encoder.device).unsqueeze(0) for img in images]

    # Training loop (5000 iterations)
    optimizer = torch.optim.Adam(
        [text_encoder.embedding_layer.weight[text_encoder.new_token_id]], lr=1e-2
    )
    num_iterations = 4000
    for i in tqdm(range(num_iterations)):
        expected_loss = 0
        for x in images:
            x_clean = x.to(text_encoder.device)
            with torch.no_grad():
                encoder_posterior = conditional_ldm.encode_first_stage(x_clean)
                z_clean = conditional_ldm.get_first_stage_encoding(
                    encoder_posterior
                ).detach()

            # Sample noise and create noisy image
            t = torch.randint(0, 1000, (1,), device=text_encoder.device).long()
            noise = torch.randn_like(z_clean)
            z_noisy = conditional_ldm.q_sample(z_clean, t, noise)

            # randomize text condition
            text_condition = text_encoder.encode(prompts[i % len(prompts)]).to(text_encoder.device)

            # Model prediction
            noise_prediction = conditional_ldm.apply_model(z_noisy, t, text_condition)

            # Calculate loss
            loss1 = torch.nn.functional.mse_loss(noise_prediction, noise)

            # Sample noise and create noisy image
            t = torch.randint(0, 1000, (1,), device=text_encoder.device).long()
            noise = torch.randn_like(z_clean)
            z_noisy = conditional_ldm.q_sample(z_clean, t, noise)

            # choose a random integer from len(prompts)
            random_index = torch.randint(0, len(prompts), (1,))
            random_index = random_index.item()
            # randomize text condition
            text_condition = text_encoder.encode(prompts[(i % len(prompts)) + random_index]).to(
                text_encoder.device
            )

            # Model prediction
            noise_prediction = conditional_ldm.apply_model(z_noisy, t, text_condition)

            # Calculate loss
            loss2 = torch.nn.functional.mse_loss(noise_prediction, noise)

            loss = (loss1 + loss2) / 2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            expected_loss += loss.item()

        # Log loss and optionally save intermediate results
        if i % 20 == 0:
            expected_loss /= len(images)
            print(f"Iteration {i}/{num_iterations}, Loss: {expected_loss}")

        if i % 500 == 0:
            text_encoder.save_model(f"./new_version_checkpoint_{i}")

    # Save the final model and tokenizer
    text_encoder.save_model()


if __name__ == "__main__":
    main()
