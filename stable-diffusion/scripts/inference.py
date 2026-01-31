import argparse, os, sys, glob
import cv2
import torch
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm, trange
from imwatermark import WatermarkEncoder
from itertools import islice
from einops import rearrange
from torchvision.utils import make_grid
import time
from pytorch_lightning import seed_everything
from torch import autocast
from contextlib import contextmanager, nullcontext

from ldm.util import instantiate_from_config
from ldm.models.diffusion.dpm_solver import DPMSolverSampler

from transformers import AutoFeatureExtractor

import json


def chunk(it, size):
    it = iter(it)
    return iter(lambda: tuple(islice(it, size)), ())


def numpy_to_pil(images):
    if images.ndim == 3:
        images = images[None, ...]
    images = (images * 255).round().astype("uint8")
    pil_images = [Image.fromarray(image) for image in images]

    return pil_images


def load_model_from_config(config, ckpt, verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")
    sd = pl_sd["state_dict"]

    # Remove the `token_embedding.weight` key from the state_dict
    exclude_key = (
        "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"
    )
    if exclude_key in sd:
        print(f"Excluding {exclude_key} from loading.")
        del sd[exclude_key]

    model = instantiate_from_config(config.model)
    # Check if the weights are present
    # Check for the parameter name
    # weight_name = (
    #     "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"
    # )

    # Get the loaded weights and model weights
    # loaded_weight = sd.get(weight_name)
    # model_weight = (
    #     model.cond_stage_model.transformer.text_model.embeddings.token_embedding.weight
    # )

    # Check if the weights are present
    # if loaded_weight is not None and model_weight is not None:
    #     print(f"Loaded weight shape: {loaded_weight.shape}")
    #     print(f"Model weight shape: {model_weight.shape}")

    #     # Compare shapes
    #     if loaded_weight.shape != model_weight.shape:
    #         print("Mismatch detected!")
    #         print(
    #             f"Loaded weight shape: {loaded_weight.shape}, Model weight shape: {model_weight.shape}"
    #         )
    #         print(loaded_weight)
    #         print(model_weight)
    #     else:
    #         print("Weights match!")
    # else:
    #     if loaded_weight is None:
    #         print(f"Weight {weight_name} not found in the loaded state dict.")
    #     if model_weight is None:
    #         print("Model weight not found in the model.")

    m, u = model.load_state_dict(sd, strict=False)
    if len(m) > 0 and verbose:
        print("missing keys:")
        print(m)
    if len(u) > 0 and verbose:
        print("unexpected keys:")
        print(u)

    model.cuda()
    model.eval()
    return model


def load_replacement(x):
    try:
        hwc = x.shape
        y = Image.open("assets/rick.jpeg").convert("RGB").resize((hwc[1], hwc[0]))
        y = (np.array(y) / 255.0).astype(x.dtype)
        assert y.shape == x.shape
        return y
    except Exception:
        return x


parser = argparse.ArgumentParser()
parser.add_argument(
    "--input_json_path",
    type=str,
    nargs="?",
    help="dir to write results to",
    default="outputs/txt2img-samples",
)
parser.add_argument(
    "--skip_grid",
    action="store_true",
    help="do not save a grid, only individual samples. Helpful when evaluating lots of samples",
)
parser.add_argument(
    "--skip_save",
    action="store_true",
    help="do not save individual samples. For speed measurements.",
)
parser.add_argument(
    "--ddim_steps",
    type=int,
    default=20,
    help="number of ddim sampling steps",
)
parser.add_argument(
    "--fixed_code",
    action="store_true",
    help="if enabled, uses the same starting code across samples ",
)
parser.add_argument(
    "--ddim_eta",
    type=float,
    default=0.0,
    help="ddim eta (eta=0.0 corresponds to deterministic sampling",
)
parser.add_argument(
    "--H",
    type=int,
    default=512,
    help="image height, in pixel space",
)
parser.add_argument(
    "--W",
    type=int,
    default=512,
    help="image width, in pixel space",
)
parser.add_argument(
    "--C",
    type=int,
    default=4,
    help="latent channels",
)
parser.add_argument(
    "--f",
    type=int,
    default=8,
    help="downsampling factor",
)
parser.add_argument(
    "--n_samples",
    type=int,
    default=1,
    help="how many samples to produce for each given prompt. A.k.a. batch size",
)
parser.add_argument(
    "--scale",
    type=float,
    default=12.5,
    help="unconditional guidance scale: eps = eps(x, empty) + scale * (eps(x, cond) - eps(x, empty))",
)
parser.add_argument(
    "--from-file",
    type=str,
    help="if specified, load prompts from this file",
)
parser.add_argument(
    "--config",
    type=str,
    default="configs/stable-diffusion/v1-inference.yaml",
    help="path to config which constructs model",
)
parser.add_argument(
    "--ckpt",
    type=str,
    default="models/ldm/stable-diffusion-v1/model.ckpt",
    help="path to checkpoint of model",
)
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="the seed (for reproducible sampling)",
)
parser.add_argument(
    "--precision",
    type=str,
    help="evaluate at this precision",
    choices=["full", "autocast"],
    default="autocast",
)
opt = parser.parse_args()

config = OmegaConf.load(f"{opt.config}")
model = load_model_from_config(config, f"{opt.ckpt}")
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
model = model.to(device)
sampler = DPMSolverSampler(model)


def sample_from_prompt_condition(input_prompt, source_id, prompt_id, output_dir):

    seed_everything(opt.seed)

    os.makedirs(output_dir, exist_ok=True)
    sample_path = output_dir

    batch_size = opt.n_samples
    if not opt.from_file:
        prompt = input_prompt
        assert prompt is not None
        data = [batch_size * [prompt]]

    else:
        print(f"reading prompts from {opt.from_file}")
        with open(opt.from_file, "r") as f:
            data = f.read().splitlines()
            data = list(chunk(data, batch_size))

    start_code = None
    if opt.fixed_code:
        start_code = torch.randn(
            [opt.n_samples, opt.C, opt.H // opt.f, opt.W // opt.f], device=device
        )

    precision_scope = autocast if opt.precision == "autocast" else nullcontext
    with torch.no_grad():
        with precision_scope("cuda"):
            with model.ema_scope():
                tic = time.time()

                for image_id in range(25):
                    for prompts in tqdm(data, desc="data"):
                        uc = None
                        if opt.scale != 1.0:
                            uc = model.get_learned_conditioning(batch_size * [""])
                        if isinstance(prompts, tuple):
                            prompts = list(prompts)
                        c = model.get_learned_conditioning(prompts)
                        shape = [opt.C, opt.H // opt.f, opt.W // opt.f]
                        samples_ddim, _ = sampler.sample(
                            S=opt.ddim_steps,
                            conditioning=c,
                            batch_size=opt.n_samples,
                            shape=shape,
                            verbose=False,
                            unconditional_guidance_scale=opt.scale,
                            unconditional_conditioning=uc,
                            eta=opt.ddim_eta,
                            x_T=start_code,
                        )

                        x_samples_ddim = model.decode_first_stage(samples_ddim)
                        x_samples_ddim = torch.clamp(
                            (x_samples_ddim + 1.0) / 2.0, min=0.0, max=1.0
                        )
                        x_samples_ddim = (
                            x_samples_ddim.cpu().permute(0, 2, 3, 1).numpy()
                        )

                        x_checked_image_torch = torch.from_numpy(
                            x_samples_ddim
                        ).permute(0, 3, 1, 2)

                        for x_sample in x_checked_image_torch:
                            x_sample = 255.0 * rearrange(
                                x_sample.cpu().numpy(), "c h w -> h w c"
                            )
                            img = Image.fromarray(x_sample.astype(np.uint8))
                            img.save(
                                os.path.join(
                                    sample_path,
                                    f"source{source_id}_prompt{prompt_id}_{image_id}.png",
                                )
                            )

                toc = time.time()


input_config_json = json.loads(open(opt.input_json_path, "r").read())

for source_id in range(2):
    data_config = input_config_json[str(source_id)]
    prompt_list = data_config["prompt"]
    for prompt_id, prompt in enumerate(prompt_list):
        sample_from_prompt_condition(
            prompt, source_id, prompt_id, f"output_folder/{source_id}/{prompt_id}"
        )
        print(f"Prompt: {prompt} done")
