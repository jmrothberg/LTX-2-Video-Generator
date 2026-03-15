#!/usr/bin/env python3
"""LTX-2.3 video generator — loads model once, loops for multiple generations."""

import logging
import re
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog

import torch

from ltx_core.components.guiders import MultiModalGuiderParams
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
from ltx_pipelines.ti2vid_two_stages import TI2VidTwoStagesPipeline
from ltx_pipelines.utils.args import ImageConditioningInput
from ltx_pipelines.utils.media_io import encode_video

# --- Model paths ---
CHECKPOINT = "/home/jonathan/LTX-2.3/ltx-2.3-22b-dev.safetensors"
DISTILLED_LORA = "/home/jonathan/LTX-2.3/ltx-2.3-22b-distilled-lora-384.safetensors"
SPATIAL_UPSAMPLER = "/home/jonathan/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors"
GEMMA_ROOT = "/home/jonathan/gemma-3-12b"

# --- Defaults ---
DEFAULT_HEIGHT = 512       # Stage 1 height (output = 2x)
DEFAULT_WIDTH = 768        # Stage 1 width (output = 2x)
DEFAULT_NUM_FRAMES = 41    # ~1.7s at 24fps
DEFAULT_FRAME_RATE = 24.0
DEFAULT_INFERENCE_STEPS = 30
DEFAULT_SEED = 42

OUTPUT_DIR = Path.home() / "LTX23_movies"


def pick_image() -> str | None:
    """Open a file dialog to select an image."""
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select a conditioning image (or Cancel to skip)",
        filetypes=[
            ("Image files", "*.png *.jpg *.jpeg *.webp *.bmp"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return path if path else None


def snap_divisible(value: int, divisor: int) -> int:
    """Snap a value to the nearest multiple of divisor."""
    return max(divisor, round(value / divisor) * divisor)


def snap_frames(value: int) -> int:
    """Snap frame count to nearest valid value (8k + 1)."""
    k = max(0, round((value - 1) / 8))
    return k * 8 + 1


def prompt_int(label: str, default: int) -> int:
    """Ask for an integer with a default."""
    raw = input(f"  {label} [{default}]: ").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"    Invalid, using {default}")
        return default


def make_filename(prompt: str) -> str:
    """Generate a filename from timestamp + first meaningful word from prompt."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    words = re.findall(r"[a-zA-Z]+", prompt)
    keyword = words[0].lower() if words else "video"
    return f"{timestamp}_{keyword}.mp4"


@torch.inference_mode()
def main() -> None:
    logging.getLogger().setLevel(logging.INFO)

    OUTPUT_DIR.mkdir(exist_ok=True)

    # --- Load pipeline once ---
    print("Loading LTX-2.3 pipeline (this takes a while on first run)...")
    load_start = time.time()

    distilled_lora = [
        LoraPathStrengthAndSDOps(DISTILLED_LORA, 1.0, LTXV_LORA_COMFY_RENAMING_MAP),
    ]

    pipeline = TI2VidTwoStagesPipeline(
        checkpoint_path=CHECKPOINT,
        distilled_lora=distilled_lora,
        spatial_upsampler_path=SPATIAL_UPSAMPLER,
        gemma_root=GEMMA_ROOT,
        loras=[],
    )

    video_guider_params = MultiModalGuiderParams(
        cfg_scale=3.0,
        stg_scale=1.0,
        rescale_scale=0.7,
        modality_scale=3.0,
        skip_step=0,
        stg_blocks=[28],
    )

    audio_guider_params = MultiModalGuiderParams(
        cfg_scale=7.0,
        stg_scale=1.0,
        rescale_scale=0.7,
        modality_scale=3.0,
        skip_step=0,
        stg_blocks=[28],
    )

    load_time = time.time() - load_start
    print(f"Pipeline loaded in {load_time:.1f}s")
    print(f"Output folder: {OUTPUT_DIR}")
    print()

    # --- Generation loop ---
    while True:
        print("=" * 60)
        prompt = input("Enter prompt (or 'quit' to exit): ").strip()
        if prompt.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not prompt:
            print("Empty prompt, try again.")
            continue

        # Image picker
        print("Opening file picker for conditioning image...")
        image_path = pick_image()
        images = []
        if image_path:
            print(f"  Image: {image_path}")
            images.append(ImageConditioningInput(path=image_path, frame_idx=0, strength=1.0))
        else:
            print("  No image, text-to-video mode.")

        # Settings with defaults
        print("Settings (press Enter for defaults):")
        height = prompt_int("Stage 1 height (divisible by 32)", DEFAULT_HEIGHT)
        width = prompt_int("Stage 1 width (divisible by 32)", DEFAULT_WIDTH)
        num_frames = prompt_int("Number of frames (8k+1)", DEFAULT_NUM_FRAMES)
        seed = prompt_int("Seed", DEFAULT_SEED)

        # Snap to valid values
        height = snap_divisible(height, 32)
        width = snap_divisible(width, 32)
        num_frames = snap_frames(num_frames)

        output_name = make_filename(prompt)
        output_path = str(OUTPUT_DIR / output_name)

        print(f"\nGenerating video...")
        print(f"  Prompt:      {prompt}")
        print(f"  Resolution:  {width * 2}x{height * 2} (stage 1: {width}x{height})")
        print(f"  Frames:      {num_frames} ({num_frames / DEFAULT_FRAME_RATE:.1f}s @ {DEFAULT_FRAME_RATE}fps)")
        print(f"  Seed:        {seed}")
        print(f"  Output:      {output_path}")
        print()

        gen_start = time.time()

        tiling_config = TilingConfig.default()
        video_chunks_number = get_video_chunks_number(num_frames, tiling_config)

        video, audio = pipeline(
            prompt=prompt,
            negative_prompt="",
            seed=seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=DEFAULT_FRAME_RATE,
            num_inference_steps=DEFAULT_INFERENCE_STEPS,
            video_guider_params=video_guider_params,
            audio_guider_params=audio_guider_params,
            images=images,
            tiling_config=tiling_config,
        )

        print("Denoising done, encoding video (this takes a few minutes)...")

        encode_video(
            video=video,
            fps=DEFAULT_FRAME_RATE,
            audio=audio,
            output_path=output_path,
            video_chunks_number=video_chunks_number,
        )

        gen_time = time.time() - gen_start
        print(f"\nDone! ({gen_time:.1f}s) Saved to: {output_path}")
        print()


if __name__ == "__main__":
    main()
