# LTX-2.3 Video Generator

A simple inference-only wrapper for [Lightricks' LTX-2.3](https://github.com/Lightricks/LTX-2) audio-video generation model. Type a prompt, optionally pick a conditioning image, and get a video with synchronized audio.

## Features

- Console prompt input with optional GUI image picker
- Model loads once, loop for multiple generations without reloading
- Configurable resolution, frame count, and seed per generation
- Auto-validates settings (resolution snaps to nearest multiple of 32, frames to 8k+1)
- Timestamped output filenames to prevent overwrites
- Two-stage pipeline: generates at half resolution, then upscales 2x for quality

## Requirements

- **Linux** (x86_64 or aarch64)
- **NVIDIA GPU** with 24GB+ VRAM (tested on DGX Spark GB10, also works on A100/H100/RTX 4090)
- **CUDA 11.8+** (tested with CUDA 12.x and 13.0)
- **Python 3.10+**
- **~120 GB disk space** for model weights

## Required Model Files

### 1. LTX-2.3 (~95 GB)

From [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3):

| File | Size | Purpose |
|------|------|---------|
| `ltx-2.3-22b-dev.safetensors` | 43 GB | Main 22B parameter model checkpoint |
| `ltx-2.3-22b-distilled.safetensors` | 43 GB | Distilled model variant |
| `ltx-2.3-22b-distilled-lora-384.safetensors` | 7.1 GB | Distilled LoRA for stage 2 refinement |
| `ltx-2.3-spatial-upscaler-x2-1.0.safetensors` | 950 MB | 2x spatial upscaler for stage 2 |
| `ltx-2.3-spatial-upscaler-x1.5-1.0.safetensors` | 1.1 GB | 1.5x spatial upscaler (optional) |
| `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | 950 MB | Updated 2x upscaler (optional) |
| `ltx-2.3-temporal-upscaler-x2-1.0.safetensors` | 250 MB | Temporal upscaler (optional) |

**Minimum required:** `ltx-2.3-22b-dev.safetensors`, `ltx-2.3-22b-distilled-lora-384.safetensors`, `ltx-2.3-spatial-upscaler-x2-1.0.safetensors`

### 2. Gemma 3 Text Encoder (~24 GB)

From [google/gemma-3-12b-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized):

- 5 model shard files (`model-00001-of-00005.safetensors` through `model-00005-of-00005.safetensors`)
- Config files (`config.json`, `tokenizer.json`, etc.)

**Note:** This is a gated model. You must:
1. Create a [HuggingFace account](https://huggingface.co/join)
2. Accept Google's license at the [model page](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized)
3. Log in via `huggingface-cli login`

## Quick Start

```bash
git clone https://github.com/jmrothberg/LTX-2-Video-Generator.git
cd LTX-2-Video-Generator
./setup.sh
```

The setup script will:
1. Clone the [LTX-2 source repo](https://github.com/Lightricks/LTX-2) (for `ltx-core` and `ltx-pipelines`)
2. Create a Python virtual environment
3. Install PyTorch with the correct CUDA version
4. Install inference-only dependencies
5. Prompt you for model download locations
6. Download LTX-2.3 and Gemma 3 from HuggingFace
7. Configure `generate_video.py` with your paths

## Usage

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python generate_video.py
```

You'll be prompted for:
1. **Text prompt** — describe the video you want
2. **Conditioning image** — GUI file picker (cancel to skip for text-only)
3. **Settings** — height, width, frames, seed (press Enter for defaults)

The model loads once on first run (~2-5 minutes depending on hardware). After that, each generation takes ~2-10 minutes depending on resolution and frame count.

### Defaults

| Setting | Default | Output (after 2x upscale) |
|---------|---------|--------------------------|
| Height | 512 | 1024 |
| Width | 768 | 1536 |
| Frames | 41 | ~1.7s at 24fps |
| Seed | 42 | |

### Constraints

- **Width and height** must be divisible by 32 (auto-snapped if not)
- **Frame count** must be 8k+1 where k is a non-negative integer: 1, 9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89, 97, 121... (auto-snapped if not)

### Output

Videos are saved to `~/LTX23_movies/` with filenames like:
```
20260315_190530_flower.mp4
20260315_191245_sunset.mp4
```

## File Structure

```
LTX-2-Video-Generator/
├── generate_video.py   # Main generation script (loop, GUI picker, settings)
├── setup.sh            # One-command setup for Linux (x86_64/aarch64)
└── README.md
```

After setup:
```
LTX-2-Video-Generator/
├── generate_video.py
├── setup.sh
├── README.md
├── .venv/              # Python virtual environment
└── LTX-2/              # Cloned LTX-2 source (ltx-core, ltx-pipelines)

~/LTX-2.3/              # Model weights (or your chosen path)
~/gemma-3-12b/           # Gemma text encoder (or your chosen path)
~/LTX23_movies/          # Generated videos
```

## Troubleshooting

**`rope_local_base_freq` error:** Your `transformers` version is too new. Run:
```bash
.venv/bin/pip install "transformers>=4.52,<5.0"
```

**CPU-only PyTorch:** If `torch.cuda.is_available()` returns `False`, reinstall torch with CUDA:
```bash
# For CUDA 12.x:
.venv/bin/pip install torch torchaudio --extra-index-url https://download.pytorch.org/whl/cu124

# For CUDA 13.x (DGX Spark):
.venv/bin/pip install torch torchaudio --extra-index-url https://download.pytorch.org/whl/cu130
```

**Gemma download fails with 401:** Accept the license at https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized and run `huggingface-cli login`.

**Out of memory:** Reduce resolution or frame count. Try `height=384 width=512 frames=25`.

## Credits

- [LTX-2](https://github.com/Lightricks/LTX-2) by [Lightricks](https://www.lightricks.com/)
- [Gemma 3](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized) by Google
- Setup and wrapper script by Jonathan Rothberg
