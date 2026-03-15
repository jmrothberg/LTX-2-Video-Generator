#!/usr/bin/env bash
# ==============================================================================
# LTX-2.3 Video Generator — Inference-Only Setup
# Tested on: x86_64 Linux with CUDA, aarch64 DGX Spark (CUDA 13)
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "============================================================"
echo "  LTX-2.3 Video Generator — Setup"
echo "============================================================"
echo ""

# ---------- Check prerequisites ----------

if ! command -v python3 &>/dev/null; then
    echo "ERROR: python3 not found. Install Python 3.10+ first."
    exit 1
fi

PY_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)
if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]; }; then
    echo "ERROR: Python 3.10+ required, found $PY_VERSION"
    exit 1
fi
echo "Python $PY_VERSION OK"

if ! command -v git &>/dev/null; then
    echo "ERROR: git not found."
    exit 1
fi

if ! command -v nvidia-smi &>/dev/null; then
    echo "WARNING: nvidia-smi not found. A CUDA GPU is required for inference."
fi

# ---------- Check for uv or pip ----------

USE_UV=false
if command -v uv &>/dev/null; then
    USE_UV=true
    echo "Using uv for package management"
else
    echo "uv not found, using pip"
fi

# ---------- Clone LTX-2 source (for ltx-core and ltx-pipelines) ----------

LTX_SRC_DIR="$SCRIPT_DIR/LTX-2"
if [ -d "$LTX_SRC_DIR/packages/ltx-core" ]; then
    echo "LTX-2 source already cloned at $LTX_SRC_DIR"
else
    echo ""
    echo "Cloning LTX-2 repository (for inference packages)..."
    git clone https://github.com/Lightricks/LTX-2.git "$LTX_SRC_DIR"
fi

# ---------- Create virtual environment ----------

VENV_DIR="$SCRIPT_DIR/.venv"
if [ -d "$VENV_DIR" ]; then
    echo "Virtual environment already exists at $VENV_DIR"
else
    echo ""
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# ---------- Detect CUDA version and install PyTorch ----------

echo ""
echo "Detecting CUDA version..."

CUDA_VERSION=""
if command -v nvcc &>/dev/null; then
    CUDA_VERSION=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+')
fi
if [ -z "$CUDA_VERSION" ] && command -v nvidia-smi &>/dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+')
fi

CUDA_MAJOR=$(echo "$CUDA_VERSION" | cut -d. -f1)
echo "CUDA version: ${CUDA_VERSION:-not detected}"

# Determine the right PyTorch index URL
if [ "$CUDA_MAJOR" = "13" ]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu130"
    echo "Using PyTorch cu130 wheels"
elif [ "$CUDA_MAJOR" = "12" ]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu124"
    echo "Using PyTorch cu124 wheels"
elif [ "$CUDA_MAJOR" = "11" ]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu118"
    echo "Using PyTorch cu118 wheels"
else
    TORCH_INDEX="https://download.pytorch.org/whl/cu124"
    echo "WARNING: Could not detect CUDA version, defaulting to cu124"
fi

echo ""
echo "Installing PyTorch with CUDA support..."

if $USE_UV; then
    uv pip install --python "$VENV_DIR/bin/python" \
        torch torchaudio \
        --extra-index-url "$TORCH_INDEX" \
        --index-strategy unsafe-best-match
else
    "$VENV_DIR/bin/pip" install --upgrade pip
    "$VENV_DIR/bin/pip" install torch torchaudio --extra-index-url "$TORCH_INDEX"
fi

# ---------- Install inference dependencies ----------

echo ""
echo "Installing inference packages (ltx-core + ltx-pipelines)..."

if $USE_UV; then
    uv pip install --python "$VENV_DIR/bin/python" \
        -e "$LTX_SRC_DIR/packages/ltx-core" \
        -e "$LTX_SRC_DIR/packages/ltx-pipelines" \
        --no-deps

    uv pip install --python "$VENV_DIR/bin/python" \
        "transformers>=4.52,<5.0" \
        einops safetensors accelerate scipy av tqdm pillow
else
    "$VENV_DIR/bin/pip" install \
        -e "$LTX_SRC_DIR/packages/ltx-core" \
        -e "$LTX_SRC_DIR/packages/ltx-pipelines" \
        --no-deps

    "$VENV_DIR/bin/pip" install \
        "transformers>=4.52,<5.0" \
        einops safetensors accelerate scipy av tqdm pillow
fi

# ---------- Verify installation ----------

echo ""
echo "Verifying installation..."
"$VENV_DIR/bin/python" -c "
import torch
print(f'  PyTorch {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
import ltx_core, ltx_pipelines
print('  ltx-core + ltx-pipelines: OK')
"

# ---------- Download models ----------

echo ""
echo "============================================================"
echo "  Model Downloads"
echo "============================================================"
echo ""
echo "Two models are required:"
echo "  1. LTX-2.3 (Lightricks/LTX-2.3) — ~95 GB total"
echo "     Contains: checkpoint, distilled model, spatial/temporal upsamplers, distilled LoRA"
echo "  2. Gemma 3 text encoder (google/gemma-3-12b-it-qat-q4_0-unquantized) — ~24 GB"
echo "     NOTE: Requires HuggingFace login + accepting Google's license at:"
echo "     https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized"
echo ""

# Check HuggingFace login
HF_CMD="huggingface-cli"
if ! command -v "$HF_CMD" &>/dev/null; then
    HF_CMD="$VENV_DIR/bin/huggingface-cli"
    if ! command -v "$HF_CMD" &>/dev/null; then
        if $USE_UV; then
            uv pip install --python "$VENV_DIR/bin/python" huggingface-hub[cli]
        else
            "$VENV_DIR/bin/pip" install "huggingface-hub[cli]"
        fi
        HF_CMD="$VENV_DIR/bin/huggingface-cli"
    fi
fi

if ! "$HF_CMD" whoami &>/dev/null 2>&1; then
    echo "You need to log in to HuggingFace (required for Gemma download)."
    echo "Get a token at: https://huggingface.co/settings/tokens"
    "$HF_CMD" login
fi

# --- Ask for LTX-2.3 download location ---

DEFAULT_LTX_DIR="$HOME/LTX-2.3"
echo ""
read -rp "Where to download LTX-2.3 model? [$DEFAULT_LTX_DIR]: " LTX_MODEL_DIR
LTX_MODEL_DIR="${LTX_MODEL_DIR:-$DEFAULT_LTX_DIR}"
LTX_MODEL_DIR=$(eval echo "$LTX_MODEL_DIR")  # expand ~

if [ -f "$LTX_MODEL_DIR/ltx-2.3-22b-dev.safetensors" ]; then
    echo "LTX-2.3 already downloaded at $LTX_MODEL_DIR"
else
    echo "Downloading LTX-2.3 to $LTX_MODEL_DIR ..."
    "$HF_CMD" download Lightricks/LTX-2.3 --local-dir "$LTX_MODEL_DIR"
fi

# --- Ask for Gemma download location ---

DEFAULT_GEMMA_DIR="$HOME/gemma-3-12b"
echo ""
read -rp "Where to download Gemma 3 text encoder? [$DEFAULT_GEMMA_DIR]: " GEMMA_DIR
GEMMA_DIR="${GEMMA_DIR:-$DEFAULT_GEMMA_DIR}"
GEMMA_DIR=$(eval echo "$GEMMA_DIR")

if [ -f "$GEMMA_DIR/model-00001-of-00005.safetensors" ]; then
    echo "Gemma 3 already downloaded at $GEMMA_DIR"
else
    echo ""
    echo "IMPORTANT: You must accept Google's license first at:"
    echo "  https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized"
    echo ""
    read -rp "Have you accepted the license? (y/n): " ACCEPTED
    if [ "$ACCEPTED" != "y" ] && [ "$ACCEPTED" != "Y" ]; then
        echo "Please accept the license and re-run setup.sh"
        exit 1
    fi
    echo "Downloading Gemma 3 to $GEMMA_DIR ..."
    "$HF_CMD" download google/gemma-3-12b-it-qat-q4_0-unquantized --local-dir "$GEMMA_DIR"
fi

# ---------- Patch model paths in generate_video.py ----------

echo ""
echo "Configuring generate_video.py with your model paths..."

sed -i "s|^CHECKPOINT = .*|CHECKPOINT = \"$LTX_MODEL_DIR/ltx-2.3-22b-dev.safetensors\"|" "$SCRIPT_DIR/generate_video.py"
sed -i "s|^DISTILLED_LORA = .*|DISTILLED_LORA = \"$LTX_MODEL_DIR/ltx-2.3-22b-distilled-lora-384.safetensors\"|" "$SCRIPT_DIR/generate_video.py"
sed -i "s|^SPATIAL_UPSAMPLER = .*|SPATIAL_UPSAMPLER = \"$LTX_MODEL_DIR/ltx-2.3-spatial-upscaler-x2-1.0.safetensors\"|" "$SCRIPT_DIR/generate_video.py"
sed -i "s|^GEMMA_ROOT = .*|GEMMA_ROOT = \"$GEMMA_DIR\"|" "$SCRIPT_DIR/generate_video.py"

# ---------- Done ----------

echo ""
echo "============================================================"
echo "  Setup complete!"
echo "============================================================"
echo ""
echo "To generate videos:"
echo ""
echo "  cd $SCRIPT_DIR"
echo "  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python generate_video.py"
echo ""
echo "Model loads once, then you can generate as many videos as you want."
echo "Videos are saved to ~/LTX23_movies/"
echo ""
