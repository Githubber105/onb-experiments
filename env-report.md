[model used: opencode-go/subq-savant-1.4-free]

# ONB experiment environment report

Date: 2026-12-21
Repo: D:\Sakto AI\Development\ONB experiments
Host: Windows x64, GPU NVIDIA GeForce GTX 1050 Ti with Max-Q Design

## 1. Python 3.12 virtualenv

Command (uv 0.12.21):

    uv venv --python 3.12 .venv

Result: Using CPython 3.12.14, created .venv. `python --version` -> Python 3.12.14.

## 2. PyTorch and libraries

CUDA 12.1 index was reachable and used:

    uv pip install --python ".venv\Scripts\python.exe" torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

Result: torch==2.5.1+cu121 installed (2.3 GiB wheel, ~4 min download+install).

Remaining packages:

    uv pip install --python ".venv\Scripts\python.exe" transformers==4.46.3 safetensors numpy pyyaml huggingface_hub accelerate pytest httpx

Installed: transformers==4.46.3, tokenizers==0.20.3, safetensors==0.8.0, numpy==2.5.5,
pyyaml==6.0.5, huggingface-hub==0.36.2, accelerate==1.15.0, pytest==9.2.0, httpx==0.29.0
(plus transitive deps).

Note on a transient failure: a first attempt at the second install tried to replace
torch with the PyPI CPU wheel and failed with:

    error: failed to remove file `D:\Sakto AI\Development\ONB experiments\.venv\Lib\site-packages\torch/_C.cp312-win_amd64.pyd`: Access is denied. (os error 5)

The partial uninstall left torch's dist-info without METADATA. Recovered with:

    uv pip install --python ".venv\Scripts\python.exe" torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121 --reinstall-package torch

The remaining packages were then installed with a constraint `torch==2.5.1+cu121` so
torch was left untouched. torch still reports 2.5.1+cu121 and CUDA works.

## 3. ONB editable install

    uv pip install --python ".venv\Scripts\python.exe" --no-deps -e "vendor\open-neural-bus"

Result: open-neural-bus==0.6.0 (editable, from vendor/open-neural-bus). No optional
extras (cad/devops/robotics) installed. `import onb, onb.forge` works without them
(onb 0.6.0).

## 4. Model download

    $env:HF_HOME="D:\Sakto AI\Development\ONB experiments\.hf-cache"
    .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen2.5-1.5B-Instruct', local_dir=r'D:\Sakto AI\Development\ONB experiments\models\Qwen2.5-1.5B-Instruct', ignore_patterns=['*.gguf','*.bin','*.h5','*.msgpack','*.onnx','original/*'])"

Model directory: D:\Sakto AI\Development\ONB experiments\models\Qwen2.5-1.5B-Instruct

Files (safetensors weights, not GGUF):

    config.json, generation_config.json, tokenizer.json, tokenizer_config.json,
    vocab.json, merges.txt, model.safetensors (2944.4 MB), LICENSE, README.md, .gitattributes

Total size: 2.89 GiB.

## 5. Probe results

    torch 2.5.1+cu121
    cuda available: True
    device: NVIDIA GeForce GTX 1050 Ti with Max-Q Design
    cuda build: 12.1
    AutoTokenizer import ok
    onb.forge import ok

No full model load or inference was run.

## Blockers

None outstanding. All tasks completed.
