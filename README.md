# cv-apexes

A personal shelf of the computer vision models that worked best in hands-on trials, ready to run one-off from a web UI.

Models are picked from papers by trying them on my own data, not by benchmark scores. The ones that hold up are sorted by task (depth, segmentation, human mesh recovery, and so on). Inference runs on [Modal](https://modal.com) GPUs, so nothing needs a local GPU.

## Setup

```bash
git clone https://github.com/DenDen047/cv-apexes.git
cd cv-apexes
cp config.example.toml config.toml   # personal settings, not committed
```

Edit `config.toml` to point at your own Zotero collection, data folder and Modal environment. Only the template `config.example.toml` is tracked by git.

## Status

Early setup. No models are wired up yet.
