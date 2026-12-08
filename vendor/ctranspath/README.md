# Official CTransPath dependencies

Upstream: https://github.com/Xiyue-Wang/TransPath

- Code commit is recorded in `source_commit.json`.
- `ctran.py` is the unmodified official ConvStem/model factory.
- Official modified timm archive: Google Drive ID `1JV7aj9rKqGedXY1TdDfi3dP07022hcgZ`.
- Archive SHA256: `6f61b4881c0e34a73600f2307f68e7e7cf5a0330def77c41a2ec7fb8428917cf`.
- Official checkpoint: Google Drive ID `1DoDx_70_TLj98gTf6YTXnu4tFhsFocDX`.
- Checkpoint is stored in `weights/ctranspath/ctranspath.pth`.
- Checkpoint SHA256: `7c998680060c8743551a412583fac689db43cec07053b72dfec6dcd810113539`.

The modified timm is installed only in `.venv_wsi`; the system timm is unchanged.
Upstream code is GPLv3 and provided for non-commercial academic research; see its
repository license. Weights are loaded with `weights_only=True` and `strict=True`.

Setup after creating a system-site-packages venv:

```bash
.venv_wsi/bin/python -m pip install --no-deps openslide-python==1.4.7 openslide-bin==4.0.1.2
.venv_wsi/bin/python -m pip install --no-deps vendor/ctranspath/timm-0.5.4.tar
```
