"""Download/cache the ImageNet ResNet34 weights once (HF_HUB_DISABLE_XET is set in models.py)."""
from models import build_model

for m in "AC":  # A uses the plain encoder, C/B the U-Net: same hub file
    build_model(m)
print("weights cached")
