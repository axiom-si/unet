# -*- coding: utf-8 -*-
"""Prepare a compact 32x32 U-Net dataset from unet/data.

Each source directory contains one RGBA image and several binary instance masks.
All masks of an image are merged into a single binary foreground mask (logical OR),
then the image is converted to grayscale and both are resized to 32x32.
Outputs PNG pairs and train/val/test manifests into unet/src/data32.
"""
from __future__ import print_function
import os
import sys

from PIL import Image, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
OUT_DIR = os.path.join(HERE, "data32")
SIZE = 32
TRAIN_N, VAL_N, TEST_N = 16, 4, 4


def merge_masks(mask_dir):
    names = sorted(os.listdir(mask_dir))
    first = Image.open(os.path.join(mask_dir, names[0])).convert("L")
    union = Image.new("L", first.size, 0)
    for name in names:
        m = Image.open(os.path.join(mask_dir, name)).convert("L")
        if m.size != union.size:
            m = m.resize(union.size, Image.NEAREST)
        union = ImageChops.lighter(union, m)
    return union


def main():
    if not os.path.isdir(DATA_DIR):
        print("data directory not found: " + DATA_DIR)
        return 2
    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)
    selected = []
    for d in sorted(os.listdir(DATA_DIR)):
        img_dir = os.path.join(DATA_DIR, d, "images")
        mask_dir = os.path.join(DATA_DIR, d, "masks")
        if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
            continue
        img_names = sorted(os.listdir(img_dir))
        mask_names = sorted(os.listdir(mask_dir))
        if not img_names or not mask_names:
            continue
        im = Image.open(os.path.join(img_dir, img_names[0]))
        W, H = im.size
        if W < 64 or H < 64:
            continue
        union = merge_masks(mask_dir)
        hist = union.histogram()
        fg = sum(hist[128:]) / float(W * H)
        if fg < 0.03 or fg > 0.50:
            continue
        selected.append((d, im, union, fg))
        if len(selected) >= TRAIN_N + VAL_N + TEST_N:
            break
    if len(selected) < TRAIN_N + VAL_N + TEST_N:
        print("not enough suitable samples: %d" % len(selected))
        return 1
    splits = [("train", selected[:TRAIN_N]),
              ("val", selected[TRAIN_N:TRAIN_N + VAL_N]),
              ("test", selected[TRAIN_N + VAL_N:TRAIN_N + VAL_N + TEST_N])]
    for split_name, items in splits:
        lines = []
        for idx, (d, im, union, fg) in enumerate(items):
            gray = im.convert("L").resize((SIZE, SIZE), Image.BILINEAR)
            mask = union.resize((SIZE, SIZE), Image.NEAREST)
            img_name = "%s_%02d_img.png" % (split_name, idx)
            mask_name = "%s_%02d_mask.png" % (split_name, idx)
            gray.save(os.path.join(OUT_DIR, img_name))
            mask.save(os.path.join(OUT_DIR, mask_name))
            lines.append("%s|%s" % (img_name, mask_name))
            print("%s[%02d] %s fg=%.3f" % (split_name, idx, d[:12], fg))
        with open(os.path.join(OUT_DIR, split_name + ".txt"), "wb") as f:
            f.write(("\n".join(lines) + "\n").encode("ascii"))
    print("wrote %d train / %d val / %d test samples to %s" % (TRAIN_N, VAL_N, TEST_N, OUT_DIR))
    return 0


if __name__ == "__main__":
    sys.exit(main())
