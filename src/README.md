# AXIOM U-Net segmentation project

This directory contains a pure-AXIOM U-Net implementation built on the
`Axiom.BCL.Image` PNG codec (`../../bcl/src/Image/Image.axproj`) and flat F64
neural-network operators written in AXIOM (`unet_ops.axm`, `unet_model.axm`).

## Architecture

Input is a 32x32 grayscale image (`[N, 32, 32, 1]`), base channels `C = 4`:

```
enc1 = relu(conv3x3(1 -> C))          32x32xC
p1   = maxpool2x2(enc1)               16x16xC
enc2 = relu(conv3x3(C -> 2C))         16x16x2C
p2   = maxpool2x2(enc2)               8x8x2C
bot  = relu(conv3x3(2C -> 4C))        8x8x4C
up1  = upsample2x(bot)                16x16x4C
cat1 = concat(up1, enc2)              16x16x6C
dec1 = relu(conv3x3(6C -> 2C))        16x16x2C
up2  = upsample2x(dec1)               32x32x2C
cat2 = concat(up2, enc1)              32x32x3C
dec2 = relu(conv3x3(3C -> C))         32x32xC
logits = conv1x1(C -> 1)              32x32x1
```

Training uses BCE-with-logits loss, backpropagation through all convolution,
ReLU, max-pool, nearest-upsample and skip-concatenation layers, and Adam
optimization (lr 0.01, batch size 1, deterministic seed 42). Parameters: 3681.

## Dataset preparation

`prepare_dataset.py` scans `../data` (one RGBA image + several binary instance
masks per directory), merges all masks of an image into one foreground mask,
converts images to grayscale and resizes both to 32x32, then writes 16 train,
4 validation and 4 test pairs plus manifests into `data32/`:

```bash
python prepare_dataset.py
```

## Build and run

```bash
axc build unet/src/Unet.axproj
unet/src/bin/Unet.exe unet/src/data32 30 0.01
```

Optional arguments: `[data_dir] [epochs] [learning_rate]`. The program prints
per-epoch train/validation loss, accuracy, Dice and IoU, evaluates the test
split, writes predicted binary masks `data32/pred_0.png` ... `pred_3.png`, and
exits 0 when test Dice >= 0.45. With 30 epochs the reference run reaches
train loss 0.229, validation Dice 0.723, test accuracy 0.919, test Dice 0.673,
test IoU 0.507.
