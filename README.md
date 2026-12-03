# patch-shuffle

Deterministic patch derangement for images (Pillow + NumPy). Pixels are moved, never altered.

```bash
python3 patch_shuffle.py shuffle input/original.png                 # seed 12345, sizes 8 16 32 64 -> output/
python3 patch_shuffle.py shuffle IMG --seed 7 --sizes 12 48 --out out2
python3 patch_shuffle.py unshuffle output/original_p64_s12345.png output/original_p64_s12345.perm.json -o back.png
python3 -m unittest -v test_patch_shuffle
```

Each run writes `<stem>_p<size>_s<seed>.png`, a matching `.perm.json` (`perm[dst] = src`, row-major tiles),
and `<stem>_s<seed>_comparison.png` (downscaled panels, for viewing only). Unless `--no-verify` is given it
checks resolution/mode, lossless save, identical pixel multiset, no fixed patches, same-seed reproducibility,
exact reversal, and that the input file is byte-identical afterwards. Exit code 1 if any check fails.

Non-divisible sizes: leftover strips become narrower edge patches, and patches only swap with patches of the
same shape. A shape that occurs once (the corner, or a strip one patch long) cannot be deranged; it is reported
as `fixed=N`, never hidden. The 1536x1024 input divides evenly by 8/16/32/64, so those runs have zero fixed patches.
