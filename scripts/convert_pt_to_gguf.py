"""Convert BeatNet+ PyTorch weights (.pt state_dict) to GGUF for beatnetplus.cpp.

Also bakes the madmom feature-extraction constants into the file as tensors:
  feats.filterbank  (882, 144)  LogarithmicFilterbank matrix
  feats.window      (1764,)     Hann window np.hanning(1764)

Run from the BeatNet-Plus repo root with its PDM venv:
    pdm run python ../beatnetplus.cpp/scripts/convert_pt_to_gguf.py \
        --weights src/BeatNetPlus/models/generic_weights.pt \
        --out ../beatnetplus.cpp/models/generic-f32.gguf
"""

import argparse

import BeatNetPlus  # noqa: F401  (installs the np.float shim for madmom)
import numpy as np
import torch
import gguf

from madmom.audio.signal import Signal
from madmom.audio.signal import FramedSignal
from madmom.audio.stft import ShortTimeFourierTransform
from madmom.audio.spectrogram import FilteredSpectrogram

SAMPLE_RATE = 22050
WIN_LENGTH = 1764
HOP_SIZE = 441

EXPECTED_TENSORS = [
    "conv1.weight", "conv1.bias",
    "linear0.weight", "linear0.bias",
    "output_linear.weight", "output_linear.bias",
] + [
    f"lstm.{kind}_l{layer}"
    for layer in range(4)
    for kind in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
]


def make_filterbank():
    """Reproduce the exact filterbank used by LOG_SPECT (madmom)."""
    sig = Signal(np.zeros(SAMPLE_RATE, dtype=np.float32),
                 sample_rate=SAMPLE_RATE, num_channels=1)
    frames = FramedSignal(sig, frame_size=WIN_LENGTH, hop_size=HOP_SIZE)
    stft = ShortTimeFourierTransform(frames)
    fs = FilteredSpectrogram(stft, num_bands=24, fmin=30, fmax=17000,
                             norm_filters=True)
    fb = np.asarray(fs.filterbank, dtype=np.float32)
    return fb  # (882, num_bands=144)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sd = torch.load(args.weights, map_location="cpu")
    missing = [n for n in EXPECTED_TENSORS if n not in sd]
    if missing:
        raise SystemExit(f"missing tensors in state_dict: {missing}")

    fb = make_filterbank()
    window = np.hanning(WIN_LENGTH).astype(np.float32)

    w = gguf.GGUFWriter(args.out, "beatnetplus")
    w.add_uint32("beatnetplus.dim_in", 288)
    w.add_uint32("beatnetplus.num_cells", 150)
    w.add_uint32("beatnetplus.num_layers", 4)
    w.add_uint32("beatnetplus.sample_rate", SAMPLE_RATE)
    w.add_uint32("beatnetplus.win_length", WIN_LENGTH)
    w.add_uint32("beatnetplus.hop_size", HOP_SIZE)
    w.add_uint32("beatnetplus.num_bands", fb.shape[1])

    for name in EXPECTED_TENSORS:
        t = sd[name].detach().to(torch.float32).numpy()
        w.add_tensor(name, np.ascontiguousarray(t))
        print(f"  {name:24s} {tuple(t.shape)}")

    w.add_tensor("feats.filterbank", np.ascontiguousarray(fb))
    print(f"  feats.filterbank         {tuple(fb.shape)}")
    w.add_tensor("feats.window", window)
    print(f"  feats.window             {tuple(window.shape)}")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    n_params = sum(int(np.prod(sd[n].shape)) for n in EXPECTED_TENSORS)
    print(f"wrote {args.out} ({n_params} params)")


if __name__ == "__main__":
    main()
