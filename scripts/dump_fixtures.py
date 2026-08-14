"""Dump reference fixtures from the Python BeatNet+ pipeline for C++ parity tests.

For each input audio file this writes (fp32 .npy):
  <name>_audio.npy   mono 22050 Hz audio as loaded by librosa (parity input)
  <name>_feats.npy   (T, 288) log-spectrogram + diff features
  <name>_acts.npy    (T, 2)   [P(beat), P(downbeat)] activations
  <name>_beats.npy   (N, 2)   [time_seconds, type(1=downbeat, 2=beat)] from PF

Run from the BeatNet-Plus repo root with its PDM venv:
    pdm run python ../beatnetplus.cpp/scripts/dump_fixtures.py \
        --weights src/BeatNetPlus/models/generic_weights.pt \
        --out ../beatnetplus.cpp/fixtures \
        kick=test/test_data/808kick120bpm.mp3 edm=../edm_song.mp3
"""

import argparse
import os

import BeatNetPlus  # noqa: F401  (numpy shim)
import librosa
import numpy as np

from BeatNetPlus.inference import BeatNetPlusInference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("inputs", nargs="+", help="name=path pairs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    for pair in args.inputs:
        name, path = pair.split("=", 1)
        audio, _ = librosa.load(path, sr=22050)
        audio = audio.astype(np.float32)
        np.save(os.path.join(args.out, f"{name}_audio.npy"), audio)

        # fresh estimator per file: the PF is stateful
        est = BeatNetPlusInference(args.weights, mode="online",
                                   inference_model="PF")

        feats = est.proc.process_audio(audio).T.astype(np.float32)  # (T, 288)
        np.save(os.path.join(args.out, f"{name}_feats.npy"), feats)

        acts = np.ascontiguousarray(est._get_activations(feats),
                                    dtype=np.float32)  # (T, 2)
        np.save(os.path.join(args.out, f"{name}_acts.npy"), acts)

        beats = np.asarray(est.estimator.process(acts), dtype=np.float32)
        np.save(os.path.join(args.out, f"{name}_beats.npy"), beats)

        ibi = np.median(np.diff(beats[:, 0])) if len(beats) > 2 else float("nan")
        print(f"{name}: audio={len(audio)} samples, feats={feats.shape}, "
              f"beats={len(beats)} (downbeats={(beats[:,1]==1).sum()}), "
              f"median IBI={ibi:.3f}s => {60.0/ibi:.1f} BPM")


if __name__ == "__main__":
    main()
