#pragma once

#include <cstdint>
#include <vector>

struct beatnet_model;

// madmom-parity LOG_SPECT features (PORTING_TO_CPP_GGML.md §1.1 / §4.2):
// 22050 Hz mono audio -> (T, 288) log-filtered spectrogram + positive
// first-order difference (diff_frames = 1), T = len(audio)/441 + 1.
// Filterbank and Hann window are the tensors baked into the model GGUF.
// Returns row-major (T, 2*num_bands); T is written to T_out.
std::vector<float> compute_features(const float * audio, int64_t n_samples,
                                    const beatnet_model & m, int64_t & T_out);
