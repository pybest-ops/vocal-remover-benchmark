#!/usr/bin/env python3
"""Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR, in dB)
between a ground-truth reference audio stem and a separated estimate.

Usage:
    python scripts/si_sdr.py --reference vocals_gt.wav --estimate vocals_out.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def compute_si_sdr(reference: np.ndarray, estimate: np.ndarray, eps: float = 1e-8) -> float:
    """Return mean channel SI-SDR in dB for 1D (mono) or 2D (samples, channels) arrays."""
    if reference.ndim == 1:
        reference = reference[:, None]
    if estimate.ndim == 1:
        estimate = estimate[:, None]

    n_samples = min(reference.shape[0], estimate.shape[0])
    n_channels = min(reference.shape[1], estimate.shape[1])
    ref = reference[:n_samples, :n_channels].astype(np.float64)
    est = estimate[:n_samples, :n_channels].astype(np.float64)

    scores = []
    for ch in range(n_channels):
        r = ref[:, ch] - np.mean(ref[:, ch])
        e = est[:, ch] - np.mean(est[:, ch])
        ref_energy = np.dot(r, r) + eps
        proj = (np.dot(e, r) / ref_energy) * r
        noise = e - proj
        ratio = (np.dot(proj, proj) + eps) / (np.dot(noise, noise) + eps)
        scores.append(10.0 * np.log10(ratio))

    return float(np.mean(scores))


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute SI-SDR (dB) between two audio files.")
    parser.add_argument("--reference", required=True, type=Path, help="Ground-truth stem WAV path")
    parser.add_argument("--estimate", required=True, type=Path, help="Separated output audio path")
    args = parser.parse_args()

    ref, sr_ref = sf.read(args.reference, always_2d=True)
    est, sr_est = sf.read(args.estimate, always_2d=True)

    if sr_ref != sr_est:
        print(f"Error: sample rate mismatch ({sr_ref} Hz vs {sr_est} Hz). Resample first.", file=sys.stderr)
        return 1

    score = compute_si_sdr(ref, est)
    print(f"SI-SDR: {score:+.2f} dB (channels={min(ref.shape[1], est.shape[1])}, sr={sr_ref} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
