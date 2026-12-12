"""Fit a recording directly with a harmonic SynthAX synthesizer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import TypedDict

import crepe
import flax.linen as nn
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import optax
import soundfile as sf
from synthax.config import SynthConfig
from synthax.synth import BaseSynth

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class PlaybackSettings(TypedDict):
    mode: str
    loop_start_time_seconds: float | None
    loop_end_time_seconds: float
    end_time_seconds: float
    one_shot_amplitude_scale: list[float] | None


class HarmonicFitSynth(BaseSynth):
    """A SynthAX module with trainable gain and per-harmonic timbre correction."""

    config: SynthConfig

    def setup(self):
        pass

    @nn.compact
    def __call__(
        self,
        f0_hz: jax.Array,
        global_amp_raw: jax.Array,
        harmonic_amp_raw: jax.Array,
        n_samples: int,
    ) -> jax.Array:
        n_harmonics = harmonic_amp_raw.shape[1]
        harmonic_log_gain = self.param(
            "harmonic_log_gain",
            nn.initializers.constant(0.03),
            (n_harmonics,),
        )
        global_log_gain = self.param(
            "global_log_gain",
            nn.initializers.constant(0.03),
            (),
        )

        f0_angular = f0_hz * (2.0 * jnp.pi / self.sample_rate)
        harmonic_ratios = jnp.arange(
            1, n_harmonics + 1, dtype=f0_angular.dtype
        )[None, :, None]
        frequencies = f0_angular[:, None, :] * harmonic_ratios

        harmonic_amps = _harmonic_amplitudes(
            frequencies, global_amp_raw, harmonic_amp_raw,
            harmonic_log_gain, global_log_gain,
        )

        amplitudes_at_samples = _linear_upsample(harmonic_amps, n_samples)
        frequencies_at_samples = _linear_upsample(frequencies, n_samples)
        phase = jnp.cumsum(
            jnp.concatenate(
                [
                    jnp.zeros_like(frequencies_at_samples[:, :, :1]),
                    frequencies_at_samples,
                ],
                axis=-1,
            ),
            axis=-1,
        )[:, :, :-1]
        audio = jnp.sum(jnp.sin(phase) * amplitudes_at_samples, axis=1)
        return audio


def _scale_parameter(value: jax.Array) -> jax.Array:
    return 2.0 * jax.nn.sigmoid(value) ** jnp.log(10.0) + 1e-7


def _harmonic_amplitudes(
    frequencies: jax.Array,
    global_amp_raw: jax.Array,
    harmonic_amp_raw: jax.Array,
    harmonic_log_gain: jax.Array,
    global_log_gain: jax.Array,
) -> jax.Array:
    harmonic_amps = _scale_parameter(harmonic_amp_raw) * (frequencies < jnp.pi)
    harmonic_amps = harmonic_amps / jnp.sum(harmonic_amps, axis=1, keepdims=True)
    return (
        harmonic_amps
        * _scale_parameter(global_amp_raw)[:, None, :]
        * jnp.exp(harmonic_log_gain)[None, :, None]
        * jnp.exp(global_log_gain)
    )


NOISE_BANDS = 16
NOISE_FRAME_SIZE = 512
NOISE_INITIAL_RAW = -3.5
NOISE_SMOOTHNESS_WEIGHT = 2.0
NOISE_ONSET_PROTECT_SECONDS = 0.1
HARMONIC_SMOOTHNESS_WEIGHT = 10.0
HARMONIC_ONSET_PROTECT_SECONDS = 0.1
REVERB_LENGTH_SECONDS = 1.0


def _noise_band_edges(sample_rate: int, n_bands: int = NOISE_BANDS) -> np.ndarray:
    """Band edges in Hz: the first band starts at 0, the rest are log-spaced."""
    edges = np.geomspace(100.0, sample_rate / 2.0, n_bands + 1)
    edges[0] = 0.0
    return edges


def _filtered_noise(
    noise_raw: jax.Array,
    noise: jax.Array,
    sample_rate: int,
    n_samples: int,
) -> jax.Array:
    """Filter white noise with time-varying band magnitudes (overlap-add STFT).

    noise_raw has shape (bands, frames) and is scaled like the harmonic tracks.
    Each band's magnitude is the flat gain applied to the noise inside the band.
    """
    frame_size = NOISE_FRAME_SIZE
    hop = frame_size // 2
    edges = _noise_band_edges(sample_rate, noise_raw.shape[0])
    bin_frequencies = np.fft.rfftfreq(frame_size, 1.0 / sample_rate)
    bin_band = np.clip(
        np.searchsorted(edges, bin_frequencies, side="right") - 1,
        0,
        noise_raw.shape[0] - 1,
    )
    n_frames = n_samples // hop + 1
    magnitudes = _linear_upsample(_scale_parameter(noise_raw), n_frames)
    bin_magnitudes = jnp.take(magnitudes, jnp.asarray(bin_band), axis=0).T

    window = jnp.sqrt(jnp.hanning(frame_size + 1)[:-1]).astype(noise.dtype)
    padded = jnp.pad(noise, (frame_size // 2, frame_size))
    starts = jnp.arange(n_frames) * hop
    indices = starts[:, None] + jnp.arange(frame_size)[None, :]
    spectra = jnp.fft.rfft(padded[indices] * window, axis=-1) * bin_magnitudes
    frames = jnp.fft.irfft(spectra, n=frame_size, axis=-1) * window
    output = jnp.zeros(padded.shape[0], dtype=noise.dtype).at[indices].add(frames)
    return output[frame_size // 2: frame_size // 2 + n_samples]


def _noise_magnitude_tracks(noise_raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(noise_raw, dtype=np.float64)
    return 2.0 * (1.0 / (1.0 + np.exp(-raw))) ** math.log(10.0) + 1e-7


def _exp_decay_ir(gain_raw: jax.Array, decay_raw: jax.Array, noise: jax.Array) -> jax.Array:
    time = jnp.linspace(0.0, 1.0, noise.shape[0])
    ir = _scale_parameter(gain_raw) * jnp.exp(-(2.0 + jnp.exp(decay_raw)) * time) * noise
    return ir.at[0].set(0.0)


def _apply_reverb(audio: jax.Array, ir: jax.Array) -> jax.Array:
    fft_size = 1 << (audio.shape[0] + ir.shape[0] - 2).bit_length()
    wet = jnp.fft.irfft(jnp.fft.rfft(audio, fft_size) * jnp.fft.rfft(ir, fft_size), fft_size)
    return audio + wet[:audio.shape[0]]


def _temporal_smoothness_loss(
    magnitudes: jax.Array, duration_seconds: float, onset_seconds: float,
) -> jax.Array:
    changes = jnp.diff(magnitudes, axis=-1)
    times = jnp.linspace(0.0, duration_seconds, magnitudes.shape[-1])
    weights = jnp.where(times[1:] <= onset_seconds, 0.1, 1.0)
    return jnp.mean(jnp.sum(jnp.square(changes), axis=-2) * weights)


def _noise_smoothness_loss(noise_raw: jax.Array, duration_seconds: float) -> jax.Array:
    return _temporal_smoothness_loss(
        _scale_parameter(noise_raw), duration_seconds, NOISE_ONSET_PROTECT_SECONDS
    )


def _most_stable_pitch(f0_hz: np.ndarray, radius_cents: float = 25.0) -> float:
    """Return the median of the largest cluster of frames within +/-radius_cents."""
    cents = 1200.0 * np.log2(np.asarray(f0_hz, dtype=np.float64))
    near = np.abs(cents[:, None] - cents[None, :]) <= radius_cents
    densest = int(np.argmax(near.sum(axis=1)))
    return float(2.0 ** (np.median(cents[near[densest]]) / 1200.0))


def _prepare_source(
    input_path: Path,
    output_dir: Path,
    duration: float,
    n_harmonics: int,
    frame_ms: float,
    fixed_pitch: bool = False,
) -> Path:
    if duration <= 0:
        raise ValueError("--duration must be positive")
    if n_harmonics < 1:
        raise ValueError("--harmonics must be at least 1")
    if frame_ms <= 0:
        raise ValueError("--frame-ms must be positive")

    audio_data, sample_rate = sf.read(
        str(input_path), dtype="float32", always_2d=True
    )
    if audio_data.size == 0:
        raise ValueError(f"{input_path} contains no audio samples")
    mono_audio = audio_data.mean(axis=1)
    mono_audio = mono_audio[: int(sample_rate * duration)]
    if mono_audio.size < 2048:
        raise ValueError("The input must contain at least 2048 samples")
    if not np.isfinite(mono_audio).all():
        raise ValueError(f"{input_path} contains non-finite audio samples")

    print(f"Analyzing {input_path} ({sample_rate} Hz, {mono_audio.size} samples)")
    f0_times, detected, f0_confidence, _ = crepe.predict(
        mono_audio, sample_rate, step_size=frame_ms, viterbi=True, verbose=0,
    )
    f0_hz = np.asarray(detected, dtype=np.float32).reshape(1, -1)
    f0_times = np.asarray(f0_times, dtype=np.float64).reshape(-1)
    f0_confidence = np.asarray(f0_confidence, dtype=np.float32).reshape(-1)
    if f0_hz.shape[-1] < 2 or not np.isfinite(f0_hz).all() or np.any(f0_hz <= 0):
        raise ValueError("CREPE did not return a valid fundamental-frequency track")
    if f0_times.size != f0_hz.shape[-1] or f0_confidence.size != f0_hz.shape[-1]:
        raise ValueError("CREPE pitch, time, and confidence tracks must have matching lengths")
    if (
        not np.isfinite(f0_times).all()
        or np.any(f0_times < 0)
        or np.any(np.diff(f0_times) <= 0)
        or not np.isfinite(f0_confidence).all()
        or np.any((f0_confidence < 0) | (f0_confidence > 1))
    ):
        raise ValueError("CREPE returned invalid time or confidence values")
    if fixed_pitch:
        stable_hz = _most_stable_pitch(f0_hz[0])
        print(f"Fixed pitch: {stable_hz:.2f} Hz")
        f0_hz = np.full_like(f0_hz, stable_hz)
    print(f"Pitch frames: {f0_hz.shape[-1]} (CREPE)")

    output_dir.mkdir(parents=True, exist_ok=True)
    analysis_path = output_dir / "source_analysis.npz"
    rng = np.random.default_rng(0)
    np.savez_compressed(
        analysis_path,
        f0_hz=f0_hz,
        f0_times_seconds=np.asarray(f0_times, dtype=np.float32),
        f0_confidence=np.asarray(f0_confidence, dtype=np.float32),
        global_amp=rng.standard_normal(f0_hz.shape).astype(np.float32),
        harmonic_amplitudes=rng.standard_normal(
            (1, n_harmonics, f0_hz.shape[-1])
        ).astype(np.float32),
        reference_audio=mono_audio[None, :],
        sample_rate=np.asarray(sample_rate, dtype=np.int32),
    )
    return analysis_path


def _linear_upsample(value: jax.Array, n_samples: int) -> jax.Array:
    n_frames = value.shape[-1]
    source_position = (
        (jnp.arange(n_samples, dtype=value.dtype) + 0.5)
        * (n_frames / n_samples)
        - 0.5
    )
    lower = jnp.floor(source_position).astype(jnp.int32)
    fraction = source_position - lower
    left = jnp.take(value, jnp.clip(lower, 0, n_frames - 1), axis=-1)
    right = jnp.take(value, jnp.clip(lower + 1, 0, n_frames - 1), axis=-1)
    return left * (1.0 - fraction) + right * fraction


def _magnitude_spectrograms(
    audio: jax.Array,
    resolutions: tuple[int, ...],
) -> tuple[jax.Array, ...]:
    spectrograms = []
    for fft_size in resolutions:
        hop_size = fft_size // 4
        frame_count = audio.shape[0] // hop_size + 1
        padded = jnp.pad(audio, (fft_size // 2, fft_size // 2))
        starts = jnp.arange(frame_count) * hop_size
        frames = jnp.take(
            padded,
            starts[:, None] + jnp.arange(fft_size)[None, :],
            axis=0,
        )
        window = jnp.hanning(fft_size).astype(audio.dtype)
        spectrograms.append(jnp.abs(jnp.fft.rfft(frames * window, axis=-1)))
    return tuple(spectrograms)


def _spectral_loss(
    prediction: tuple[jax.Array, ...],
    target: tuple[jax.Array, ...],
) -> jax.Array:
    losses = []
    for predicted_magnitude, target_magnitude in zip(prediction, target):
        losses.append(jnp.mean(jnp.abs(predicted_magnitude - target_magnitude)))
        losses.append(
            jnp.mean(
                jnp.abs(
                    jnp.log(predicted_magnitude + 1e-7)
                    - jnp.log(target_magnitude + 1e-7)
                )
            )
        )
    return jnp.sum(jnp.stack(losses))


def _load_export(path: Path) -> tuple[np.ndarray, ...]:
    with np.load(path) as data:
        required = {
            "f0_hz",
            "global_amp",
            "harmonic_amplitudes",
            "reference_audio",
            "sample_rate",
        }
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{path} is missing required arrays: {sorted(missing)}")
        f0_hz = np.asarray(data["f0_hz"], dtype=np.float32)
        f0_times = (
            np.asarray(data["f0_times_seconds"], dtype=np.float64)
            if "f0_times_seconds" in data.files
            else None
        )
        f0_confidence = (
            np.asarray(data["f0_confidence"], dtype=np.float32)
            if "f0_confidence" in data.files
            else None
        )
        global_amp = np.asarray(data["global_amp"], dtype=np.float32)
        harmonic_amplitudes = np.asarray(data["harmonic_amplitudes"], dtype=np.float32)
        reference_audio = np.asarray(data["reference_audio"], dtype=np.float32)
        sample_rate_value = np.asarray(data["sample_rate"])

    if sample_rate_value.size != 1:
        raise ValueError("sample_rate must contain exactly one value")
    sample_rate = int(sample_rate_value.reshape(()))
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    if f0_hz.ndim == 1:
        f0_hz = f0_hz[None, :]
    if f0_times is None:
        f0_times = np.linspace(
            0.0,
            (reference_audio.shape[-1] - 1) / sample_rate,
            num=f0_hz.shape[-1],
            dtype=np.float64,
        )
    if f0_confidence is None:
        f0_confidence = np.ones(f0_hz.shape[-1], dtype=np.float32)
    if f0_times.ndim != 1 or f0_times.size != f0_hz.shape[-1]:
        raise ValueError("f0_times_seconds must have one timestamp per f0 frame")
    if f0_confidence.ndim != 1 or f0_confidence.size != f0_hz.shape[-1]:
        raise ValueError("f0_confidence must have one value per f0 frame")
    if not np.isfinite(f0_times).all() or np.any(np.diff(f0_times) <= 0):
        raise ValueError("f0_times_seconds must be finite and strictly increasing")
    if (
        not np.isfinite(f0_confidence).all()
        or np.any(f0_confidence < 0)
        or np.any(f0_confidence > 1)
    ):
        raise ValueError("f0_confidence values must be finite and in [0, 1]")
    if global_amp.ndim == 1:
        global_amp = global_amp[None, :]
    if harmonic_amplitudes.ndim == 2:
        harmonic_amplitudes = harmonic_amplitudes[None, :, :]
    if reference_audio.ndim == 1:
        reference_audio = reference_audio[None, :]

    if f0_hz.ndim != 2 or global_amp.ndim != 2:
        raise ValueError("f0_hz and global_amp must have shape (batch, frames)")
    if harmonic_amplitudes.ndim != 3:
        raise ValueError(
            "harmonic_amplitudes must have shape (batch, harmonics, frames)"
        )
    if reference_audio.ndim != 2 or reference_audio.shape[0] != 1:
        raise ValueError("reference_audio must have shape (samples,) or (1, samples)")
    if f0_hz.shape[0] != 1 or global_amp.shape[0] != 1:
        raise ValueError("Only a single audio item is supported")
    if harmonic_amplitudes.shape[0] != 1:
        raise ValueError("Only a single audio item is supported")
    if not (
        f0_hz.shape[1]
        == global_amp.shape[1]
        == harmonic_amplitudes.shape[2]
    ):
        raise ValueError("All parameter tracks must have the same frame count")
    if f0_hz.shape[1] < 2:
        raise ValueError("At least two parameter frames are required")
    if reference_audio.shape[1] < 2048:
        raise ValueError("reference_audio must contain at least 2048 samples")
    for name, value in (
        ("f0_hz", f0_hz),
        ("global_amp", global_amp),
        ("harmonic_amplitudes", harmonic_amplitudes),
        ("reference_audio", reference_audio),
    ):
        if not np.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")

    return (
        f0_hz,
        global_amp,
        harmonic_amplitudes,
        reference_audio,
        np.asarray(sample_rate, dtype=np.int32),
        f0_times,
        f0_confidence,
    )


def _load_analysis_losses(path: Path) -> dict[str, float]:
    with np.load(path) as data:
        if "analysis_losses" not in data.files:
            return {}
        losses = np.asarray(data["analysis_losses"], dtype=np.float64)
    if (
        losses.ndim != 1
        or losses.size == 0
        or not np.isfinite(losses).all()
        or np.any(losses < 0)
    ):
        raise ValueError("analysis_losses must be a non-empty array of finite non-negative values")
    return {
        "harmonic_analysis_initial": float(losses[0]),
        "harmonic_analysis_last_step": float(losses[-1]),
    }


def _write_comparison(
    path: Path,
    target: np.ndarray,
    prediction: np.ndarray,
    sample_rate: int,
    losses: list[float],
    target_label: str,
) -> None:
    seconds = np.arange(target.shape[0]) / sample_rate
    figure, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)

    axes[0, 0].plot(seconds, target, label=target_label)
    axes[0, 0].plot(seconds, prediction, alpha=0.75, label="SynthAX fit")
    axes[0, 0].set_title("Waveform")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].legend()

    for axis, audio, title in (
        (axes[0, 1], target, f"{target_label} spectrogram"),
        (axes[1, 0], prediction, "SynthAX fit spectrogram"),
    ):
        axis.specgram(
            audio,
            NFFT=1024,
            Fs=sample_rate,
            noverlap=768,
            cmap="magma",
        )
        axis.set_ylim(0, sample_rate / 2)
        axis.set_title(title)
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("Frequency (Hz)")

    axes[1, 1].plot(losses)
    axes[1, 1].set_title("SynthAX fitting loss")
    axes[1, 1].set_xlabel("Optimization step")
    axes[1, 1].set_ylabel("Multi-resolution spectral loss")
    figure.savefig(path, dpi=160)
    plt.close(figure)


ONSET_PROTECT_SECONDS = 0.2


def _despike_harmonic_tracks(
    tracks: np.ndarray,
    protected_harmonics: int = 5,
    ratio: float = 7.0,
    time_windows: tuple[int, ...] = (7, 25, 61),
    harmonic_window: int = 25,
    min_share: float = 1e-3,
    onset_frames: int = 0,
) -> np.ndarray:
    """Smooth harmonics that stand out from their time or harmonic neighbors.

    Temporal spikes are replaced by the median over each window in time_windows,
    applied from short to long so spikes of different durations are removed.
    The first onset_frames frames are exempt so the attack keeps its sharpness.
    A harmonic that stays above the median of nearby harmonics is scaled down to
    that median in every frame. The lowest harmonics are left unchanged.
    """
    result = np.array(tracks, dtype=np.float64)
    if result.ndim != 2:
        raise ValueError("tracks must have shape (harmonics, frames)")
    n_harmonics, n_frames = result.shape
    if n_harmonics <= protected_harmonics or n_frames < 3:
        return result

    for window in sorted(time_windows):
        window = min(window, n_frames if n_frames % 2 else n_frames - 1)
        pad = window // 2
        padded = np.pad(result, ((0, 0), (pad, pad)), mode="edge")
        median = np.median(
            np.lib.stride_tricks.sliding_window_view(padded, window, axis=1),
            axis=-1,
        )
        spikes = result > ratio * np.maximum(median, 1e-12)
        spikes[:protected_harmonics] = False
        spikes[:, :onset_frames] = False
        result = np.where(spikes, median, result)

    totals = np.maximum(result.sum(axis=0, keepdims=True), 1e-12)
    mean_share = (result / totals).mean(axis=1)
    half = harmonic_window // 2
    reference = np.array(
        [
            np.median(mean_share[max(0, index - half): index + half + 1])
            for index in range(n_harmonics)
        ]
    )
    standing_out = (
        (np.arange(n_harmonics) >= protected_harmonics)
        & (mean_share > min_share)
        & (mean_share > ratio * np.maximum(reference, 1e-12))
    )
    gain = np.where(standing_out, reference / np.maximum(mean_share, 1e-12), 1.0)
    return result * gain[:, None]


def _render_harmonic_tracks(
    f0_hz: np.ndarray,
    harmonic_tracks: np.ndarray,
    sample_rate: int,
    n_samples: int,
) -> np.ndarray:
    f0_track = jnp.asarray(f0_hz, dtype=jnp.float32).reshape(1, 1, -1)
    ratios = jnp.arange(1, harmonic_tracks.shape[0] + 1, dtype=jnp.float32)[None, :, None]
    frequencies = f0_track * ratios * (2.0 * jnp.pi / sample_rate)
    amplitudes = _linear_upsample(jnp.asarray(harmonic_tracks[None], dtype=jnp.float32), n_samples)
    frequencies = _linear_upsample(frequencies, n_samples)
    phase = jnp.cumsum(
        jnp.concatenate([jnp.zeros_like(frequencies[:, :, :1]), frequencies], axis=-1),
        axis=-1,
    )[:, :, :-1]
    return np.asarray(jnp.sum(jnp.sin(phase) * amplitudes, axis=1)[0])


def _harmonic_wavetable_tracks(
    f0_hz: np.ndarray,
    global_amp_raw: np.ndarray,
    harmonic_amp_raw: np.ndarray,
    sample_rate: int,
    harmonic_log_gain: np.ndarray,
    global_log_gain: float,
    reference_audio_samples: int,
    despike: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    f0_track = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    global_raw = np.asarray(global_amp_raw, dtype=np.float64).reshape(-1)
    harmonic_raw = np.asarray(harmonic_amp_raw, dtype=np.float64)
    if harmonic_raw.ndim == 3 and harmonic_raw.shape[0] == 1:
        harmonic_raw = harmonic_raw[0]
    if harmonic_raw.ndim != 2:
        raise ValueError("harmonic_amp_raw must have shape (harmonics, frames)")
    if not (f0_track.size == global_raw.size == harmonic_raw.shape[1]):
        raise ValueError("The wavetable parameter tracks must have matching lengths")

    duration = reference_audio_samples / sample_rate
    frame_times = np.linspace(0.0, duration, num=f0_track.size)
    harmonic_indices = np.arange(1, harmonic_raw.shape[0] + 1, dtype=np.float64)
    frequencies = harmonic_indices[:, None] * f0_track[None, :]
    harmonic_amps = 2.0 * (
        1.0 / (1.0 + np.exp(-harmonic_raw))
    ) ** math.log(10.0) + 1e-7
    global_amp = 2.0 * (
        1.0 / (1.0 + np.exp(-global_raw))
    ) ** math.log(10.0) + 1e-7
    harmonic_amps *= frequencies < sample_rate / 2.0
    harmonic_sums = np.sum(harmonic_amps, axis=0, keepdims=True)
    harmonic_amps = harmonic_amps / np.maximum(harmonic_sums, 1e-12)
    harmonic_amps *= global_amp[None, :]
    harmonic_amps *= np.exp(np.asarray(harmonic_log_gain, dtype=np.float64))[:, None]
    harmonic_amps *= np.exp(float(global_log_gain))
    if despike:
        frame_interval = duration / max(f0_track.size - 1, 1)
        harmonic_amps = _despike_harmonic_tracks(
            harmonic_amps,
            onset_frames=int(math.ceil(ONSET_PROTECT_SECONDS / frame_interval)),
        )
    if not np.isfinite(harmonic_amps).all():
        raise ValueError("The generated wavetable contains non-finite values")
    return frame_times, harmonic_amps, float(np.mean(f0_track))


def _rms_envelope(audio: np.ndarray, sample_rate: int, n_frames: int) -> np.ndarray:
    """RMS of a 25 ms window centred on each of n_frames evenly spaced instants."""
    samples = np.asarray(audio, dtype=np.float64).reshape(-1)
    cumulative = np.concatenate(([0.0], np.cumsum(samples**2)))
    centres = np.linspace(0, samples.size, n_frames)
    half = max(1, int(0.0125 * sample_rate))
    start = np.clip(np.round(centres).astype(int) - half, 0, samples.size)
    end = np.clip(np.round(centres).astype(int) + half, 0, samples.size)
    counts = np.maximum(end - start, 1)
    return np.sqrt(np.maximum(cumulative[end] - cumulative[start], 0.0) / counts)


def _estimate_volume_adsr(
    global_amp_raw: np.ndarray,
    sample_rate: int,
    reference_audio_samples: int,
    reference_audio: np.ndarray | None = None,
) -> dict[str, float]:
    """Fit linear attack, decay, and sustain stages to the loudness track.

    The track is the RMS of reference_audio when given, else the global amplitude.
    """
    raw_track = np.asarray(global_amp_raw, dtype=np.float64).reshape(-1)
    if raw_track.size < 3 or sample_rate <= 0 or reference_audio_samples <= 0:
        raise ValueError("The amplitude track is too short to estimate ADS")
    if not np.isfinite(raw_track).all():
        raise ValueError("The amplitude track contains non-finite values")

    global_amp = 2.0 * np.exp(-np.logaddexp(0.0, -raw_track)) ** math.log(10.0)
    if reference_audio is not None:
        global_amp = _rms_envelope(reference_audio, sample_rate, raw_track.size)
    frame_times = np.linspace(
        0.0,
        reference_audio_samples / sample_rate,
        num=raw_track.size,
    )
    global_amp = global_amp[:-1]
    frame_times = frame_times[:-1]
    if global_amp.size < 2:
        raise ValueError("The amplitude track has no usable frames")

    padded = np.pad(global_amp, (1, 1), mode="edge")
    smoothed = np.convolve(padded, np.ones(3) / 3.0, mode="valid")
    # RMS starts at the true level; only the legacy amplitude track is offset-corrected.
    baseline = 0.0 if reference_audio is not None else smoothed[0]
    envelope = np.maximum(smoothed - baseline, 0.0)
    if not np.isfinite(envelope).all():
        raise ValueError("The amplitude track does not contain a usable envelope")
    if float(np.max(envelope)) <= 1e-8:
        return {
            "attack_seconds": 0.005,
            "decay_seconds": 0.005,
            "sustain_level": 1.0,
        }

    frame_interval = float(np.median(np.diff(frame_times)))
    duration = float(frame_times[-1])
    candidate_step = max(frame_interval, 0.005)
    minimum_duration = 0.005
    max_attack = min(2.0, duration - minimum_duration)
    if max_attack < minimum_duration:
        raise ValueError("The recording is too short to estimate ADS")
    duration_candidates = np.unique(
        np.concatenate(
            (
                np.asarray([minimum_duration]),
                np.arange(
                    candidate_step,
                    max_attack + candidate_step * 0.5,
                    candidate_step,
                ),
            )
        )
    )

    best_loss = np.inf
    best_values: tuple[float, float, float] | None = None
    for attack in duration_candidates:
        max_decay = min(2.0, duration - attack)
        if max_decay < minimum_duration:
            continue
        decay_candidates = np.unique(
            np.concatenate(
                (
                    np.asarray([minimum_duration]),
                    np.arange(
                        candidate_step,
                        max_decay + candidate_step * 0.5,
                        candidate_step,
                    ),
                )
            )
        )
        attack_mask = frame_times < attack
        for decay in decay_candidates:
            attack_end = attack + decay
            attack_part = np.zeros_like(frame_times)
            decay_part = np.zeros_like(frame_times)
            attack_part[attack_mask] = frame_times[attack_mask] / attack
            decay_mask = (frame_times >= attack) & (frame_times < attack_end)
            decay_fraction = (frame_times[decay_mask] - attack) / decay
            attack_part[decay_mask] = 1.0 - decay_fraction
            decay_part[decay_mask] = decay_fraction
            decay_part[frame_times >= attack_end] = 1.0

            xx = float(np.dot(attack_part, attack_part))
            xz = float(np.dot(attack_part, decay_part))
            zz = float(np.dot(decay_part, decay_part))
            xy = float(np.dot(attack_part, envelope))
            zy = float(np.dot(decay_part, envelope))
            determinant = xx * zz - xz * xz
            candidates: list[tuple[float, float]] = []
            if determinant > 1e-12:
                peak_level = (xy * zz - zy * xz) / determinant
                sustain_level = (zy * xx - xy * xz) / determinant
                if peak_level > 0 and 0 <= sustain_level <= peak_level:
                    candidates.append((peak_level, sustain_level))

            if xx > 1e-12:
                candidates.append((max(0.0, xy / xx), 0.0))
            full_shape = attack_part + decay_part
            full_shape_energy = float(np.dot(full_shape, full_shape))
            if full_shape_energy > 1e-12:
                peak_level = max(
                    0.0,
                    float(np.dot(full_shape, envelope)) / full_shape_energy,
                )
                candidates.append((peak_level, peak_level))

            for peak_level, sustain_level in candidates:
                if peak_level <= 0:
                    continue
                prediction = (
                    attack_part * peak_level + decay_part * sustain_level
                )
                loss = float(np.mean(np.square(envelope - prediction)))
                if loss < best_loss:
                    best_loss = loss
                    best_values = (
                        float(attack),
                        float(decay),
                        float(sustain_level / peak_level),
                    )

    if best_values is None:
        return {
            "attack_seconds": 0.005,
            "decay_seconds": 0.005,
            "sustain_level": 1.0,
        }
    attack, decay, sustain = best_values
    return {
        "attack_seconds": attack,
        "decay_seconds": decay,
        "sustain_level": sustain,
    }


def _estimate_playback_settings(
    global_amp_raw: np.ndarray,
    sample_rate: int,
    reference_audio_samples: int,
    volume_adsr: dict[str, float],
) -> PlaybackSettings:
    raw_track = np.asarray(global_amp_raw, dtype=np.float64).reshape(-1)
    if raw_track.size < 3 or sample_rate <= 0 or reference_audio_samples <= 0:
        raise ValueError("The amplitude track is too short to estimate playback mode")
    if not np.isfinite(raw_track).all():
        raise ValueError("The amplitude track contains non-finite values")

    amplitude = 2.0 * np.exp(-np.logaddexp(0.0, -raw_track)) ** math.log(10.0)
    frame_times = np.linspace(
        0.0,
        reference_audio_samples / sample_rate,
        num=amplitude.size,
    )
    frame_interval = float(np.median(np.diff(frame_times)))
    smoothing_frames = max(3, int(math.ceil(0.05 / frame_interval)))
    if smoothing_frames % 2 == 0:
        smoothing_frames += 1
    padded = np.pad(
        amplitude,
        (smoothing_frames // 2, smoothing_frames // 2),
        mode="edge",
    )
    smoothed = np.convolve(
        padded,
        np.ones(smoothing_frames) / smoothing_frames,
        mode="valid",
    )
    peak = float(np.max(smoothed))
    tail_frames = max(3, int(math.ceil(smoothed.size * 0.15)))
    tail_level = float(np.median(smoothed[-tail_frames:]))
    loop_start = volume_adsr["attack_seconds"] + volume_adsr["decay_seconds"]
    duration = float(frame_times[-1])

    threshold = peak * 0.01
    required_below_frames = max(2, int(math.ceil(0.05 / frame_interval)) + 1)
    peak_index = int(np.argmax(smoothed))
    threshold_index: int | None = None
    for index in range(peak_index, smoothed.size - required_below_frames + 1):
        if np.all(smoothed[index:index + required_below_frames] <= threshold):
            threshold_index = index
            break

    tail_half = max(1, tail_frames // 2)
    tail_start_level = float(np.median(smoothed[-tail_frames:-tail_half]))
    tail_end_level = float(np.median(smoothed[-tail_half:]))
    tail_is_falling = tail_end_level <= tail_start_level * 0.75
    is_percussive = (
        peak > 1e-8
        and tail_level / peak <= 0.2
        and (tail_is_falling or threshold_index is not None)
    )
    if not is_percussive:
        return {
            "mode": "pingpong",
            "loop_start_time_seconds": loop_start,
            "loop_end_time_seconds": duration,
            "end_time_seconds": duration,
            "one_shot_amplitude_scale": None,
        }

    end_time = max(
        loop_start,
        float(frame_times[threshold_index]) if threshold_index is not None else duration,
    )

    return {
        "mode": "one_shot",
        "loop_start_time_seconds": None,
        "loop_end_time_seconds": end_time,
        "end_time_seconds": end_time,
        "one_shot_amplitude_scale": None,
    }


def _find_low_variation_loop_region(
    frame_times: np.ndarray,
    frame_profiles: np.ndarray,
    minimum_start_time: float,
) -> tuple[float, float] | None:
    times = np.asarray(frame_times, dtype=np.float64).reshape(-1)
    profiles = np.asarray(frame_profiles, dtype=np.float64)
    if profiles.ndim != 2 or profiles.shape[0] != times.size or times.size < 2:
        raise ValueError("Frame times and harmonic profiles must have matching lengths")

    earliest_start = max(float(times[0]), minimum_start_time)
    if earliest_start >= times[-1]:
        return None
    available_duration = float(times[-1] - earliest_start)
    if available_duration < 0.5:
        return earliest_start, float(times[-1])

    final_start_time = float(times[-1] - 0.5)
    starts = np.unique(np.concatenate((
        [earliest_start, final_start_time],
        times[(times >= earliest_start) & (times <= final_start_time)],
    )))

    best_score = math.inf
    best_region: tuple[float, float] | None = None
    for candidate_start in starts:
        candidate_end = min(float(candidate_start + 0.5), float(times[-1]))
        window_times = np.concatenate((
            [candidate_start],
            times[(times > candidate_start) & (times < candidate_end)],
            [candidate_end],
        ))
        window_profiles = np.stack(
            [np.interp(window_times, times, track) for track in profiles.T],
            axis=1,
        )
        score = float(np.sum(np.abs(np.diff(window_profiles, axis=0))))
        if score <= best_score:
            best_score = score
            best_region = (
                float(candidate_start),
                candidate_end,
            )
    return best_region


def _write_wavetable_frames(
    output_path: Path,
    f0_hz: np.ndarray,
    global_amp_raw: np.ndarray,
    harmonic_amp_raw: np.ndarray,
    sample_rate: int,
    harmonic_log_gain: np.ndarray,
    global_log_gain: float,
    reference_audio_samples: int,
    volume_adsr: dict[str, float],
    frame_interval_seconds: float = 0.05,
    end_seconds: float | None = None,
    losses: dict[str, float] | None = None,
    fit_target: str | None = None,
    despike: bool = True,
    noise_magnitudes: np.ndarray | None = None,
    reverb_ir: np.ndarray | None = None,
) -> None:
    if frame_interval_seconds <= 0:
        raise ValueError("frame_interval_seconds must be positive")

    source_times, harmonic_tracks, source_f0_hz = _harmonic_wavetable_tracks(
        f0_hz,
        global_amp_raw,
        harmonic_amp_raw,
        sample_rate,
        harmonic_log_gain,
        global_log_gain,
        reference_audio_samples,
        despike,
    )
    duration = reference_audio_samples / sample_rate
    frame_end = duration if end_seconds is None else min(end_seconds, duration)
    if frame_end <= 0:
        raise ValueError("The wavetable frame window must have positive duration")
    frame_times = np.arange(0.0, frame_end, frame_interval_seconds)
    if frame_times.size == 0 or frame_times[-1] < frame_end:
        frame_times = np.append(frame_times, frame_end)
    sampled_tracks = np.stack(
        [
            np.interp(frame_times, source_times, harmonic_track)
            for harmonic_track in harmonic_tracks
        ],
        axis=1,
    )
    frame_sums = np.sum(sampled_tracks, axis=1, keepdims=True)
    if np.any(frame_sums <= 0) or not np.isfinite(frame_sums).all():
        raise ValueError("A wavetable frame does not contain usable harmonics")
    frame_profiles = sampled_tracks / frame_sums
    active_harmonics = np.flatnonzero(np.any(frame_profiles > 0, axis=0))
    if active_harmonics.size == 0:
        raise ValueError("The generated wavetable contains no active harmonics")
    frame_profiles = frame_profiles[:, : int(active_harmonics[-1]) + 1]
    playback = _estimate_playback_settings(
        global_amp_raw,
        sample_rate,
        reference_audio_samples,
        volume_adsr,
    )
    if playback["mode"] == "pingpong":
        stable_region = _find_low_variation_loop_region(
            frame_times,
            frame_profiles,
            volume_adsr["attack_seconds"],
        )
        if stable_region is None:
            stable_region = (float(frame_times[-2]), float(frame_times[-1]))
            print("Warning: no frames after attack; looping the final frame interval.")
        elif stable_region[1] - stable_region[0] < 0.5 - 1e-9:
            print("Warning: less than 0.5 seconds available after attack; using the remaining interval.")
        playback["loop_start_time_seconds"] = stable_region[0]
        playback["loop_end_time_seconds"] = stable_region[1]
        playback["end_time_seconds"] = stable_region[1]
    else:
        playback["end_time_seconds"] = min(
            playback["end_time_seconds"],
            frame_end,
        )
        playback["loop_end_time_seconds"] = playback["end_time_seconds"]
        source_amplitude = np.sum(harmonic_tracks, axis=0)
        amplitude_peak = float(np.max(source_amplitude))
        if amplitude_peak <= 0 or not np.isfinite(amplitude_peak):
            raise ValueError("The source amplitude envelope is not usable")
        playback["one_shot_amplitude_scale"] = np.clip(
            np.interp(frame_times, source_times, source_amplitude) / amplitude_peak,
            0.0,
            1.0,
        ).tolist()
    if frame_end < duration:
        f0_track = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
        source_f0_hz = float(
            np.mean(f0_track[source_times <= frame_end])
        )

    payload = {
        "format": "synthax-wavetable-frames-v1",
        "sample_rate": int(sample_rate),
        "source_duration_seconds": duration,
        "frame_window_seconds": [0.0, frame_end],
        "frame_interval_seconds": frame_interval_seconds,
        "source_f0_hz": source_f0_hz,
        "frame_times_seconds": frame_times.tolist(),
        "frames": frame_profiles.tolist(),
        "volume_adsr": volume_adsr,
        "playback": playback,
    }
    if losses is not None:
        payload["losses"] = losses
    if noise_magnitudes is not None:
        noise_tracks = np.asarray(noise_magnitudes, dtype=np.float64)
        if noise_tracks.ndim != 2 or noise_tracks.shape[1] != source_times.size:
            raise ValueError("noise_magnitudes must have shape (bands, frames)")
        sampled_noise = np.stack(
            [np.interp(frame_times, source_times, band) for band in noise_tracks],
            axis=1,
        )
        payload["noise"] = {
            "band_edges_hz": _noise_band_edges(
                sample_rate, noise_tracks.shape[0]
            ).tolist(),
            "frames": (sampled_noise / frame_sums).tolist(),
        }
    if reverb_ir is not None:
        ir = np.asarray(reverb_ir, dtype=np.float32)
        if ir.ndim != 1 or ir.size < 2 or not np.isfinite(ir).all():
            raise ValueError("reverb_ir must be a finite one-dimensional impulse response")
        payload["reverb"] = {"sample_rate": sample_rate, "impulse_response": ir.tolist()}
    if fit_target is not None:
        payload["fit_target"] = fit_target
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wavetable frames JSON ({len(frame_times)} frames, "
        f"{frame_interval_seconds:.3f}s interval): {output_path}"
    )


def fit(
    export_path: Path,
    output_path: Path,
    steps: int = 1000,
    learning_rate: float = 0.05,
    fit_target: str = "harmonic_reconstruction",
    despike: bool = False,
    noise: bool = True,
    reverb: bool = False,
) -> tuple[float, float]:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if fit_target not in ("source_audio", "harmonic_reconstruction"):
        raise ValueError("fit_target must be source_audio or harmonic_reconstruction")

    loss_summary = _load_analysis_losses(export_path)
    (
        f0_hz,
        global_amp,
        harmonic_amplitudes,
        reference_audio,
        sample_rate_value,
        _f0_times,
        _f0_confidence,
    ) = _load_export(export_path)
    sample_rate = int(sample_rate_value)
    target = jnp.asarray(reference_audio[0])
    f0_jax = jnp.asarray(f0_hz)
    global_amp_jax = jnp.asarray(global_amp)
    harmonic_amplitudes_jax = jnp.asarray(harmonic_amplitudes)
    n_samples = reference_audio.shape[1]

    config = SynthConfig(
        batch_size=1,
        sample_rate=sample_rate,
        buffer_size_seconds=n_samples / sample_rate,
    )
    synth = HarmonicFitSynth(config=config)
    rng = jax.random.PRNGKey(0)
    variables = synth.init(
        rng,
        f0_jax,
        global_amp_jax,
        harmonic_amplitudes_jax,
        n_samples,
    )
    params = {
        "synth": variables["params"],
        "global_amp": global_amp_jax,
        "harmonic_amplitudes": harmonic_amplitudes_jax,
    }
    resolutions = (2048, 1024, 512, 256, 128, 64)
    target_magnitudes = _magnitude_spectrograms(target, resolutions)
    if noise:
        params["noise_raw"] = jnp.full(
            (NOISE_BANDS, global_amp_jax.shape[-1]), NOISE_INITIAL_RAW, jnp.float32
        )
    noise_source = jax.random.uniform(
        jax.random.PRNGKey(1), (n_samples,), minval=-1.0, maxval=1.0
    )
    if reverb:
        params["reverb_gain_raw"] = jnp.asarray(-3.5, dtype=jnp.float32)
        params["reverb_decay_raw"] = jnp.asarray(2.0, dtype=jnp.float32)
        reverb_noise = jax.random.uniform(
            jax.random.PRNGKey(2),
            (max(2, int(sample_rate * REVERB_LENGTH_SECONDS)),),
            minval=-1.0, maxval=1.0,
        )

    def apply_reverb(audio: jax.Array, current_params: dict) -> jax.Array:
        if not reverb:
            return audio
        ir = _exp_decay_ir(
            current_params["reverb_gain_raw"], current_params["reverb_decay_raw"], reverb_noise
        )
        return _apply_reverb(audio, ir)

    def noise_audio(current_params: dict) -> jax.Array | float:
        if "noise_raw" not in current_params:
            return 0.0
        return _filtered_noise(
            current_params["noise_raw"], noise_source, sample_rate, n_samples
        )

    optimizer = optax.adam(learning_rate)
    optimizer_state = optimizer.init(params)

    def loss_function(current_params: dict) -> jax.Array:
        audio = synth.apply(
            {"params": current_params["synth"]},
            f0_jax,
            current_params["global_amp"],
            current_params["harmonic_amplitudes"],
            n_samples,
        )[0] + noise_audio(current_params)
        magnitudes = _magnitude_spectrograms(apply_reverb(audio, current_params), resolutions)
        return _spectral_loss(magnitudes, target_magnitudes)

    def objective(current_params: dict) -> tuple[jax.Array, jax.Array]:
        spectral_loss = loss_function(current_params)
        frequencies = (
            f0_jax[:, None, :] * (2.0 * jnp.pi / sample_rate)
            * jnp.arange(1, harmonic_amplitudes_jax.shape[1] + 1)[None, :, None]
        )
        harmonic_amps = _harmonic_amplitudes(
            frequencies,
            current_params["global_amp"],
            current_params["harmonic_amplitudes"],
            current_params["synth"]["harmonic_log_gain"],
            current_params["synth"]["global_log_gain"],
        )
        penalty = HARMONIC_SMOOTHNESS_WEIGHT * _temporal_smoothness_loss(
            harmonic_amps, n_samples / sample_rate, HARMONIC_ONSET_PROTECT_SECONDS
        )
        if "noise_raw" in current_params:
            penalty += NOISE_SMOOTHNESS_WEIGHT * _noise_smoothness_loss(
                current_params["noise_raw"], n_samples / sample_rate
            )
        return spectral_loss + penalty, spectral_loss

    @jax.jit
    def train_step(current_params: dict, current_state: optax.OptState):
        (loss, spectral_loss), gradients = jax.value_and_grad(
            objective, has_aux=True
        )(current_params)
        updates, next_state = optimizer.update(gradients, current_state)
        next_params = optax.apply_updates(current_params, updates)
        return next_params, next_state, loss, spectral_loss

    initial_objective, initial_spectral_loss = objective(params)
    initial_loss = float(initial_spectral_loss)
    losses = [initial_loss]
    best_loss = float(initial_objective)
    if not math.isfinite(best_loss):
        raise ValueError("Initial SynthAX objective is non-finite")
    best_params = params
    for step in range(steps):
        previous_params = params
        params, optimizer_state, loss, spectral_loss = train_step(params, optimizer_state)
        observed_loss = float(loss)
        observed_spectral_loss = float(spectral_loss)
        if not math.isfinite(observed_loss) or not math.isfinite(observed_spectral_loss):
            raise ValueError(f"SynthAX loss became non-finite at step {step + 1}")
        losses.append(observed_spectral_loss)
        if observed_loss < best_loss:
            best_loss = observed_loss
            best_params = previous_params
        if (step + 1) % max(1, steps // 50) == 0:
            print(f"SynthAX step {step + 1}/{steps}: loss={observed_spectral_loss:.6f}", flush=True)

    final_candidate_loss = float(objective(params)[0])
    if not math.isfinite(final_candidate_loss):
        raise ValueError("Final SynthAX objective is non-finite")
    if final_candidate_loss < best_loss:
        best_params = params
    params = best_params
    final_loss = float(loss_function(params))
    if not all(math.isfinite(value) and value >= 0 for value in (initial_loss, final_loss)):
        raise ValueError("SynthAX loss values must be finite and non-negative")
    if despike:
        _, delivered_tracks, _ = _harmonic_wavetable_tracks(
            f0_hz,
            np.asarray(params["global_amp"]),
            np.asarray(params["harmonic_amplitudes"]),
            sample_rate,
            np.asarray(params["synth"]["harmonic_log_gain"]),
            float(np.asarray(params["synth"]["global_log_gain"])),
            n_samples,
        )
        dry_prediction = _render_harmonic_tracks(
            f0_hz, delivered_tracks, sample_rate, n_samples
        ) + np.asarray(noise_audio(params))
        prediction = np.asarray(apply_reverb(jnp.asarray(dry_prediction), params))
        final_loss = float(
            _spectral_loss(
                _magnitude_spectrograms(jnp.asarray(prediction), resolutions),
                target_magnitudes,
            )
        )
        if not math.isfinite(final_loss) or final_loss < 0:
            raise ValueError("SynthAX loss values must be finite and non-negative")
    loss_summary.update(synthax_initial=initial_loss, synthax_final=final_loss)
    losses.append(final_loss)
    if not despike:
        prediction = np.asarray(apply_reverb(
            synth.apply(
                {"params": params["synth"]},
                f0_jax,
                params["global_amp"],
                params["harmonic_amplitudes"],
                n_samples,
            )[0]
            + noise_audio(params), params
        ))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), prediction, sample_rate, subtype="FLOAT")
    comparison_path = output_path.with_name(
        f"{output_path.stem}_comparison.png"
    )
    parameter_path = output_path.with_name(f"{output_path.stem}_parameters.npz")
    _write_comparison(
        comparison_path,
        reference_audio[0],
        prediction,
        sample_rate,
        losses,
        "Source audio" if fit_target == "source_audio" else "Harmonic reconstruction",
    )
    np.savez_compressed(
        parameter_path,
        harmonic_log_gain=np.asarray(params["synth"]["harmonic_log_gain"]),
        global_log_gain=np.asarray(params["synth"]["global_log_gain"]),
        global_amp=np.asarray(params["global_amp"]),
        harmonic_amplitudes=np.asarray(params["harmonic_amplitudes"]),
        f0_hz=f0_hz,
        sample_rate=sample_rate,
        **(
            {"noise_raw": np.asarray(params["noise_raw"])}
            if "noise_raw" in params
            else {}
        ),
        **(
            {"reverb_gain_raw": np.asarray(params["reverb_gain_raw"]),
             "reverb_decay_raw": np.asarray(params["reverb_decay_raw"])}
            if reverb else {}
        ),
    )
    global_amp = np.asarray(params["global_amp"])
    noise_tracks = (
        _noise_magnitude_tracks(params["noise_raw"]) if "noise_raw" in params else None
    )
    reverb_ir = (
        np.asarray(_exp_decay_ir(params["reverb_gain_raw"], params["reverb_decay_raw"], reverb_noise))
        if reverb else None
    )
    harmonic_amplitudes = np.asarray(params["harmonic_amplitudes"])
    volume_adsr = _estimate_volume_adsr(
        global_amp,
        sample_rate,
        n_samples,
        reference_audio[0],
    )
    for interval, label in ((0.05, "0.05"), (0.01, "0.01")):
        _write_wavetable_frames(
            output_path.with_name(f"{output_path.stem}_wavetable_frames_{label}s.json"),
            f0_hz,
            global_amp,
            harmonic_amplitudes,
            sample_rate,
            np.asarray(params["synth"]["harmonic_log_gain"]),
            float(np.asarray(params["synth"]["global_log_gain"])),
            n_samples,
            volume_adsr,
            frame_interval_seconds=interval,
            losses=loss_summary,
            fit_target=fit_target,
            despike=despike,
            noise_magnitudes=noise_tracks,
            reverb_ir=reverb_ir,
        )
    print(f"Initial spectral loss: {initial_loss:.6f}")
    print(f"Final spectral loss:   {final_loss:.6f}")
    print(f"SynthAX WAV:           {output_path}")
    print(f"Comparison plot:       {comparison_path}")
    print(f"Fitted parameters:     {parameter_path}")
    print(
        "Estimated volume ADS: "
        f"attack={volume_adsr['attack_seconds']:.3f}s, "
        f"decay={volume_adsr['decay_seconds']:.3f}s, "
        f"sustain={volume_adsr['sustain_level']:.3f}"
    )
    return initial_loss, final_loss


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fit a recording directly with a differentiable SynthAX harmonic renderer."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input recording (WAV, FLAC, or another soundfile-supported format)",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        type=Path,
        default=Path("synthax_output"),
        help="Directory for generated audio, plots, and parameters",
    )
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--harmonics", type=int, default=80)
    parser.add_argument("--frame-ms", type=float, default=10.0)
    parser.add_argument("--synthax-steps", type=int, default=250)
    parser.add_argument("--synthax-learning-rate", type=float, default=0.05)
    parser.add_argument(
        "--despike",
        action="store_true",
        help="Smooth isolated harmonic spikes (off by default)",
    )
    parser.add_argument(
        "--no-noise",
        action="store_true",
        help="Do not fit the filtered-noise component",
    )
    reverb_options = parser.add_mutually_exclusive_group()
    reverb_options.add_argument(
        "--reverb", dest="reverb", action="store_true",
        help="Fit an exponential-decay reverb (off by default)",
    )
    reverb_options.add_argument(
        "--no-reverb", dest="reverb", action="store_false",
        help="Do not fit exponential-decay reverb (default)",
    )
    parser.set_defaults(reverb=False)
    parser.add_argument(
        "--fixed-pitch", action="store_true",
        help="Fix the pitch to the most stable detected pitch",
    )
    args = parser.parse_args()
    analysis_path = _prepare_source(
        args.input,
        args.output_dir,
        args.duration,
        args.harmonics,
        args.frame_ms,
        fixed_pitch=args.fixed_pitch,
    )
    fit(
        analysis_path,
        args.output_dir / "synthax_harmonic_fit.wav",
        args.synthax_steps,
        args.synthax_learning_rate,
        fit_target="source_audio",
        despike=args.despike,
        noise=not args.no_noise,
        reverb=args.reverb,
    )


if __name__ == "__main__":
    main()
