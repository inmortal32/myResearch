"use strict";

class SynthAXWavetableVoice extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [{
      name: "frequency",
      defaultValue: 440,
      minValue: 20,
      maxValue: 20000,
      automationRate: "a-rate",
    }, {
      name: "lfoRateHz",
      defaultValue: 5,
      minValue: 0,
      maxValue: 20,
      automationRate: "a-rate",
    }, {
      name: "lfoDepthCents",
      defaultValue: 0,
      minValue: 0,
      maxValue: 1200,
      automationRate: "a-rate",
    }, {
      name: "noiseGain",
      defaultValue: 1,
      minValue: 0,
      maxValue: 4,
      automationRate: "k-rate",
    }, {
      name: "brightness",
      defaultValue: 0,
      minValue: -5,
      maxValue: 5,
      automationRate: "k-rate",
    }, {
      name: "thickness",
      defaultValue: 0,
      minValue: -5,
      maxValue: 5,
      automationRate: "k-rate",
    }];
  }

  constructor(options) {
    super();
    const processorOptions = options.processorOptions;
    this.initNoise(processorOptions);
    this.frameTimes = Float32Array.from(processorOptions.frameTimes);
    this.frames = processorOptions.frames.map((frame) => Float32Array.from(frame));
    this.harmonicWeights = new Float32Array(this.frames[0].length);
    this.harmonicAmplitudes = new Float64Array(this.frames[0].length);
    this.sustainStartTime = processorOptions.sustainStartTime;
    this.loopStartTime = Number.isFinite(processorOptions.loopStartTime)
      ? processorOptions.loopStartTime
      : this.sustainStartTime;
    this.loopEndTime = processorOptions.loopEndTime;
    this.loopMode = processorOptions.loopMode === "one_shot"
      ? "one_shot"
      : "pingpong";
    this.oneShotEndTime = Math.max(
      this.sustainStartTime,
      Number.isFinite(processorOptions.oneShotEndTime)
        ? processorOptions.oneShotEndTime
        : this.frameTimes[this.frameTimes.length - 1],
    );
    this.oneShotAmplitudeScale = Array.isArray(processorOptions.oneShotAmplitudeScale)
      ? Float32Array.from(processorOptions.oneShotAmplitudeScale)
      : new Float32Array();
    const referencePosition = this.framePositionAt(this.sustainStartTime);
    this.oneShotReferenceAmplitude = this.oneShotAmplitudeScale.length === this.frames.length
      ? this.oneShotAmplitudeScale[referencePosition.index]
        + (
          this.oneShotAmplitudeScale[referencePosition.nextIndex]
          - this.oneShotAmplitudeScale[referencePosition.index]
        ) * referencePosition.mix
      : 1;
    this.phase = 0;
    this.lfoPhase = processorOptions.lfoPhaseRadians || 0;
    this.sampleCount = 0;
    this.disposed = false;
    this.port.onmessage = (event) => {
      if (!event.data) return;
      if (event.data.type === "dispose") this.disposed = true;
    };
  }

  initNoise(processorOptions) {
    const frames = processorOptions.noiseFrames;
    const edges = processorOptions.noiseEdges;
    this.noiseFrames = Array.isArray(frames) && Array.isArray(edges)
      ? frames.map((frame) => Float32Array.from(frame))
      : null;
    if (!this.noiseFrames) return;
    const size = 512;
    this.noiseSize = size;
    this.noiseHop = size / 2;
    this.noiseWindow = new Float32Array(size);
    this.noiseCos = new Float32Array(size / 2);
    this.noiseSin = new Float32Array(size / 2);
    for (let index = 0; index < size; index += 1) {
      this.noiseWindow[index] = Math.sqrt(0.5 - 0.5 * Math.cos(2 * Math.PI * index / size));
    }
    for (let index = 0; index < size / 2; index += 1) {
      this.noiseCos[index] = Math.cos(2 * Math.PI * index / size);
      this.noiseSin[index] = -Math.sin(2 * Math.PI * index / size);
    }
    this.noiseBinBand = new Int32Array(size / 2 + 1);
    for (let bin = 0; bin <= size / 2; bin += 1) {
      const frequency = bin * sampleRate / size;
      let band = 0;
      while (band + 1 < edges.length - 1 && frequency >= edges[band + 1]) band += 1;
      this.noiseBinBand[bin] = band;
    }
    this.noiseReal = new Float32Array(size);
    this.noiseImag = new Float32Array(size);
    this.noiseAccumulator = new Float32Array(size);
    this.noiseHopPosition = this.noiseHop;
  }

  // In-place radix-2 FFT of noiseReal/noiseImag.
  noiseFft() {
    const size = this.noiseSize;
    const real = this.noiseReal;
    const imag = this.noiseImag;
    for (let index = 1, other = 0; index < size; index += 1) {
      let bit = size >> 1;
      for (; other & bit; bit >>= 1) other ^= bit;
      other ^= bit;
      if (index < other) {
        const tempReal = real[index];
        real[index] = real[other];
        real[other] = tempReal;
        const tempImag = imag[index];
        imag[index] = imag[other];
        imag[other] = tempImag;
      }
    }
    for (let length = 2; length <= size; length <<= 1) {
      const half = length >> 1;
      const step = size / length;
      for (let start = 0; start < size; start += length) {
        for (let offset = 0; offset < half; offset += 1) {
          const cosine = this.noiseCos[offset * step];
          const sine = this.noiseSin[offset * step];
          const upper = start + offset;
          const lower = upper + half;
          const productReal = real[lower] * cosine - imag[lower] * sine;
          const productImag = real[lower] * sine + imag[lower] * cosine;
          real[lower] = real[upper] - productReal;
          imag[lower] = imag[upper] - productImag;
          real[upper] += productReal;
          imag[upper] += productImag;
        }
      }
    }
  }

  // Adds the next overlapped, band-filtered white-noise frame (same model as the fit).
  generateNoiseHop(framePosition) {
    const size = this.noiseSize;
    const hop = this.noiseHop;
    const accumulator = this.noiseAccumulator;
    accumulator.copyWithin(0, hop);
    accumulator.fill(0, size - hop);
    const frame = this.noiseFrames[framePosition.index];
    const nextFrame = this.noiseFrames[framePosition.nextIndex];
    const mix = framePosition.mix;
    for (let index = 0; index < size; index += 1) {
      this.noiseReal[index] = this.noiseWindow[index] * (Math.random() * 2 - 1);
      this.noiseImag[index] = 0;
    }
    this.noiseFft();
    for (let bin = 0; bin <= size / 2; bin += 1) {
      const band = this.noiseBinBand[bin];
      const magnitude = frame[band] + (nextFrame[band] - frame[band]) * mix;
      this.noiseReal[bin] *= magnitude;
      this.noiseImag[bin] *= -magnitude;
      if (bin > 0 && bin < size / 2) {
        this.noiseReal[size - bin] *= magnitude;
        this.noiseImag[size - bin] *= -magnitude;
      }
    }
    this.noiseFft();
    for (let index = 0; index < size; index += 1) {
      accumulator[index] += this.noiseReal[index] / size * this.noiseWindow[index];
    }
    this.noiseHopPosition = 0;
  }

  morphTimeAt(elapsed) {
    const lastFrameTime = this.frameTimes[this.frameTimes.length - 1];
    if (this.loopMode === "one_shot") {
      return Math.min(elapsed, lastFrameTime);
    }
    const loopStart = Math.min(this.loopStartTime, lastFrameTime);
    const loopEnd = Math.min(this.loopEndTime, lastFrameTime);
    const loopDuration = loopEnd - loopStart;
    if (loopDuration <= 0) {
      return Math.min(elapsed, lastFrameTime);
    }

    if (elapsed < loopEnd) {
      return Math.min(elapsed, lastFrameTime);
    }
    const cyclePosition = (elapsed - loopEnd) % (2 * loopDuration);
    return cyclePosition <= loopDuration
      ? loopEnd - cyclePosition
      : loopStart + cyclePosition - loopDuration;
  }

  framePositionAt(time) {
    const lastFrameIndex = this.frames.length - 1;
    if (lastFrameIndex === 0) {
      return { index: 0, nextIndex: 0, mix: 0 };
    }

    const boundedTime = Math.max(
      this.frameTimes[0],
      Math.min(time, this.frameTimes[lastFrameIndex]),
    );
    let low = 0;
    let high = lastFrameIndex - 1;
    while (low < high) {
      const middle = Math.ceil((low + high) / 2);
      if (this.frameTimes[middle] <= boundedTime) {
        low = middle;
      } else {
        high = middle - 1;
      }
    }

    const index = low;
    const nextIndex = index + 1;
    const currentTime = this.frameTimes[index];
    const nextTime = this.frameTimes[nextIndex];
    const mix = nextTime > currentTime
      ? Math.max(0, Math.min(1, (time - currentTime) / (nextTime - currentTime)))
      : 0;
    return { index, nextIndex, mix };
  }

  process(_inputs, outputs, parameters) {
    const output = outputs[0] && outputs[0][0];
    if (!output) return true;
    if (this.disposed) {
      output.fill(0);
      return false;
    }

    const frequencyValues = parameters.frequency;
    const lfoRateValues = parameters.lfoRateHz;
    const lfoDepthValues = parameters.lfoDepthCents;
    const noiseGain = parameters.noiseGain[0];
    const brightness = parameters.brightness[0];
    const thickness = parameters.thickness[0];
    const neutralTimbre = brightness === 0 && thickness === 0;
    if (!neutralTimbre) {
      for (let index = 0; index < this.harmonicWeights.length; index += 1) {
        const high = Math.min(1, Math.log2(index + 1) / 4);
        const low = 1 / (1 + (index / 3) ** 2);
        this.harmonicWeights[index] = 2 ** (brightness * high + thickness * low);
      }
    }
    for (let sampleIndex = 0; sampleIndex < output.length; sampleIndex += 1) {
      const elapsed = this.sampleCount / sampleRate;
      const framePosition = this.framePositionAt(this.morphTimeAt(elapsed));
      const frame = this.frames[framePosition.index];
      const nextFrame = this.frames[framePosition.nextIndex];
      const baseFrequency = frequencyValues.length > 1
        ? frequencyValues[sampleIndex]
        : frequencyValues[0];
      const lfoRate = lfoRateValues.length > 1
        ? lfoRateValues[sampleIndex]
        : lfoRateValues[0];
      const lfoDepth = lfoDepthValues.length > 1
        ? lfoDepthValues[sampleIndex]
        : lfoDepthValues[0];
      const frequency = Math.min(
        sampleRate / 2 - 1e-6,
        baseFrequency * 2 ** (
          lfoDepth * Math.sin(this.lfoPhase) / 1200
        ),
      );
      const harmonicLimit = Math.min(
        frame.length,
        Math.max(1, Math.floor((sampleRate / 2 - 1e-6) / frequency)),
      );
      const sine = Math.sin(this.phase);
      const cosine = Math.cos(this.phase);
      let harmonicSine = 0;
      let harmonicCosine = 1;
      let value = 0;

      const previousFrame = this.frames[Math.max(0, framePosition.index - 1)];
      const afterFrame = this.frames[
        Math.min(this.frames.length - 1, framePosition.nextIndex + 1)
      ];
      const mix = framePosition.mix;
      const mix2 = mix * mix;
      const mix3 = mix2 * mix;

      let originalSum = 0;
      let weightedSum = 0;
      for (let harmonicIndex = 0; harmonicIndex < harmonicLimit; harmonicIndex += 1) {
        // Catmull-Rom spline through neighbouring frames, clamped to stay non-negative.
        const p0 = previousFrame[harmonicIndex];
        const p1 = frame[harmonicIndex];
        const p2 = nextFrame[harmonicIndex];
        const p3 = afterFrame[harmonicIndex];
        const amplitude = Math.max(0, 0.5 * (
          2 * p1
          + (p2 - p0) * mix
          + (2 * p0 - 5 * p1 + 4 * p2 - p3) * mix2
          + (3 * p1 - p0 - 3 * p2 + p3) * mix3
        ));
        const weighted = neutralTimbre ? amplitude : amplitude * this.harmonicWeights[harmonicIndex];
        this.harmonicAmplitudes[harmonicIndex] = weighted;
        if (!neutralTimbre) {
          originalSum += amplitude;
          weightedSum += weighted;
        }
      }
      const gain = neutralTimbre || weightedSum === 0 ? 1 : originalSum / weightedSum;
      for (let harmonicIndex = 0; harmonicIndex < harmonicLimit; harmonicIndex += 1) {
        const nextSine = harmonicSine * cosine + harmonicCosine * sine;
        const nextCosine = harmonicCosine * cosine - harmonicSine * sine;
        value += gain * this.harmonicAmplitudes[harmonicIndex] * nextSine;
        harmonicSine = nextSine;
        harmonicCosine = nextCosine;
      }

      if (this.noiseFrames && noiseGain > 0) {
        if (this.noiseHopPosition >= this.noiseHop) {
          this.generateNoiseHop(framePosition);
        }
        value += noiseGain * this.noiseAccumulator[this.noiseHopPosition];
        this.noiseHopPosition += 1;
      }

      if (
        this.loopMode === "one_shot"
        && this.oneShotAmplitudeScale.length === this.frames.length
      ) {
        let amplitudeScale = 1;
        if (elapsed >= this.sustainStartTime) {
          const sourceAmplitude = this.oneShotAmplitudeScale[framePosition.index]
            + (
              this.oneShotAmplitudeScale[framePosition.nextIndex]
              - this.oneShotAmplitudeScale[framePosition.index]
            ) * framePosition.mix;
          amplitudeScale = Math.min(
            1,
            sourceAmplitude / Math.max(this.oneShotReferenceAmplitude, 1e-8),
          );
        }
        if (elapsed >= this.oneShotEndTime) {
          amplitudeScale *= Math.max(
            0,
            1 - (elapsed - this.oneShotEndTime) / 0.1,
          );
        }
        value *= amplitudeScale;
      }

      output[sampleIndex] = value;
      this.phase += (2 * Math.PI * frequency) / sampleRate;
      if (this.phase >= 2 * Math.PI) this.phase %= 2 * Math.PI;
      this.lfoPhase += (2 * Math.PI * lfoRate) / sampleRate;
      if (this.lfoPhase >= 2 * Math.PI) this.lfoPhase %= 2 * Math.PI;
      this.sampleCount += 1;
    }
    return true;
  }
}

registerProcessor("synthax-wavetable-voice", SynthAXWavetableVoice);
