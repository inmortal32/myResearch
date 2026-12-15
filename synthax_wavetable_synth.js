"use strict";

const $ = (id) => document.getElementById(id);
const keyBindings = ["a", "w", "s", "e", "d", "f", "t", "g", "y", "h", "u", "j", "k", "o", "l", "p", ";", ":", "[", "2", "3", "4", "5", "6"];
const blackNotes = new Set([1, 3, 6, 8, 10]);
const keyboardNoteCount = 24;
const minKeyboardBaseNote = 0;
const maxKeyboardBaseNote = 128 - keyboardNoteCount;
// 実験条件をそろえるため、共通の指示文（ベースプロンプト）は固定で編集不可。
// 生成時は従来どおり「参加者の言葉 + 空行 + この文」で送る。
const FIXED_BASE_PROMPT = "A single sustained note. A long continuous tone with a stable pitch. Solo instrument, isolated sound, consistent timbre throughout the recording. No musical accompaniment. Clean and clear sound.";
const legacyBasePromptStorageKey = "synthax-wavetable-base-prompt";
const experimentTokenStorageKey = "synthax-experiment-token";
const legacySaveTokenStorageKey = "synthax-save-token";

let wavetableData = null;
let wavetableJson = null;
let wavetableFileName = "wavetable.json";
let audioContext = null;
let workletModuleLoaded = false;
let loadedAnalysis = null;
let jobBusy = false;
let allSaveBusy = false;
let keyboardBaseNote = 48;
const currentVoices = new Map();
const activeVoices = new Set();
const activeKeys = new Map();
const heldNotes = new Set();
const computerKeyNotes = new Map();

function midiName(note) {
  const names = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
  return `${names[note % 12]}${Math.floor(note / 12) - 1}`;
}

function setStatus(message, isError = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", isError);
}

function updateOutputs() {
  const signed = (id) => {
    const value = Number($(id).value);
    return value > 0 ? `+${value.toFixed(1)}` : value.toFixed(1);
  };
  $("brightness-value").value = signed("brightness");
  $("thickness-value").value = signed("thickness");
  $("master-gain-value").value = `${Math.round(Number($("master-gain").value) * 100)}%`;
  $("noise-gain-value").value = Number($("noise-gain").value).toFixed(2);
  $("base-note-value").value = `${midiName(Number($("base-note").value))} (${ $("base-note").value })`;
  for (const id of ["attack", "decay", "release"]) {
    $(`${id}-value`).value = `${Number($(id).value).toFixed(3)} 秒`;
  }
  $("sustain-value").value = `${Math.round(Number($("sustain").value) * 100)}%`;
  $("pitch-lfo-rate-value").value = `1秒に${Number($("pitch-lfo-rate").value).toFixed(1)}回`;
  $("pitch-lfo-depth-value").value = Number($("pitch-lfo-depth").value).toFixed(0);
  const cutoff = Math.round(filterCutoffHz());
  $("filter-cutoff-value").value = `${cutoff} Hz`;
  $("filter-cutoff").setAttribute("aria-valuetext", `${cutoff} Hz`);
  $("filter-resonance-value").value = Number($("filter-resonance").value).toFixed(1);
}

function filterCutoffHz() {
  return 20 * 1000 ** (Number($("filter-cutoff").value) / 1000);
}

function readSynthSettings() {
  return {
    voice: {
      brightness: Number($("brightness").value),
      thickness: Number($("thickness").value),
      master_gain: Number($("master-gain").value),
      noise_gain: Number($("noise-gain").value),
      // リバーブは実験で使わないため常に0（UIも無い）。
      reverb_gain: 0,
      brightness_normalized: Number($("brightness").value) / 5,
      thickness_normalized: Number($("thickness").value) / 5,
      base_note: Number($("base-note").value),
    },
    volume_envelope: {
      attack: Number($("attack").value),
      decay: Number($("decay").value),
      sustain: Number($("sustain").value),
      release: Number($("release").value),
    },
    low_pass_filter: {
      enabled: $("filter-enabled").checked,
      cutoff_control: Number($("filter-cutoff").value),
      cutoff_hz: filterCutoffHz(),
      resonance: Number($("filter-resonance").value),
    },
    pitch_lfo: {
      enabled: $("pitch-lfo-enabled").checked,
      rate_hz: Number($("pitch-lfo-rate").value),
      depth_cents: Number($("pitch-lfo-depth").value),
    },
    render: {
      note_length_seconds: Math.max(0.1, Math.min(8, Number($("render-duration").value) || 1.5)),
    },
  };
}

function readVolumeAdsr(parsed) {
  if (!("volume_adsr" in parsed)) return null;
  const adsr = parsed.volume_adsr;
  if (!adsr || typeof adsr !== "object" || Array.isArray(adsr)) {
    throw new Error("volume_adsr はオブジェクトである必要があります。");
  }
  const result = {
    attack: adsr.attack_seconds,
    decay: adsr.decay_seconds,
    sustain: adsr.sustain_level,
  };
  if (
    !Number.isFinite(result.attack)
    || result.attack < 0.005
    || result.attack > 2
    || !Number.isFinite(result.decay)
    || result.decay < 0.005
    || result.decay > 2
    || !Number.isFinite(result.sustain)
    || result.sustain < 0
    || result.sustain > 1
  ) {
    throw new Error("volume_adsr のアタック、ディケイ、サステインの値が不正です。");
  }
  return result;
}

function readPitchLfo(parsed) {
  if (!("pitch_lfo" in parsed)) return null;
  const lfo = parsed.pitch_lfo;
  if (!lfo || typeof lfo !== "object" || Array.isArray(lfo)) {
    throw new Error("pitch_lfo はオブジェクトである必要があります。");
  }
  const result = {
    waveform: lfo.waveform,
    rateHz: lfo.frequency_hz,
    depthCents: lfo.depth_cents,
    phaseRadians: lfo.phase_radians,
    fitScore: lfo.fit_score,
    detected: lfo.detected,
  };
  if (
    result.waveform !== "sine"
    || !Number.isFinite(result.rateHz)
    || result.rateHz < 0
    || result.rateHz > 20
    || !Number.isFinite(result.depthCents)
    || result.depthCents < 0
    || result.depthCents > 1200
    || !Number.isFinite(result.phaseRadians)
    || result.phaseRadians < 0
    || result.phaseRadians >= 2 * Math.PI
    || !Number.isFinite(result.fitScore)
    || result.fitScore < 0
    || result.fitScore > 1
    || typeof result.detected !== "boolean"
    || (result.detected && (result.rateHz < 0.1 || result.depthCents < 5))
  ) {
    throw new Error("pitch_lfo の正弦波 LFO パラメーターが不正です。");
  }
  return result;
}

function readPlayback(parsed, frames, volumeAdsr) {
  const lastTime = frames[frames.length - 1].time;
  const attack = volumeAdsr ? volumeAdsr.attack : Number($("attack").value);
  const fallbackStart = Math.min(attack, Math.max(0, lastTime - 0.5));
  const fallbackEnd = lastTime > 0 ? Math.min(fallbackStart + 0.5, lastTime) : 1;
  if (!("playback" in parsed)) {
    const sustainStart = volumeAdsr
      ? volumeAdsr.attack + volumeAdsr.decay
      : Number($("attack").value) + Number($("decay").value);
    const legacyEnd = Math.min(1, lastTime);
    return {
      mode: "pingpong",
      loopStartTime: sustainStart < legacyEnd ? sustainStart : fallbackStart,
      loopEndTime: sustainStart < legacyEnd ? legacyEnd : fallbackEnd,
    };
  }
  const playback = parsed.playback;
  if (!playback || typeof playback !== "object" || Array.isArray(playback)) {
    throw new Error("playback はオブジェクトである必要があります。");
  }
  if (playback.mode === "one_shot") {
    if (
      !Number.isFinite(playback.loop_end_time_seconds)
      || playback.loop_end_time_seconds < 0
      || !Number.isFinite(playback.end_time_seconds)
      || playback.end_time_seconds < 0
      || !Array.isArray(playback.one_shot_amplitude_scale)
      || playback.one_shot_amplitude_scale.length !== frames.length
      || !playback.one_shot_amplitude_scale.every(
        (value) => Number.isFinite(value) && value >= 0 && value <= 1,
      )
    ) {
      throw new Error("ワンショット再生のメタデータが不正です。");
    }
    return {
      mode: "pingpong",
      loopStartTime: fallbackStart,
      loopEndTime: fallbackEnd,
    };
  }
  if (
    playback.mode !== "pingpong"
    || !Number.isFinite(playback.loop_start_time_seconds)
    || playback.loop_start_time_seconds < 0
    || !Number.isFinite(playback.loop_end_time_seconds)
    || playback.loop_end_time_seconds <= playback.loop_start_time_seconds
  ) {
    throw new Error("往復ループ再生のメタデータが不正です。");
  }
  return {
    mode: "pingpong",
    loopStartTime: playback.loop_start_time_seconds < lastTime
      ? playback.loop_start_time_seconds : fallbackStart,
    loopEndTime: playback.loop_start_time_seconds < lastTime
      ? Math.min(playback.loop_end_time_seconds, lastTime) : fallbackEnd,
  };
}

function describeLosses(parsed) {
  if (!("losses" in parsed)) return "損失値：この JSON にはありません";
  const losses = parsed.losses;
  if (!losses || typeof losses !== "object" || Array.isArray(losses)) {
    throw new Error("losses はオブジェクトである必要があります。");
  }
  const hasAnalysis = "harmonic_analysis_initial" in losses
    || "harmonic_analysis_last_step" in losses;
  const values = [losses.synthax_initial, losses.synthax_final];
  if (hasAnalysis) {
    values.push(losses.harmonic_analysis_initial, losses.harmonic_analysis_last_step);
  }
  if (!values.every((value) => Number.isFinite(value) && value >= 0)) {
    throw new Error("losses に不正な値が含まれています。");
  }
  if (parsed.fit_target === "source_audio") {
    return `元音声に対する SynthAX の損失値（初期 / 最終）：${losses.synthax_initial.toPrecision(6)} / ${losses.synthax_final.toPrecision(6)}`;
  }
  const analysis = hasAnalysis
    ? `倍音解析の損失値（初期 / 最終ステップ）：${losses.harmonic_analysis_initial.toPrecision(6)} / ${losses.harmonic_analysis_last_step.toPrecision(6)} · `
    : "倍音解析の損失値：なし · ";
  return `${analysis}SynthAX の損失値（初期 / 最終）：${losses.synthax_initial.toPrecision(6)} / ${losses.synthax_final.toPrecision(6)}`;
}

function readNoise(parsed, frameCount) {
  if (!("noise" in parsed)) return null;
  const noise = parsed.noise;
  if (
    !noise
    || typeof noise !== "object"
    || !Array.isArray(noise.band_edges_hz)
    || noise.band_edges_hz.length < 3
    || !noise.band_edges_hz.every(
      (value, index, edges) => Number.isFinite(value)
        && value >= 0
        && (index === 0 || value > edges[index - 1]),
    )
    || !Array.isArray(noise.frames)
    || noise.frames.length !== frameCount
  ) {
    throw new Error("noise には昇順の帯域境界と各フレームに対応する値が必要です。");
  }
  const bandCount = noise.band_edges_hz.length - 1;
  for (const row of noise.frames) {
    if (
      !Array.isArray(row)
      || row.length !== bandCount
      || !row.every((value) => Number.isFinite(value) && value >= 0)
    ) {
      throw new Error("各ノイズフレームには帯域ごとに0以上の値が1つ必要です。");
    }
  }
  return { edges: noise.band_edges_hz.slice(), frames: noise.frames.map((row) => row.slice()) };
}

function readReverb(parsed) {
  if (!("reverb" in parsed)) return null;
  const reverb = parsed.reverb;
  if (
    !reverb || typeof reverb !== "object"
    || !Number.isSafeInteger(reverb.sample_rate)
    || reverb.sample_rate <= 0
    || !Array.isArray(reverb.impulse_response)
    || reverb.impulse_response.length < 2
    || reverb.impulse_response.length > reverb.sample_rate * 2
    || !reverb.impulse_response.every((value) => Number.isFinite(value) && Math.abs(value) <= 2.000001)
  ) {
    throw new Error("reverb には有効なサンプルレートとインパルス応答が必要です。");
  }
  return { sampleRate: reverb.sample_rate, impulse: reverb.impulse_response };
}

function loadWavetable(parsed, fileName) {
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("選択したファイルには JSON オブジェクトが必要です。");
  }
  const isFixedTable = parsed.format === "synthax-wavetable-v1";
  const isFrameTable = parsed.format === "synthax-wavetable-frames-v1";
  if (!isFixedTable && !isFrameTable) {
    throw new Error("対応していないウェーブテーブル形式です。");
  }
  if (!Number.isFinite(parsed.source_f0_hz) || parsed.source_f0_hz <= 0) {
    throw new Error("ファイルには元音声の正の基本周波数が必要です。");
  }
  const volumeAdsr = readVolumeAdsr(parsed);
  const pitchLfo = readPitchLfo(parsed);

  let frames;
  if (isFixedTable) {
    frames = [{ time: 0, harmonics: parsed.harmonic_amplitudes }];
  } else {
    if (
      !Array.isArray(parsed.frame_times_seconds)
      || !Array.isArray(parsed.frames)
      || parsed.frame_times_seconds.length !== parsed.frames.length
      || parsed.frames.length < 2
    ) {
      throw new Error("フレーム時刻と倍音フレームの数が一致している必要があります。");
    }
    frames = parsed.frames.map((harmonics, index) => ({
      time: parsed.frame_times_seconds[index],
      harmonics,
    }));
  }
  const harmonicCount = frames[0].harmonics.length;
  if (!Number.isInteger(harmonicCount) || harmonicCount < 1) {
    throw new Error("各フレームには少なくとも1つの倍音振幅が必要です。");
  }
  for (let index = 0; index < frames.length; index += 1) {
    const frame = frames[index];
    if (!Number.isFinite(frame.time) || frame.time < 0) {
      throw new Error("フレーム時刻は有限かつ0以上の数値である必要があります。");
    }
    if (index > 0 && frame.time <= frames[index - 1].time) {
      throw new Error("フレーム時刻は常に増加する必要があります。");
    }
    if (
      !Array.isArray(frame.harmonics)
      || frame.harmonics.length !== harmonicCount
      || !frame.harmonics.every((value) => Number.isFinite(value) && value >= 0)
      || frame.harmonics[0] <= 0
    ) {
      throw new Error("各フレームの倍音振幅は同じ数の有限な値で、基本波は正の値である必要があります。");
    }
  }
  if (frames[0].time !== 0) {
    throw new Error("最初のウェーブテーブルフレームは0秒から始まる必要があります。");
  }
  const playback = readPlayback(parsed, frames, volumeAdsr);
  const noise = isFrameTable ? readNoise(parsed, frames.length) : null;
  const reverb = isFrameTable ? readReverb(parsed) : null;
  const lossDescription = describeLosses(parsed);

  wavetableData = {
    frames: frames.map((frame) => ({
      time: frame.time,
      harmonics: frame.harmonics.slice(),
    })),
    sourceF0: parsed.source_f0_hz,
    pitchLfo,
    playback,
    noise,
    reverb,
  };
  wavetableJson = JSON.stringify(parsed, null, 2) + "\n";
  wavetableFileName = fileName.toLowerCase().endsWith(".json")
    ? fileName
    : "synthax_wavetable_frames_0.01s.json";
  if (volumeAdsr) {
    $("attack").value = String(volumeAdsr.attack);
    $("decay").value = String(volumeAdsr.decay);
    $("sustain").value = String(volumeAdsr.sustain);
  }
  $("pitch-lfo-enabled").checked = Boolean(pitchLfo && pitchLfo.detected);
  // 推定値が初心者向けの範囲（速さ0.1〜10回/秒、幅0〜100）を超える場合は丸める。
  $("pitch-lfo-rate").value = String(
    pitchLfo && pitchLfo.detected ? Math.min(10, Math.max(0.1, pitchLfo.rateHz)) : 5,
  );
  $("pitch-lfo-depth").value = String(
    pitchLfo && pitchLfo.detected ? Math.min(100, pitchLfo.depthCents) : 25,
  );
  updateOutputs();
  $("file-name").textContent = fileName;
  const description = isFixedTable
    ? "固定テーブル"
    : `${frames.length}フレーム、${frames[frames.length - 1].time.toFixed(2)}秒`;
  const playbackDescription = isFixedTable ? "" : " · 往復ループ";
  $("wavetable-info").textContent =
    `${harmonicCount}倍音 · 元音声の基本周波数 f₀ ${wavetableData.sourceF0.toFixed(2)} Hz · ${description}`
    + playbackDescription
    + (pitchLfo && pitchLfo.detected
      ? ` · ピッチ LFO ${pitchLfo.rateHz.toFixed(2)} Hz / ${pitchLfo.depthCents.toFixed(1)} セント`
      : " · ピッチ LFO は検出されませんでした");
  $("loss-info").textContent = lossDescription;
  $("save-json").disabled = false;
  $("export-wav").disabled = false;
  setStatus("変換が終わりました。手順3で鍵盤を弾いて音を調整し、手順4で保存してください。");
}

const workletModuleUrl = new URL("synthax_wavetable_processor.js", window.location.href).href;

async function loadWorkletModule(context) {
  if (!context.audioWorklet || typeof AudioWorkletNode === "undefined") {
    throw new Error("このブラウザーは AudioWorklet に対応していません。");
  }
  try {
    await context.audioWorklet.addModule(workletModuleUrl);
  } catch (error) {
    throw new Error(
      `AudioWorklet を読み込めませんでした。HTTPS または localhost でこのページを開いてください。詳細：${error.message}`,
    );
  }
}

async function ensureAudioContext() {
  if (!audioContext) {
    const Context = window.AudioContext || window.webkitAudioContext;
    if (!Context) throw new Error("このブラウザーは Web Audio API に対応していません。");
    audioContext = new Context();
  }
  if (!audioContext.audioWorklet) {
    throw new Error("このブラウザーは AudioWorklet に対応していません。");
  }
  if (audioContext.state === "suspended") await audioContext.resume();
  if (!workletModuleLoaded) {
    await loadWorkletModule(audioContext);
    workletModuleLoaded = true;
  }
}

function envelopeValueAt(time, adsr, noteOffTime = null) {
  const { attack, decay, sustain, release } = adsr;
  let value;
  if (time < attack) value = time / attack;
  else if (time < attack + decay) value = 1 - (1 - sustain) * ((time - attack) / decay);
  else value = sustain;
  if (noteOffTime !== null && time >= noteOffTime) {
    const releaseStart = envelopeValueAt(noteOffTime, adsr, null);
    return releaseStart * Math.max(0, 1 - (time - noteOffTime) / adsr.release);
  }
  return Math.max(0, Math.min(1, value));
}

function createVoice(context, midiNote, startTime, destination, settings = readSynthSettings(), table = wavetableData) {
  const adsr = {
    attack: Math.max(0.005, settings.volume_envelope.attack),
    decay: Math.max(0.005, settings.volume_envelope.decay),
    sustain: settings.volume_envelope.sustain,
    release: Math.max(0.005, settings.volume_envelope.release),
  };
  const volumeGain = context.createGain();
  const master = context.createGain();
  const filter = context.createBiquadFilter();
  const dryGain = context.createGain();
  const wetGain = context.createGain();
  const filterEnabled = settings.low_pass_filter.enabled;
  filter.type = "lowpass";
  filter.frequency.setValueAtTime(Math.min(settings.low_pass_filter.cutoff_hz, context.sampleRate / 2), startTime);
  filter.Q.setValueAtTime(settings.low_pass_filter.resonance, startTime);
  dryGain.gain.setValueAtTime(filterEnabled ? 0 : 1, startTime);
  wetGain.gain.setValueAtTime(filterEnabled ? 1 : 0, startTime);
  const frequency = 440 * 2 ** ((midiNote - 69) / 12);
  const pitchLfoRate = settings.pitch_lfo.rate_hz;
  const pitchLfoDepth = settings.pitch_lfo.enabled
    ? settings.pitch_lfo.depth_cents
    : 0;
  const pitchLfoPhase = table.pitchLfo && table.pitchLfo.detected
    ? table.pitchLfo.phaseRadians
    : 0;
  const processor = new AudioWorkletNode(context, "synthax-wavetable-voice", {
    numberOfInputs: 0,
    numberOfOutputs: 1,
    outputChannelCount: [1],
    parameterData: {
      frequency,
      lfoRateHz: pitchLfoRate,
      lfoDepthCents: pitchLfoDepth,
      noiseGain: settings.voice.noise_gain,
      brightness: settings.voice.brightness,
      thickness: settings.voice.thickness,
    },
    processorOptions: {
      noiseEdges: table.noise ? table.noise.edges : null,
      noiseFrames: table.noise ? table.noise.frames : null,
      frameTimes: table.frames.map((frame) => frame.time),
      frames: table.frames.map((frame) => frame.harmonics),
      sustainStartTime: adsr.attack + adsr.decay,
      loopStartTime: table.playback.loopStartTime !== null
        ? table.playback.loopStartTime
        : adsr.attack + adsr.decay,
      loopEndTime: table.playback.loopEndTime,
      lfoPhaseRadians: pitchLfoPhase,
    },
  });

  volumeGain.gain.setValueAtTime(0, startTime);
  volumeGain.gain.linearRampToValueAtTime(1, startTime + adsr.attack);
  volumeGain.gain.linearRampToValueAtTime(
    adsr.sustain,
    startTime + adsr.attack + adsr.decay,
  );
  master.gain.setValueAtTime(settings.voice.master_gain, startTime);
  processor.connect(dryGain);
  processor.connect(filter);
  filter.connect(wetGain);
  dryGain.connect(volumeGain);
  wetGain.connect(volumeGain);
  volumeGain.connect(master);
  master.connect(destination);

  let released = false;
  const updateFilter = () => {
    const now = context.currentTime;
    const enabled = $("filter-enabled").checked;
    filter.frequency.setTargetAtTime(Math.min(filterCutoffHz(), context.sampleRate / 2), now, 0.02);
    filter.Q.setTargetAtTime(Number($("filter-resonance").value), now, 0.02);
    dryGain.gain.setTargetAtTime(enabled ? 0 : 1, now, 0.02);
    wetGain.gain.setTargetAtTime(enabled ? 1 : 0, now, 0.02);
  };
  const updatePitchLfo = () => {
    const now = context.currentTime;
    processor.parameters.get("lfoRateHz").setTargetAtTime(
      Number($("pitch-lfo-rate").value),
      now,
      0.02,
    );
    processor.parameters.get("lfoDepthCents").setTargetAtTime(
      $("pitch-lfo-enabled").checked ? Number($("pitch-lfo-depth").value) : 0,
      now,
      0.02,
    );
  };
  const updateTimbre = () => {
    const now = context.currentTime;
    for (const id of ["brightness", "thickness"]) {
      processor.parameters.get(id).setTargetAtTime(Number($(id).value), now, 0.02);
    }
  };
  const stop = (when = context.currentTime) => {
    if (released) return;
    released = true;
    const noteOffTime = Math.max(startTime, when);
    const elapsed = noteOffTime - startTime;
    volumeGain.gain.cancelScheduledValues(noteOffTime);
    volumeGain.gain.setValueAtTime(envelopeValueAt(elapsed, adsr), noteOffTime);
    volumeGain.gain.linearRampToValueAtTime(0, noteOffTime + adsr.release);
    if (context === audioContext) {
      window.setTimeout(
        () => {
          processor.port.postMessage({ type: "dispose" });
          processor.disconnect();
          filter.disconnect();
          dryGain.disconnect();
          wetGain.disconnect();
          volumeGain.disconnect();
          master.disconnect();
          activeVoices.delete(voice);
        },
        Math.ceil((noteOffTime - context.currentTime + adsr.release + 0.1
          ) * 1000),
      );
    }
  };
  const voice = { stop, updatePitchLfo, updateFilter, updateTimbre };
  if (context === audioContext) activeVoices.add(voice);
  return voice;
}

function updateActiveFilters() {
  for (const voice of activeVoices) voice.updateFilter();
}

function updateActiveTimbre() {
  for (const voice of activeVoices) voice.updateTimbre();
}

function updateActivePitchLfos() {
  for (const voice of currentVoices.values()) voice.updatePitchLfo();
}

function startNote(note, keyButton = null) {
  if (!wavetableData || currentVoices.has(note) || heldNotes.has(note)) return;
  heldNotes.add(note);
  ensureAudioContext()
    .then(() => {
      if (!heldNotes.has(note)) return;
      const voice = createVoice(audioContext, note, audioContext.currentTime, audioContext.destination);
      currentVoices.set(note, voice);
      if (keyButton) {
        keyButton.classList.add("active");
        activeKeys.set(note, keyButton);
      }
      $("playing-note").textContent = `演奏中：${midiName(note)} (${note})`;
    })
    .catch((error) => {
      heldNotes.delete(note);
      setStatus(error.message, true);
    });
}

function stopNote(note) {
  heldNotes.delete(note);
  const voice = currentVoices.get(note);
  if (voice) {
    voice.stop();
    currentVoices.delete(note);
  }
  const keyButton = activeKeys.get(note);
  if (keyButton) keyButton.classList.remove("active");
  activeKeys.delete(note);
  if (currentVoices.size === 0) $("playing-note").textContent = "演奏中の音はありません";
}

function buildKeyboard() {
  const keyboard = $("keyboard");
  keyboard.textContent = "";
  const lastNote = keyboardBaseNote + keyboardNoteCount - 1;
  keyboard.setAttribute("aria-label", `ピアノ鍵盤 ${midiName(keyboardBaseNote)} から ${midiName(lastNote)}`);
  $("keyboard-range").textContent = `${midiName(keyboardBaseNote)} - ${midiName(lastNote)}`;
  $("octave-down").disabled = keyboardBaseNote - 12 < minKeyboardBaseNote;
  $("octave-up").disabled = keyboardBaseNote + 12 > maxKeyboardBaseNote;
  let whiteKeyCount = 0;
  for (let offset = 0; offset < keyboardNoteCount; offset += 1) {
    const note = keyboardBaseNote + offset;
    const button = document.createElement("button");
    button.type = "button";
    const isBlack = blackNotes.has(offset % 12);
    button.className = `key${isBlack ? " black" : ""}`;
    if (isBlack) {
      button.style.setProperty("--white-index", whiteKeyCount);
    } else {
      whiteKeyCount += 1;
    }
    button.setAttribute("aria-label", `${midiName(note)} を演奏`);
    button.innerHTML = `${midiName(note)}<span>${keyBindings[offset].toUpperCase()}</span>`;
    button.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      startNote(note, button);
    });
    for (const eventName of ["pointerup", "pointerleave", "pointercancel"]) {
      button.addEventListener(eventName, () => stopNote(note));
    }
    keyboard.append(button);
  }
}

function changeKeyboardOctave(direction) {
  const nextBaseNote = keyboardBaseNote + direction * 12;
  if (nextBaseNote < minKeyboardBaseNote || nextBaseNote > maxKeyboardBaseNote) return;
  for (const note of new Set([...heldNotes, ...currentVoices.keys()])) stopNote(note);
  keyboardBaseNote = nextBaseNote;
  buildKeyboard();
}

function downloadBlob(blob, fileName) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = fileName;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function saveWavetableJson() {
  if (wavetableJson === null) return;
  const blob = new Blob([wavetableJson], { type: "application/json" });
  try {
    if (typeof window.showSaveFilePicker === "function") {
      const handle = await window.showSaveFilePicker({
        suggestedName: wavetableFileName,
        types: [{
          description: "JSON",
          accept: { "application/json": [".json"] },
        }],
      });
      const writable = await handle.createWritable();
      await writable.write(blob);
      await writable.close();
      setStatus("ウェーブテーブルの JSON を保存しました。");
    } else {
      downloadBlob(blob, wavetableFileName);
      setStatus("JSON のダウンロードを開始しました。保存先はブラウザーの設定に従います。");
    }
  } catch (error) {
    if (error.name !== "AbortError") setStatus(`JSON を保存できませんでした：${error.message}`, true);
  }
}

function encodeWav(audioBuffer) {
  const samples = audioBuffer.getChannelData(0);
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeString = (offset, value) => {
    for (let i = 0; i < value.length; i += 1) view.setUint8(offset + i, value.charCodeAt(i));
  };
  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, audioBuffer.sampleRate, true);
  view.setUint32(28, audioBuffer.sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function renderWav(settings, table) {
  await ensureAudioContext();
  const holdSeconds = settings.render.note_length_seconds;
  const tailSeconds = Math.max(0.005, settings.volume_envelope.release) + 0.1;
  const sampleRate = 44100;
  const OfflineContext = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (!OfflineContext) throw new Error("このブラウザーはオフライン音声書き出しに対応していません。");
  const offline = new OfflineContext(1, Math.ceil((holdSeconds + tailSeconds) * sampleRate), sampleRate);
  await loadWorkletModule(offline);
  const note = Math.round(settings.voice.base_note);
  const voice = createVoice(offline, note, 0, offline.destination, settings, table);
  voice.stop(holdSeconds);
  const rendered = await offline.startRendering();
  return encodeWav(rendered);
}

async function exportWav() {
  const settings = readSynthSettings();
  const note = Math.round(settings.voice.base_note);
  const wav = await renderWav(settings, wavetableData);
  downloadBlob(wav, `${midiName(note).replace("♯", "sharp")}_wavetable.wav`);
  setStatus(`${midiName(note)} を WAV ファイルに書き出しました。`);
}

function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) {
      crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

async function createZip(files) {
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;
  for (const [fileName, blob] of files) {
    const name = encoder.encode(fileName);
    const data = new Uint8Array(await blob.arrayBuffer());
    if (name.length > 65535 || data.length > 0xffffffff || offset + data.length > 0xffffffff) {
      throw new Error("ファイルが大きすぎるため ZIP に保存できません。");
    }
    const checksum = crc32(data);
    const local = new Uint8Array(30 + name.length);
    const l = new DataView(local.buffer);
    l.setUint32(0, 0x04034b50, true);
    l.setUint16(4, 20, true);
    l.setUint16(6, 0x0800, true);
    l.setUint16(12, 33, true);
    l.setUint32(14, checksum, true);
    l.setUint32(18, data.length, true);
    l.setUint32(22, data.length, true);
    l.setUint16(26, name.length, true);
    local.set(name, 30);
    const central = new Uint8Array(46 + name.length);
    const c = new DataView(central.buffer);
    c.setUint32(0, 0x02014b50, true);
    c.setUint16(4, 20, true);
    c.setUint16(6, 20, true);
    c.setUint16(8, 0x0800, true);
    c.setUint16(14, 33, true);
    c.setUint32(16, checksum, true);
    c.setUint32(20, data.length, true);
    c.setUint32(24, data.length, true);
    c.setUint16(28, name.length, true);
    c.setUint32(42, offset, true);
    central.set(name, 46);
    localParts.push(local, data);
    centralParts.push(central);
    offset += local.length + data.length;
  }
  const centralSize = centralParts.reduce((total, part) => total + part.length, 0);
  if (files.length > 65535 || offset + centralSize > 0xffffffff) {
    throw new Error("ファイルが大きすぎるため ZIP に保存できません。");
  }
  const end = new Uint8Array(22);
  const e = new DataView(end.buffer);
  e.setUint32(0, 0x06054b50, true);
  e.setUint16(8, files.length, true);
  e.setUint16(10, files.length, true);
  e.setUint32(12, centralSize, true);
  e.setUint32(16, offset, true);
  return new Blob([...localParts, ...centralParts, end], { type: "application/zip" });
}

function selectedImageLabel() {
  // 画像は紙で配るため、保存時に A / B を選んでもらう（未選択では保存できない）
  const el = $("image-label");
  return el && (el.value === "A" || el.value === "B") ? el.value : "";
}

function updateAllSaveAvailability() {
  const selected = document.querySelector('input[name="candidate"]:checked');
  $("save-all").disabled = jobBusy || allSaveBusy || !loadedAnalysis || !wavetableJson
    || loadedAnalysis.job_id !== candidateJobId
    || !selected || Number(selected.value) !== loadedAnalysis.candidate
    || !selectedImageLabel();
}

// 実験トークンは実験者が開くURLの ?token= で渡し、sessionStorage に移してURLからは消す。
// すべての /api/ へのリクエストに X-Experiment-Token ヘッダを付ける
// （旧 SAVE_TOKEN 方式のサーバーでも通るよう X-Save-Token も同じ値を送る）。
function captureExperimentTokenFromUrl() {
  const url = new URL(window.location.href);
  const token = url.searchParams.get("token");
  if (token) {
    sessionStorage.setItem(experimentTokenStorageKey, token);
    url.searchParams.delete("token");
    window.history.replaceState(null, "", url);
  } else if (!sessionStorage.getItem(experimentTokenStorageKey)
      && sessionStorage.getItem(legacySaveTokenStorageKey)) {
    sessionStorage.setItem(
      experimentTokenStorageKey,
      sessionStorage.getItem(legacySaveTokenStorageKey),
    );
  }
}

function experimentToken() {
  return sessionStorage.getItem(experimentTokenStorageKey) || "";
}

// /api/ への fetch はすべてここを通す（config / jobs / analyze / audio / save-all 等）。
async function apiFetch(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const token = experimentToken();
  if (token) {
    headers.set("X-Experiment-Token", token);
    headers.set("X-Save-Token", token);
  }
  return fetch(path, { ...options, headers });
}

async function fetchWav(url, label) {
  const response = await apiFetch(url);
  if (!response.ok) throw new Error(`${label}を読み込めませんでした（HTTP ${response.status}）。`);
  const wav = await response.blob();
  if (!wav.size) throw new Error(`${label}が空です。`);
  return wav;
}

async function saveAll() {
  updateAllSaveAvailability();
  if ($("save-all").disabled) return;
  const analysis = { ...loadedAnalysis };
  const settings = readSynthSettings();
  const table = wavetableData;
  const json = wavetableJson;
  const metadata = {
    format: "synthax-all-save-v1",
    saved_at: new Date().toISOString(),
    prompts: {
      base_prompt: FIXED_BASE_PROMPT,
      user_prompt: $("generation-prompt").value.trim(),
      combined_prompt: [$("generation-prompt").value.trim(), FIXED_BASE_PROMPT].join("\n\n"),
    },
    analysis,
    settings,
    image_label: selectedImageLabel(),
  };
  allSaveBusy = true;
  updateAllSaveAvailability();
  setGenerationButtonsDisabled(true);
  $("analyze-candidate").disabled = true;
  $("wavetable-file").disabled = true;
  setStatus("一括保存を準備しています...");
  try {
    const job = encodeURIComponent(analysis.job_id);
    const checkAnalysis = async () => {
      const state = await bridgeRequest(`/api/jobs/${job}`);
      if (state.status !== "complete" || state.analysis_id !== analysis.analysis_id
          || state.selected !== analysis.candidate) {
        throw new Error("解析結果が変更されました。保存する前に選択した候補を再度解析してください。");
      }
    };
    await checkAnalysis();
    const [generated, fitted, rendered] = await Promise.all([
      fetchWav(`/api/jobs/${job}/audio/candidate-${analysis.candidate}`, "生成音声"),
      fetchWav(`/api/jobs/${job}/audio/synthax`, "SynthAX の音声"),
      renderWav(settings, table),
    ]);
    await checkAnalysis();
    const zip = await createZip([
      ["settings.json", new Blob([JSON.stringify(metadata, null, 2) + "\n"], { type: "application/json" })],
      ["wavetable.json", new Blob([json], { type: "application/json" })],
      ["generated.wav", generated],
      ["synthax.wav", fitted],
      ["adjusted.wav", rendered],
    ]);
    try {
      // まず RunPod 側（ブリッジ経由で被験者フォルダ）へ保存する
      const headers = {
        "Content-Type": "application/zip",
        "X-Image-Label": selectedImageLabel(),
        "X-Job-Id": analysis.job_id,
      };
      // トークンヘッダは bridgeRequest → apiFetch が付ける。
      const saved = await bridgeRequest("/api/save-all", { method: "POST", headers, body: zip });
      setStatus(`保存しました（${saved.participant_id} / 画像${saved.image}）：${saved.path}`);
    } catch (saveError) {
      // サーバー保存に失敗してもデータを失わないよう、従来のダウンロードに落とす
      downloadBlob(zip, "synthax_all_save.zip");
      setStatus(`サーバーへの保存に失敗したため、ダウンロードしました。実験者に知らせてください。（${saveError.message}）`, true);
    }
  } catch (error) {
    setStatus(`一括保存に失敗しました：${error.message}`, true);
  } finally {
    allSaveBusy = false;
    $("wavetable-file").disabled = false;
    setGenerationButtonsDisabled(false);
    $("analyze-candidate").disabled = candidateJobId === null;
    updateAllSaveAvailability();
  }
}

function setGenerationStatus(message, isError = false) {
  $("generation-status").textContent = message;
  $("generation-status").classList.toggle("error", isError);
}

function setAnalysisStatus(message, isError = false) {
  $("analysis-status").textContent = message;
  $("analysis-status").classList.toggle("error", isError);
}

async function bridgeRequest(path, options) {
  const response = await apiFetch(path, options);
  let body = {};
  try { body = await response.json(); } catch (error) { /* JSONでない応答 */ }
  if (!response.ok) {
    throw new Error(body.error || `サーバーのエラー（HTTP ${response.status}）`);
  }
  return body;
}

let candidateJobId = null;
let generationModes = { text: false, audio: false };

function setGenerationButtonsDisabled(disabled) {
  $("generate-audio").disabled = disabled || !generationModes.text;
  $("generate-audio-to-audio").disabled = disabled || !generationModes.audio;
}

// <audio src> では認証ヘッダを付けられないため、音声はヘッダ付きで取得して
// Blob の object URL を再生する（トークンをURLに載せない）。
const playerObjectUrls = new Map();
const playerLoadSequences = new Map();

async function setPlayerSource(id, url) {
  const audio = $(id);
  const sequence = (playerLoadSequences.get(id) || 0) + 1;
  playerLoadSequences.set(id, sequence);
  audio.pause();
  $(`${id}-error`).textContent = "";
  $(`${id}-error`).classList.remove("error");
  try {
    const response = await apiFetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const blob = await response.blob();
    if (playerLoadSequences.get(id) !== sequence) return; // 古い取得結果は捨てる
    const previous = playerObjectUrls.get(id);
    const objectUrl = URL.createObjectURL(blob);
    playerObjectUrls.set(id, objectUrl);
    audio.src = objectUrl;
    audio.load();
    if (previous) URL.revokeObjectURL(previous);
  } catch (error) {
    if (playerLoadSequences.get(id) !== sequence) return;
    $(`${id}-error`).textContent = `音声を読み込めませんでした（${error.message}）。実験者に知らせてください。`;
    $(`${id}-error`).classList.add("error");
  }
}

async function waitForJob(jobId, phase) {
  const deadline = Date.now() + (phase === "generating" ? 95 : 65) * 60 * 1000;
  while (Date.now() < deadline) {
    const state = await bridgeRequest(`/api/jobs/${encodeURIComponent(jobId)}`);
    if (state.status === "error" || (state.status === "ready" && state.error)) {
      throw new Error(state.error);
    }
    if (phase === "generating" && state.status === "ready") return state;
    if (phase === "analyzing" && state.status === "complete") return state;
    if (phase === "generating" && state.status === "generating") {
      setGenerationStatus(`候補 ${Math.min((state.available || 0) + 1, 3)} / 3 を生成しています...`);
    } else if (phase === "analyzing" && state.status === "analyzing") {
      const percent = Math.round(Math.min(Math.max(state.progress || 0, 0), 1) * 100);
      $("analysis-progress").value = percent;
      setAnalysisStatus(`鍵盤で弾ける音に変換しています… ${percent}%`);
    } else {
      throw new Error(`不明なジョブの状態です：${state.status}`);
    }
    await new Promise((resolve) => window.setTimeout(resolve, 2000));
  }
  throw new Error("サーバーの応答待ちがタイムアウトしました。実験者に知らせてください。");
}

async function generateCandidates(mode = "text") {
  const userPrompt = $("generation-prompt").value.trim();
  if (!userPrompt) {
    setGenerationStatus("先に、イメージした音を言葉で入力してください。", true);
    return;
  }
  // 共通の指示文は固定。従来どおり「参加者の言葉 + 空行 + 共通の指示文」で送る。
  const prompt = [userPrompt, FIXED_BASE_PROMPT].join("\n\n");
  if (Array.from(prompt).length > 4000) {
    setGenerationStatus("入力が長すぎます。もう少し短くしてください。", true);
    return;
  }
  const requestBody = JSON.stringify({ prompt, mode });
  if (new TextEncoder().encode(requestBody).length > 16384) {
    setGenerationStatus("入力が長すぎて送信できません。短くしてください。", true);
    return;
  }
  jobBusy = true;
  updateAllSaveAvailability();
  setGenerationButtonsDisabled(true);
  $("analyze-candidate").disabled = true;
  $("generation-panel").classList.remove("complete");
  $("audio-panel").classList.remove("complete");
  setGenerationStatus("候補 1 / 3 を生成しています...");
  try {
    const job = await bridgeRequest("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: requestBody,
    });
    await waitForJob(job.id, "generating");
    candidateJobId = job.id;
    for (let candidate = 1; candidate <= 3; candidate += 1) {
      setPlayerSource(`candidate-${candidate}`, `/api/jobs/${encodeURIComponent(job.id)}/audio/candidate-${candidate}`);
    }
    $("candidate-list").hidden = false;
    setGenerationStatus("候補ができました。手順2で聞き比べて、1つ選んでください。");
    $("generation-panel").classList.add("complete");
  } catch (error) {
    setGenerationStatus(`生成に失敗しました：${error.message}`, true);
  } finally {
    jobBusy = false;
    setGenerationButtonsDisabled(false);
    $("analyze-candidate").disabled = candidateJobId === null;
    updateAllSaveAvailability();
  }
}

async function analyzeCandidate() {
  if (!candidateJobId) return;
  const candidate = Number(document.querySelector('input[name="candidate"]:checked').value);
  const reverb = false; // リバーブは実験で使わない（サーバーは --no-reverb）
  jobBusy = true;
  updateAllSaveAvailability();
  setGenerationButtonsDisabled(true);
  $("analyze-candidate").disabled = true;
  $("audio-panel").classList.remove("complete");
  $("analysis-progress").value = 0;
  $("analysis-progress").hidden = false;
  setAnalysisStatus("変換を開始しています…");
  try {
    await bridgeRequest(`/api/jobs/${encodeURIComponent(candidateJobId)}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ candidate, reverb }),
    });
    const state = await waitForJob(candidateJobId, "analyzing");
    loadWavetable(state.wavetable, `候補 ${candidate} (${candidateJobId})`);
    loadedAnalysis = {
      job_id: candidateJobId, candidate, analysis_id: state.analysis_id, reverb,
    };
    for (const [id, kind] of [["generated-audio", "generated"], ["synthax-audio", "synthax"]]) {
      setPlayerSource(id, `/api/jobs/${encodeURIComponent(candidateJobId)}/audio/${kind}?run=${encodeURIComponent(state.analysis_id)}`);
    }
    $("audio-info").textContent = `候補 ${candidate} を変換しました。`;
    $("audio-players").hidden = false;
    $("analysis-progress").value = 100;
    setAnalysisStatus("変換が終わりました。元の音と変換後の音を聞き比べてください。");
    $("audio-panel").classList.add("complete");
  } catch (error) {
    setAnalysisStatus(`解析に失敗しました：${error.message}`, true);
    $("analysis-progress").hidden = true;
  } finally {
    jobBusy = false;
    setGenerationButtonsDisabled(false);
    $("analyze-candidate").disabled = false;
    updateAllSaveAvailability();
  }
}

function setup() {
  const playerIds = ["candidate-1", "candidate-2", "candidate-3", "generated-audio", "synthax-audio"];
  for (const id of playerIds) {
    $(id).addEventListener("play", () => {
      for (const otherId of playerIds) if (otherId !== id) $(otherId).pause();
    });
    $(id).addEventListener("canplay", () => {
      $(`${id}-error`).textContent = "";
      $(`${id}-error`).classList.remove("error");
    });
    $(id).addEventListener("error", () => {
      if ($(id).src) {
        $(`${id}-error`).textContent = "音声を再生できませんでした。実験者に知らせてください。";
      }
      $(`${id}-error`).classList.add("error");
    });
  }
  // 共通の指示文は固定表示（読み取り専用）。過去の保存値が上書きしないよう消す。
  $("base-prompt").value = FIXED_BASE_PROMPT;
  try { window.localStorage.removeItem(legacyBasePromptStorageKey); } catch (error) { /* 無視 */ }
  $("base-prompt-toggle").addEventListener("click", () => {
    const wrap = $("base-prompt-wrap");
    const opening = wrap.hidden;
    wrap.hidden = !opening;
    $("base-prompt-toggle").setAttribute("aria-expanded", String(opening));
    $("base-prompt-toggle").textContent = opening
      ? "共通の指示文を閉じる"
      : "共通の指示文を確認する";
  });
  // RunPod の HTTPS プロキシ経由でも使えるよう、接続先では制限しない。
  // /api/config が成功したら生成を有効にする。
  captureExperimentTokenFromUrl();
  $("generate-audio").addEventListener("click", () => generateCandidates("text"));
  $("generate-audio-to-audio").addEventListener("click", () => generateCandidates("audio"));
  $("analyze-candidate").addEventListener("click", analyzeCandidate);
  bridgeRequest("/api/config").then((config) => {
    if (typeof config.text !== "boolean" || typeof config.audio !== "boolean") {
      throw new Error("サーバーの設定が不正です。");
    }
    generationModes = config;
    setGenerationButtonsDisabled(false);
    if (config.text) {
      setGenerationStatus("準備ができました。イメージした音を入力してください。");
    } else {
      setGenerationStatus("音の生成が設定されていません。実験者に知らせてください。", true);
    }
  }).catch((error) => {
    setGenerationStatus(`サーバーに接続できませんでした（${error.message}）。実験者に知らせてください。`, true);
  });
  for (const id of ["master-gain", "noise-gain", "base-note", "attack", "decay", "sustain", "release"]) {
    $(id).addEventListener("input", updateOutputs);
  }
  for (const id of ["brightness", "thickness"]) {
    $(id).addEventListener("input", () => {
      updateOutputs();
      updateActiveTimbre();
    });
  }
  for (const id of ["pitch-lfo-rate", "pitch-lfo-depth"]) {
    $(id).addEventListener("input", () => {
      updateOutputs();
      updateActivePitchLfos();
    });
  }
  $("pitch-lfo-enabled").addEventListener("change", updateActivePitchLfos);
  for (const id of ["filter-cutoff", "filter-resonance"]) {
    $(id).addEventListener("input", () => {
      updateOutputs();
      updateActiveFilters();
    });
  }
  $("filter-enabled").addEventListener("change", updateActiveFilters);
  for (const candidate of document.querySelectorAll('input[name="candidate"]')) {
    candidate.addEventListener("change", updateAllSaveAvailability);
  }
  $("wavetable-file").addEventListener("change", async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    loadedAnalysis = null;
    updateAllSaveAvailability();
    try {
      loadWavetable(JSON.parse(await file.text()), file.name);
    } catch (error) {
      wavetableData = null;
      wavetableJson = null;
      loadedAnalysis = null;
      updateAllSaveAvailability();
      $("export-wav").disabled = true;
      $("save-json").disabled = true;
      $("file-name").textContent = "ウェーブテーブルは未読込です";
      $("wavetable-info").textContent = "";
      $("loss-info").textContent = "損失値：なし";
      setStatus(`ウェーブテーブルを読み込めませんでした：${error.message}`, true);
      event.target.value = "";
    }
  });
  $("save-json").addEventListener("click", saveWavetableJson);
  $("image-label").addEventListener("change", updateAllSaveAvailability);
  $("save-all").addEventListener("click", saveAll);
  $("export-wav").addEventListener("click", () => {
    exportWav().catch((error) => setStatus(`WAV の書き出しに失敗しました：${error.message}`, true));
  });
  $("octave-down").addEventListener("click", () => changeKeyboardOctave(-1));
  $("octave-up").addEventListener("click", () => changeKeyboardOctave(1));
  window.addEventListener("keydown", (event) => {
    if (event.repeat || event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement || event.target instanceof HTMLTextAreaElement) return;
    const key = event.key.toLowerCase();
    const index = keyBindings.indexOf(key);
    if (index >= 0) {
      event.preventDefault();
      const note = keyboardBaseNote + index;
      computerKeyNotes.set(key, note);
      startNote(note, [...$("keyboard").children][index]);
    }
  });
  window.addEventListener("keyup", (event) => {
    const key = event.key.toLowerCase();
    const note = computerKeyNotes.get(key);
    if (note !== undefined) {
      computerKeyNotes.delete(key);
      stopNote(note);
    }
  });
  window.addEventListener("blur", () => {
    for (const note of new Set([...heldNotes, ...currentVoices.keys()])) stopNote(note);
    computerKeyNotes.clear();
  });
}

buildKeyboard();
setup();
updateOutputs();
