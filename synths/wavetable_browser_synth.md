---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.11.5
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Morphing Wavetable Browser Synth

## Filtered-noise component

`synthax_harmonic_fit.py` also fits a 16-band filtered-noise component
(JAX re-implementation of the DDSP `FilteredNoise` idea) and stores it in the
frame JSON as `noise.band_edges_hz` and `noise.frames`. The browser synth adds
it to the harmonic output; the **ノイズの大きさ** slider scales it. JSON files
without `noise` play as before. Pass `--no-noise` to skip fitting it.
The slider defaults to 1 and applies to newly played notes. Re-run the analysis
to get `noise` in older JSON files.

Noise fitting adds a penalty for abrupt changes between adjacent noise-band
magnitudes; the first 0.1 seconds are penalized less to preserve attacks.
`NOISE_SMOOTHNESS_WEIGHT` controls the penalty strength. Reported SynthAX
losses remain spectral losses; the optimizer selects the best penalized objective.
The harmonic amplitudes have a separate temporal smoothness penalty controlled
by `HARMONIC_SMOOTHNESS_WEIGHT`; `HARMONIC_ONSET_PROTECT_SECONDS` sets the
initial period in which that penalty is reduced to preserve attacks.

## Exponential-decay reverb

Reverb fitting is off by default in the browser. Check
**指数減衰リバーブを解析（Fit exponential-decay reverb）** before analyzing a
candidate to enable it. The standalone fitting script also disables reverb by
default; pass `--reverb` to enable it.
The harmonic
and filtered-noise signals are summed before the fitted reverb is applied.
The estimated one-second impulse response is saved in both frame JSON files;
the browser plays it after the volume envelope, including its tail after note-off.
The **リバーブの大きさ** slider scales only the wet signal: 1 is the fitted level,
0 mutes it, and values above 1 increase it. It affects sounding notes, their
tails, and keyboard WAV exports, but not the comparison audio or saved JSON.
High levels can increase volume.
Older JSON files without reverb continue to play without it. Re-analyze to add
reverb to an existing sound. Fitting adds computation and the simple model
cannot guarantee accurate separation or reproduction of the source's reverb.

## Local ComfyUI integration

The Python dependencies for the bridge and harmonic analysis are listed in
`synths/Requirements.txt` (separate from the repository's book requirements).
The listed versions match the existing 64-bit Windows Python 3.10 environment:

```powershell
python -m pip install setuptools==80.9.0 wheel==0.48.0
python -m pip install --no-build-isolation -r .\synths\Requirements.txt
```

The build-tool step and `--no-build-isolation` are needed because CREPE's
package build imports `pkg_resources`, which newer setuptools releases removed.
Install ComfyUI, its required custom nodes, Stable Audio models, and API-format
workflows separately; they are not installed by this requirements file. Use
the analysis environment's Python executable for `--python` below.

Start ComfyUI on `http://127.0.0.1:8188`, export the Stable Audio workflow
using **File > Export Workflow (API)**, then start the local bridge from the
repository root. Replace the paths with the exported workflow and the Python
executable for the SynthAX environment:

```powershell
python .\synths\comfyui_server.py --workflow "C:\path\to\workflow-api.json" --python "C:\path\to\synthax-python.exe"
```

Open `http://127.0.0.1:8765/`, enter a prompt, and select **候補を3つ生成**.
The bridge generates three WAVs sequentially with distinct random KSampler seeds.
Listen to the three candidates, select one, and choose **選択した候補を解析**.
Only that candidate's first two seconds are analyzed with 400 SynthAX
optimization steps; the resulting 10 ms frame JSON is loaded into the synth. The existing
wavetable stays loaded until analysis succeeds. The workflow's other settings,
including reprompting, are unchanged; reprompting can vary between submissions.

**固定音声から候補を3つ生成** uses the audio-to-audio API workflow and the
same prompt fields, then feeds its three candidates into the same analysis and
keyboard workflow. The default input is `LoadAudio/Poly_Grid_Saw.wav`, and the
default audio-to-audio workflow is
`C:\Users\sogad\ComfyUI_windows_portable_intel\ComfyUI_windows_portable\Audio2Audio_StableAudio3.json`.
Change them using the server options `--input-audio` and `--audio-workflow`.
Alternatively, pass the audio-to-audio workflow as `--workflow` to run without
a text-to-audio workflow; the text generation button is then disabled. Add
`--text-workflow "C:\path\to\text-workflow-api.json"` to enable both modes.
The bridge uploads the fixed WAV to ComfyUI's input directory, using a name
based on its contents; ComfyUI retains that file. Node 4 supplies the positive
prompt, node 3 loads the WAV, node 7 receives distinct seeds, and node 9
provides the WAV output. The workflow's negative prompt and other settings are
preserved. The ComfyUI installation must provide Stable Audio 3 and the
workflow's models and nodes. Upload or generation errors appear in the page.

After analysis completes, **生成音声の比較** provides separate players
for the selected full WAV and the SynthAX fitted WAV (the analyzed first two
seconds). Only one candidate or comparison player plays at a time. The SynthAX WAV is the fit itself,
not the browser keyboard's resynthesis. Players show the most recent completed
job, even if another JSON is loaded manually or a later job fails. They reset
on page reload, and the bridge keeps job state only until it is restarted.
The WAV files remain in their job folders.

The editable **ベースプロンプト** is appended to the per-generation prompt, separated
by a blank line. Its
default requests one isolated, steady-pitch note without effects or background
sounds. It is saved locally in the browser for this address and port; clearing
the field disables it. The per-generation prompt remains required, and the
combined text must be at most 4000 characters. If browser storage is blocked,
the page displays an error and edits apply only until the page is reloaded.
These are instructions to the model, not guarantees: conflicting prompts or
reprompting may weaken or change them, so listen to the result. The bridge
does not modify the original workflow file or the reprompt setting.

The bridge is specific to the current workflow: prompt node `52:31`, KSampler
node `52:3` with a directly assigned seed, and WAV output node `59`
(`LF_SaveAudio`). It checks that the output node is connected
and installed in the running ComfyUI instance. The workflow file remains at
its original path and is not modified. The bridge only listens on `127.0.0.1`;
use this exact address, rather than `localhost`, in the browser. The original
static page can still load JSON manually but cannot use the generate button.
Generated WAVs (`candidate-1.wav` through `candidate-3.wav`) are retained in
separate job folders under `synthax_output/comfyui_jobs`. Each analysis has its
own subfolder inside that job's `analysis` folder, containing its WAV, JSON,
and log. The job directory and any missing parent directories are created
automatically when generation starts. Only one generation or analysis can run at a time. Job state and
selection are lost on reload or bridge restart, but files remain on disk.

To check the workflow and connection without starting the bridge, run
`python .\synths\comfyui_bridge.py "C:\path\to\workflow-api.json"`.

The harmonic-fit script writes full-timeline
`synthax_harmonic_fit_wavetable_frames_0.05s.json` and
`synthax_harmonic_fit_wavetable_frames_0.01s.json` files alongside its SynthAX
render. The bridge automatically loads the 0.01-second file; load the
0.05-second file manually to compare playback. CREPE pitch estimation and the
SynthAX optimized parameter tracks default to a 10 ms analysis frame interval.
The CLI `--frame-ms` option can change the analysis interval; the JSON export
intervals remain 50 ms and 10 ms.

After generating or loading a JSON, use **JSON に名前を付けて保存...** to save that
original data, including its metadata. In browsers supporting the file
picker, choose the name and location in the save dialog. Other browsers
download the file using their download settings; enable their "ask where to
save" setting to choose the name and location. Manual changes to synthesizer
controls are not written into the JSON.

After analyzing a generated candidate, **すべて保存** downloads one ZIP with
`generated.wav` (the full selected source), `synthax.wav` (the two-second
analysis render), `wavetable.json` (the loaded analysis data), `adjusted.wav`
(a newly rendered note), and `settings.json` (the current prompts, analysis
identifiers, and all 音色, 音量エンベロープ, ローパスフィルター, and ピッチ LFO
controls). The adjusted note uses the current 書き出す音程 and WAV の発音時間,
including the release and any reverb tail. The prompts and controls are
snapshots from the moment the button is pressed; if the prompts were edited
after generation they do not necessarily describe the original request.
The ZIP is downloaded using the browser's download settings.

The **すべて保存** button requires the local bridge and a successfully analyzed candidate.
Select the candidate that was analyzed; changing the selection requires
analyzing that candidate before saving. Manually loading a JSON disables the button
until a candidate is analyzed again, avoiding mismatched audio and JSON.
The saved settings are separate from the wavetable JSON; loading that JSON
alone does not restore all the controls. This button renders a note, not a
recording of a keyboard performance.

The analysis estimates pitch with CREPE (full model, Viterbi decoding), then optimizes the SynthAX
per-frame harmonic and volume tracks directly against the original mono audio
using multi-resolution spectral loss. The file panel shows the initial and
final SynthAX spectral loss against the source. Lower is better for the same
source and loss definition, but a lower loss does not guarantee perceptual
similarity or exact browser playback.
CREPE and its TensorFlow backend must be installed in the analysis environment.
The browser bridge passes `--fixed-pitch`, fixing all frames to the densest
pitch cluster; the standalone script follows the estimated pitch track unless
that option is supplied.

The direct fit defaults to 1000 steps and learning rate 0.05; the script's
`--synthax-steps` and `--synthax-learning-rate` options adjust them. The former
`--analysis-steps` and `--analysis-learning-rate` options no longer apply.
The intermediate `source_analysis.npz` contains the source audio and initial
tracks; `synthax_harmonic_fit_parameters.npz` contains the optimized tracks.
New jobs no longer create `harmonic_reconstruction.wav`.

Older JSON may instead show two losses: harmonic analysis against the source,
and SynthAX fit against the harmonic reconstruction. The harmonic analysis
last-step value was measured before the last optimizer update. These old losses
use different targets or definitions and are not directly comparable with the
new direct fit. JSON without losses displays them as unavailable.

## Google Colab

The [ComfyUI + Stable Audio + SynthAX Colab notebook](./comfyui_stable_audio_synthax_colab.ipynb)
starts ComfyUI, connects the Stable Audio API workflow to SynthAX analysis,
and provides audio comparison plus a parameterized Wavetable preview. Upload
the API-format workflow JSON and, if it is not available from GitHub, the local
`synthax_harmonic_fit.py` script. The Colab preview is an approximation of the
browser AudioWorklet renderer. Colab runtimes are temporary; download outputs
before the session ends.

<iframe
  src="../_static/synthax_wavetable_synth.html"
  title="Interactive SynthAX morphing wavetable synthesizer"
  style="width: 100%; height: 920px; border: 0;"
  loading="lazy"
></iframe>

An AudioWorklet synthesizes the harmonics with one continuous phase and
interpolates between frames for every output sample. Generated JSON estimates
whether the source is rapidly decaying or sustained. A source is treated as
percussive when its final 15% has fallen to at most 20% of its peak and is still
declining or has crossed the silence threshold. It plays once; after the ADSR
decay point, its estimated source amplitude shapes the natural fade, which
starts fading out at the later of the decay end and the first sustained level
below -40 dB relative to the peak (or at the source end if that level is never
reached). The final fade lasts 100 ms. Other sources ping-pong through the
lowest-change 0.5-second window after the attack point. Looping begins when
playback first reaches the end of that window, which may be during decay; the
volume ADSR continues independently. If less than 0.5 seconds remains after
attack, that shorter interval is used. If there are no frames after attack,
the final frame interval is used and a warning is logged. The harmonic profile continues evolving during the volume release
after note-off. Older JSON without playback metadata retains the 1-second
ping-pong loop behavior. Each frame is normalized, so the table controls
timbre while the volume ADSR controls overall level. Legacy fixed-table JSON
remains supported. Serve the page over HTTPS or localhost so the browser can
load the AudioWorklet module. The rendering is intended for interactive
exploration, not as a sample-identical reproduction of the SynthAX output.

The JSON also includes a best-fit linear volume Attack, Decay, and Sustain
estimate from the source audio's RMS envelope. Loading a file with these
values updates the corresponding controls; Release remains unchanged because
its estimate requires knowing the note-off point. The best fit uses the full
available amplitude track, so a recorded release tail can influence the three
estimated values.

The harmonic-fit script no longer estimates pitch LFO or adds it to generated
JSON. The Pitch LFO controls can be set manually. When enabled, the sine LFO
modulates oscillator frequency continuously from note-on through the release
tail. Existing JSON files containing a detected pitch-LFO estimate still load
its rate, depth, and phase and enable the LFO automatically.

The optional low-pass filter is off by default. Enable it and adjust cutoff
and resonance to shape keyboard playback and rendered WAVs; adjustments also
affect sounding notes and their release tails. High resonance can increase
volume. Filter settings do not affect the generated and SynthAX comparison
audio players and are not saved in the wavetable JSON.

The **明るさ** and **太さ** sliders in 音色 reshape the harmonic
amplitudes: brightness emphasizes higher harmonics, while thickness emphasizes
lower harmonics. Each ranges from -5 to +5; negative values reduce the
respective emphasis. At zero both
leave the analyzed harmonics unchanged. The harmonic amplitude sum is
preserved to limit level changes, although perceived loudness can still vary.
They affect sounding notes, release tails, and rendered WAVs, but not the
filtered-noise component or comparison audio. **すべて保存** records both settings;
the original wavetable JSON remains unchanged.

Use the octave buttons above the piano keyboard to shift its two-octave range;
the computer-keyboard mappings shift with it.
