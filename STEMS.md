# PhraseLab Studio | Multistem edition

Use this guide to set up stem separation, choose models and devices, and save or export your edits.

## First run on Windows x64

1. Open the project folder containing **Start-PhraseLab-Stems.cmd**. If you downloaded a source ZIP, extract it first.
2. Install [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/download.html) with the Rubber Band filter. Put both on PATH. Use a current NVIDIA driver compatible with PyTorch CUDA 12.8.
3. Run **Check-PhraseLab-GPUs.cmd**. This sets up an isolated Python 3.12 environment under **%LOCALAPPDATA%\PhraseLab\Stems-04-cuda**, downloads and verifies the seven model files and runs synthetic tests. Allow several GB for packages and their caches. Leave the console open. The check needs no personal audio.
4. Check that each expected card appears by name. On a two-card system look for **cuda:0** and **cuda:1**, positive peak Torch memory on each card, CUDA execution provider events for both MDX sessions and **PASS CUDA inference**. A single visible GPU can pass the single-card check. An error stops the run and keeps the console open.
5. Run **Start-PhraseLab-Stems.cmd**. Choose **Open stems** or press **Ctrl+Alt+O**. Pick a mono or stereo recording from 1 second to 15 minutes, 16 to 96 kHz. Long high-rate recordings require substantial host RAM. Start with a short excerpt.
6. Leave **Adaptive studio**, **Auto** and **Require CUDA · all visible GPUs** selected. Select **Offline** after the check has cached the weights. Click **Separate**. The status line shows the current model and device. Hover over the model summary for the allocation.

The default launcher stops if CUDA is unavailable. To use a separate CPU environment, skip the GPU check, open PowerShell in the project folder and run `.\Start-PhraseLab-Stems.cmd --cpu`. To reserve one card for other work, choose **Require CUDA · first GPU only** in Open stems. To restrict visibility across the whole process, set `$env:CUDA_VISIBLE_DEVICES = "1"` in PowerShell before running the launcher from that same window. CUDA renumbers visible cards starting at zero.

If the GPU check fails, confirm which cards `nvidia-smi` lists, check the driver, and look for an existing CUDA_VISIBLE_DEVICES setting. Keep the GPU and CPU environments separate. The Windows GPU environment installs Torch with CUDA and onnxruntime-gpu. Installing the CPU ONNX package into that same environment can break the provider. The app reports a missing provider or wrong device. A card with insufficient free memory can fail a job. Choose a card with enough free VRAM.

## Try a selective edit

1. Click **Drums**. From Tool default or Full mix, the first click isolates that stem as the edit target. Click **Bass** to add it. Click a highlighted stem to remove it. At least one stays selected.
2. Choose a range, set **Mix gain** to -2 dB and click **Apply and audition**. The edit list records Drums + Bass. Use **Solo original** and **Solo edited** to inspect the selected group. **A Original** and **B Edited** compare the whole mix with loudness matching.
3. Set **Apply to** to **Full mix** to process the stereo result. The earlier drum and bass edit keeps its targets. **Tool default** sends vocal tools to vocals, backing gain to the non-vocal stems and mix gain, pause and stretch to the full mix. Explicit targets override those defaults.
4. **Export stems** writes each highlighted stem to a new folder as an aligned 32-bit float WAV after its own edits and before full-mix processing. **Export** writes the full result as 24-bit WAV or FLAC with the chosen mastering settings. Full-mix effects and mastering are excluded from individual files.

The piano roll and production assistant analyze the vocal estimate. A note drag changes the target assigned to that note's pitch or duration adjustment. Use separate phrase operations to stack edits on different instruments. **Transpose** uses Praat on the vocal and linked-stereo Rubber Band on other sources or the full mix. Glide, scale correction and vibrato processing assume a single clear pitch. They can sound wrong on chords, percussion or an entire mix. This edition does not isolate individual notes inside a chord.

Stem-level edits run first. The renderer adds only the difference between each edited stem and its original estimate back to the original recording. Full-mix processing then runs once. Unedited playback retains the original samples. A pause or stretch on one stem moves subsequent audio on that stem alone. Shorter parts are zero-padded to preserve alignment. Solo playback uses the original clock. Full-mix time edits shift the shared playback timeline. All edit coordinates refer to the source timeline.

## Choosing a model

| Choice | Output | How it works |
| --- | --- | --- |
| Adaptive / Vocal-forward | Four | Fine-tuned sources plus an MDX vocal estimate |
| Adaptive / Rhythm-forward | Four | Fine-tuned sources plus additional HTDemucs drum and bass estimates |
| Adaptive / Guitar or keys | Six | Six-source model plus fine-tuned drums, bass and vocals |
| Adaptive / Balanced | Four | One fine-tuned checkpoint per source |
| HTDemucs | Four | One pass with 25% overlap |
| HTDemucs fine-tuned | Four | One specialist pass per source |
| HTDemucs 6s | Six | Single model, including guitar and piano |
| Full hybrid | Six | Six-source model, three fine-tuned specialists and MDX vocal refinement |

Four stems are vocals, drums, bass and other. Six adds guitar and piano. **Auto** runs a short six-source analysis on up to 7.2 seconds, sampling active audio from each third. The first matching energy rule wins. Guitar plus piano at 15.5% selects the band profile, vocals at 27.5% selects vocal-forward, drums plus bass at 48% selects rhythm-forward. Otherwise it selects balanced. These are provisional routing thresholds. A quiet intro, a changing arrangement or leakage can mislead them. Select a profile manually to compare. Full hybrid can introduce artifacts, especially on piano and sources with overlapping harmonics.

The hybrid blend uses phase agreement and shared stereo weights for each time-frequency bin. Where estimates disagree strongly it keeps the primary estimate. The renderer distributes a fraction of the remaining mismatch by local energy, puts the remainder in Other and checks that the sum matches the input. Other may contain vocal or instrumental leakage. A good reconstruction by itself says nothing about isolation quality.

## How multiple GPUs share work

Each visible CUDA device can run one inference worker at a time. Independent model passes run together. When fewer passes remain than available cards, compatible workers split their audio windows. Demucs windows overlap and recombine with normalized triangular weights. MDX windows include context on both sides and retain the middle. Results merge in source order.

With two cards, Full hybrid runs six-source and drums together, then bass and vocals together. Both cards share the final MDX windows when the clip is long enough. A very short input can have fewer windows than GPUs. Each worker needs its own model in memory. VRAM is separate on each card. CPU work includes resampling, constructing MDX input spectra, combining estimates, editing and file I/O. Transfer costs, shared CPU work and the slower card limit speedup.

## Saving and offline use

**Ctrl+S** writes a version 3 project and original float stems in a sibling folder. Keep **Song.ovp** and **Song.ovp.stems** together. The original recording must remain at the recorded path. Reopen the project with **Ctrl+Shift+O** to verify source and stem hashes and skip model inference. Missing or modified sources stop the load. Six stems at 44.1 kHz use about 121 MiB per minute in addition to the original file. Older projects stay on their previous editing path.

The repository contains source, setup scripts and tests. Model weights and runtimes download separately. Setup contacts Python package hosts and PyTorch. First-time separation contacts Meta's model host and GitHub for missing files, which exposes the requesting network address to those hosts. The separation code sends no recordings or stems. Use **Offline** to reject missing model files without requesting them. That checkbox controls Open stems, separate from package setup and the hardware check.

The default model directory is `%USERPROFILE%\.phraselab\models`. Set `PHRASELAB_MODELS` to use a different local directory. An existing verified Voc_FT.onnx in `%TEMP%\PhraseLabAudio` can be reused. For disconnected operation, provision the environment and cache first. To recheck without model downloads after setup, run these commands in PowerShell from the project root.

```powershell
$env:PYTHONPATH = "src"
$python = "$env:LOCALAPPDATA\PhraseLab\Stems-04-cuda\Scripts\python.exe"
& $python scripts\check_accelerators.py --offline --full
```

## What was verified

Linux CPU testing used real model files with synthetic signals. The five engines all completed separation, selected edits, project save and reload and aligned float export. The maximum absolute reconstruction error was 5.97e-8 or less. The adaptive probe chose rhythm-forward on this fixture. These are four-second test signals with known references. Higher SI-SDR means closer agreement with that particular reference up to scale.

| Synthetic reference | Unseparated input | HTDemucs | Full hybrid |
| --- | ---: | ---: | ---: |
| Percussion | -7.82 dB | 23.24 dB | 24.28 dB |
| Low harmonics | -0.33 dB | 32.78 dB | 33.24 dB |
| Vowel-like oscillator bank | -4.95 dB | -15.48 dB | -5.18 dB |

The oscillator proxy scored worse than the input even with Full hybrid. It is a poor substitute for a singer. No real-song vocal quality, genre ranking or speedup on hardware is established. On a separate 12-second fixture, one and two CPU workers gave identical output samples for HTDemucs and MDX. The full distributed hybrid path passed with CPU workers. Windows dependency resolution was checked for both builds. Windows execution, NVIDIA drivers and physical multi-GPU operation still require the included hardware check.

To reproduce the tests in a configured Python environment with FFmpeg, set PYTHONPATH to src and run the following. The two model checks use the local cache. Use the GPU check above to test hardware.

```text
python -m pytest -q tests
python scripts/check_stems.py --engines fast adaptive fine six max
python scripts/check_accelerators.py --simulate --offline --full
```

## Components

- [Meta Demucs](https://github.com/facebookresearch/demucs) for the HTDemucs family and published model definitions
- [demucs-infer](https://github.com/openmirlab/demucs-infer) for PyTorch inference
- [UVR model repository](https://github.com/TRvlvr/model_repo/releases/tag/all_public_uvr_models) for MDX-Net Voc FT
- [ONNX Runtime CUDA provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) for GPU execution

The existing Rust prototype remains separate. This implementation uses the editor's Python integration with compiled PyTorch, ONNX Runtime, SciPy, Praat and FFmpeg kernels. Consult each upstream project's model and software terms before redistribution.
