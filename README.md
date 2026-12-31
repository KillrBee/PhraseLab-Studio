# PhraseLab Studio

## Multistem editing on Windows

Separate a recording into four or six stems. Edit one instrument, a group of stems or the full mix. **Adaptive studio** selects models based on the recording. **Full hybrid** separates vocals, drums, bass, guitar, piano and other sounds.

1. Clone this repository or extract the [source ZIP](https://github.com/KillrBee/PhraseLab-Studio/archive/refs/heads/main.zip). Install [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/download.html) with the Rubber Band filter. Put both on PATH.
2. For NVIDIA GPUs on Windows x64, run **Check-PhraseLab-GPUs.cmd** to verify CUDA inference and cache the seven model files. Then run **Start-PhraseLab-Stems.cmd**. For CPU processing, skip the GPU check and run `.\Start-PhraseLab-Stems.cmd --cpu` in PowerShell.
3. Choose **Open stems**, select your recording and click **Separate**. Select the stems you want to edit or choose **Full mix**.

See [the multistem guide](STEMS.md) for device selection, offline use, project files and test results.

## Vocal editing

**Edit a vocal performance in the context of the whole mix.** Give a line more room, soften a sharp consonant, or bring a buried word forward. Listen to the change against the original and keep the take you started with.

PhraseLab Studio is the successor to [OpenVocal](https://github.com/KillrBee/OpenVocal). Development, [issues](https://github.com/KillrBee/PhraseLab-Studio/issues) and [pull requests](https://github.com/KillrBee/PhraseLab-Studio/pulls) now live here. The Python package retains its OpenVocal name. Open older projects in this edition. Use the multistem edition to reopen new version 3 projects.

| What you hear | What to try | What changes |
| --- | --- | --- |
| A lyric gets lost in the band | Make space | Lower the backing under that word. |
| The vocal arrives late | Nudge vocal | Move the voice while the backing stays on the beat. |
| Two lines run together | Stretch phrase | Lengthen a quiet interval in both channels. Everything after it moves later. |
| A held note needs a different ending | Vocal glide | Choose a starting and ending pitch and adjust how strongly the voice follows it. |

Start with a stereo mix, an aligned vocal stem plus mix, or a solo vocal. The production assistant suggests edits for you to audition. Audio processing runs locally. Save decisions separately from the recording and export a new 24-bit WAV or FLAC.

## Original vocal-only Windows launcher

1. Install [uv](https://docs.astral.sh/uv/) and a build of [FFmpeg](https://ffmpeg.org/download.html) that includes the Rubber Band filter. Put both on PATH.
2. [Download the source ZIP](https://github.com/KillrBee/PhraseLab-Studio/archive/refs/heads/main.zip) and extract it, or clone this repository.
3. Run **Start-OpenVocal.cmd** from the project root. The launcher sets up Python on the first run.
4. Choose **Open mix** or **Open solo**. To resume an existing project, press **Ctrl+Shift+O** and select its `.ovp` file. Keep the original recording and any linked stem at their saved locations.

**Help > Watch video tutorial** and **F1** open a local video in your default player. To enable playback, put OpenVocal-Tutorial.mp4 next to the launcher. **Help > Open tutorial folder** opens the containing folder. The video and its project are distributed separately.

## Review a song with the production assistant

Open a mix or a saved project, then press **Ctrl+R** or choose **Production assistant**. You can also pass a file to the launcher with `--review "C:\Music\mix.wav"`. Suggestions start pending on a fresh recording. Only accepted suggestions and your own edits reach the export.

1. Select a cue on the left. The highlighted region is the edit. Listen to the words before and after it in the loop.
2. **A** plays the current project and **B** adds only this proposal. If you revisit an accepted edit, A temporarily leaves that one edit out. Both use the same safe gain so local level changes remain audible. Use the buttons or A and B on the keyboard. Space stops and replays. Switching maps the playhead through time edits, using a short crossfade on the same audio stream.
3. Move **Strength** between 25% and 150% of the recommendation, then play again. 100% restores the suggested setting. The numeric label shows the actual edit. Amounts are relative to the proposed change. A 35% pitch pull at half strength becomes 17.5%.
4. **Accept edit** commits that exact setting as a single undo step. **Reject** leaves it out. **Reopen** returns it to pending, removing it from the mix if it was accepted. After a decision the next pending item is selected. You can return to any item and change your mind. Undo and redo share the main editor's history.
5. **Save session** records decisions in the .ovp file. **Back to editor** returns to your selection. Export creates a separate audio file with your applied edits, including any manual edits. Previewing or rejecting never puts a suggestion in the export.

The assistant learns the distribution of active vocal windows in the recording with a local Isolation Forest. It measures vocal and backing levels, overlapping speech frequencies, high-frequency bursts, gaps and pitch stability. A set of audio rules turns unusual or musically interesting windows into editable proposals. An unusual passage can be intentional. Decide by ear. A quiet recording or short clip can return no suggestions.

The analysis uses the original audio so its locations stay stable as you edit. Comparisons include your current edits. Existing overlapping changes deserve careful listening. Conflicting time edits are blocked. The analysis runs once per opened recording and is recomputed when reopening the session. Saved decisions use the type and location of an edit to match suggestions.

## Audio sources

The original OpenVocal launcher on Windows x64 installs Python 3.13 and packages into %TEMP%\OpenVocalWin on demand. Setup requires a network connection. After setup the editor works locally. Clearing temporary files can require another setup and analysis.

- **Open mix** uses a cached vocal or runs MDX on the chosen launcher's devices. The first separation downloads and verifies a 67 MB UVR MDX-Net Voc FT model from the public UVR model repository. The model and floating point vocal cache live in %TEMP%\PhraseLabAudio. Audio stays on this computer. Allow several minutes for a fresh separation.
- **File > Open mix with aligned vocal stem** bypasses separation. Select the stereo mix followed by a vocal at the same sample rate and length. Match the vocal level, polarity and exact start time to the mix. The editor can check length and rate only.
- **Open solo** treats the whole recording as a vocal. Use this for an isolated lead. Mono is duplicated to stereo. The editor accepts files from one second to 15 minutes, 16 to 96 kHz.

## Try an edit

1. Select a sustained vowel and play the range. Check Vocals and Backing for separation artifacts.
2. Choose Vocal glide, set the target notes and start with a gentle pull. Click Apply and audition. The first playback after a change waits for a render.
3. Compare A (original) with B (edited) in the editor. In the production assistant, A keeps all other accepted edits and B adds the selected suggestion. Press Ctrl+Z to undo and Ctrl+Y to redo.

## Edit and save

- Click the overview to navigate. Drag it or Ctrl+drag in the pitch view for a selection. The In and Out boxes use source seconds. Use the mouse wheel to pan, Ctrl+wheel to zoom, Shift+wheel to pan vertically and Alt+wheel to change vertical zoom.
- Keys 1 through 4 select Main, Pitch, Time and Split. Drag a note vertically to transpose, holding Alt for fine control. Shift+click adds notes to a selection for Correct Pitch. Split a long note before changing only its ending. Note shifts are capped at six semitones.
- Drag a note edge to change duration from the original start. Stretch phrase changes the full stereo interval. Stretch is limited to 68% through 150%. Insert a pause inserts silence at In on both channels, with short fades and a corresponding shift of all later audio. Nudge vocal moves the voice independently by up to half a second. Include consonants and leave room at the destination.
- Vocal glide, Tune to scale and Vibrato depth work best on single sung vowels. Vibrato depth at 100% leaves variation unchanged. Energized adds presence and saturation. Subdued lowers brightness and level. Ethereal adds a reverb tail. These are signal treatments and cannot perform a different emotion or recover an obscured lead from a choir.
- Purple ticks on the waveform show applied edits. Click an edit to review it. Apply again adds a pass. The grid uses original time even after a stretch. Note changes precede phrase operations, followed by synchronized time changes. Overlapping time edits are rejected. The guide shows pitch targets. It does not reanalyze the finished audio.
- Ctrl+S saves an .ovp project with the source location, checksums, detected notes, edits and master settings. Keep the audio and any linked stem at their original locations. Ctrl+Shift+O reopens the project. Undo history is local to the current editing session.
- Ctrl+E exports a new 24-bit stereo WAV or FLAC. Use a fresh filename. Constant gain defaults to a -14 LUFS target with a -1.5 dBTP ceiling and 0.1 dB of extra margin. The ceiling takes priority, so a dynamic song can export quieter. The file is measured again. Turning mastering off exports the raw edit if it will not clip. There is no limiter or multiband compression.
- File > Export note guide MIDI writes selected note centers, or all when none are selected. It is a rough guide. Check the detected notes by ear.

## Moving from OpenVocal

Existing installations keep working. For a fresh checkout alongside an existing copy, run the following in PowerShell.

```powershell
git clone https://github.com/KillrBee/PhraseLab-Studio.git
cd PhraseLab-Studio
.\Start-OpenVocal.cmd
```

Local tutorial files, cue sheets and recordings are distributed separately. If you use custom cues, keep the same cues when resuming a review. A change to the suggested time range can make a previously saved decision appear pending. Check the edit list before applying a similar change again.

## Implementation and tests

The desktop uses PyQt6 with sounddevice output, local ONNX separation, Praat pitch tracking and overlap-add vocal editing, FFmpeg Rubber Band linked stereo stretch and EBU R128 analysis. Pitch processing changes the center component of the vocal and preserves stereo difference. The editor caches rendered audio for playback. The Rust prototype remains for reference. CPU mode requires neither Rust nor CUDA. It does not provide polyphonic note separation, an independent formant editor, live tracking effects or a DAW plug-in.

Run these commands in PowerShell from the root of this repository.

```powershell
.\Start-OpenVocal.cmd --setup
$python = "$env:TEMP\OpenVocalWin\Scripts\python.exe"
uv pip install --python $python pytest
$env:PYTHONPATH = "src"
& $python -m pytest -q -p no:cacheprovider tests
```

The automated tests use synthetic audio. Personal demo recordings, session files and listening notes stay outside Git.

## License

The source code is available under the [MIT License](LICENSE).
