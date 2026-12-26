# muser-singer

[中文](README.zh-CN.md)

Sing with your own voice: chant the lyrics **on one flat pitch**, one syllable per beat (you do not need to be able to sing), and some ten minutes of that train a small model of your voice, which then sings the score of a [muser](https://github.com/muser-audio/muser) project.

Experimental code (plain Python); the method is still changing. Once it settles, inference moves into muser's engine.

## The quick way: read the lyrics once

Method `base`, new: it starts from a [base model](https://huggingface.co/muser-audio/muser-singer-base-zh-15m) that learned Mandarin from 218 people reading aloud, so all it needs from you is your voice. How it works and what was measured: [technical report](docs/read-once-sing.md) (Chinese).

```
pip install -r requirements.txt
muser singer prep me song.muser.json --pitches C4                       # the lines to read, once each, at about the height you want to sing
muser singer record me --for song.muser.json --open                     # one syllable a beat
muser singer align me
python3 trainer.py me --method base                                     # training: about 17 minutes on an M4 Pro. The base model is downloaded the first time
python3 sing.py me song.muser.json --method base -o vocal.wav           # singing: the vocal alone; no GPU, about 8 s for a 157-second song
python3 mix.py  me song.muser.json --method base --tracks 歌声 -o song.wav   # with the accompaniment (歌声 = the sung track's name)

python3 trainer.py me --method base --resume                            # a new song later: read it once, go on from the last model
python3 sing.py me song.muser.json --method base --transpose -12 -o low.wav  # an octave lower
```

It cannot sing inside muser yet (`yssinger:` takes `ddsp` models only): render the vocal, or use `mix.py`. Tested so far on one male voice.

## How it works

1. **Record.** A page in the browser prompts the lyrics line by line with a click and a reference pitch; you chant on that pitch, a syllable per beat. The same lines are chanted on a few pitches.
2. **Align.** Every syllable is located in the recording (where it starts, how long its consonant is) automatically.
3. **Train.** A small network learns what this syllable, at this place in it, on this pitch, sounds like. Its input contains no audio, only what follows from lyrics and score, so it can sing a score it has never seen.
4. **Sing.** Reads the sung track of a muser project and renders the vocal; `mix.py` renders it with the accompaniment.

A new song does not need training from scratch: continue the existing model for some ten minutes (`--resume --focus`).

## Four methods

Chosen with `--method` for training and singing; each keeps its own model file, so they can live side by side.

| Method | How the sound is made | Model | Character |
|---|---|---|---|
| `mel` (default) | the network predicts a 128-band mel spectrogram; a singing vocoder (chiaki) turns it into sound, and is given the pitch directly | `mel.pt` 11 MB + the vocoder 57 MB (shared by all singers) | the best sounding and the clearest diction; somewhat breathy and hoarse. 44.1 kHz. Fastest to train |
| `ddsp` | the network predicts a vocal-tract envelope and breath noise; the sound is computed: a bank of harmonics plus filtered noise | `model.pt` 4 MB | depends on no other model, smallest; rougher. 32 kHz |
| `base` | starts from a **base model** (218 people reading aloud, 15 M parameters) and adapts it to you; the network predicts WORLD parameters, unvoiced consonants are cut from your own recordings | `base.safetensors` 31 MB, complete in itself | the least to record: **reading one song's lyrics once** is enough to sing it. 32 kHz |
| `ddsp-gan` | `ddsp` followed by a tiny refiner network, trained with discriminators | `model_gan.pt` 4.5 MB | experimental: closer to the recordings when re-singing them, no audible gain when singing a score; trains at less than half the speed |

## Install

```
pip install -r requirements.txt        # numpy scipy torch onnxruntime matplotlib pyworld-prebuilt safetensors
```

Also `ffmpeg`, and `muser` on the PATH (for `mix.py` and the guide vocal). Training uses MPS on Apple silicon; pass `--device cpu` or `cuda` elsewhere.

The base model for `base` is downloaded the first time it is used (151 MB, into `~/Music/singer-base/`) from [Hugging Face](https://huggingface.co/muser-audio/muser-singer-base-zh-15m), or [ModelScope](https://modelscope.cn/models/cloudbeer/muser-singer-base-zh-15m) if that is out of reach or slow; `MUSER_SINGER_BASE` points to a copy of your own.

**The vocoder for `mel` is not in this repository.** Download it into `~/Music/singer-vocoders/` (or point `MUSER_SINGER_VOCODERS` somewhere else):

| File | From | Into | Licence |
|---|---|---|---|
| `chiaki_vocoder_2026.12.1.onnx` (57 MB, required) | https://huggingface.co/chiakic/chiaki-vocoder/resolve/main/chiaki_vocoder_2026.12.1.onnx | `<vocoders>/chiaki_vocoder_2026.12.1/` | Apache-2.0 |
| `bigvgan_generator.pt` (489 MB, only for comparisons) | https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/resolve/main/bigvgan_generator.pt (and `config.json` next to it) | `<vocoders>/bigvgan_v2_44khz_128band_512x/`; its code (`bigvgan.py` ...) into `<vocoders>/code/bigvgan/` | MIT |

chiaki is a singing vocoder (NSF-HiFiGAN: mel + f0 to waveform) trained from scratch by [Chiaki.C](https://huggingface.co/chiakic/chiaki-vocoder); its weights may be used commercially.

## Use

Everything of a singer lives in `~/Music/singers/<name>/` (recordings, labels, models).

```
# 1-3 recording and preparation happen in muser (from muser 0.9). The easy way: muser studio song.muser.json, the Singer page:
#     choose a singer, add the song's lines, chant them one by one (every take's noise level and alignment shown at once),
#     look at every take on the Check tab, press Start on the Train tab. The same from the command line (for agents):
muser singer prep <name> song.muser.json --pitches C#3,E3,A3,C4,E4   # the lines to record (repeat for more songs)
muser singer record <name> --for song.muser.json --open              # the recording page
muser singer align <name>                                            # where every syllable is, and the pitch; writes align.json, feats/, stats.json
muser singer train <name> --method ddsp                              # align + step 4 below + export (muser must find this repository: put it in ~/muser-singer or set MUSER_SINGER_HOME)

# 4 train (the first time). It first reads what muser aligned (feats.py)
python3 trainer.py <name> --method mel --steps 12000
#   a new song later: continue, 60% of the time on the new song
python3 trainer.py <name> --method mel --resume --focus <part of the project file name>:0.6 --steps 3000

#   or adapt the base model: record each line once, at about the height you want to sing (muser singer prep <name> song.muser.json --pitches C4)
python3 trainer.py <name> --method base                              # 3000 steps, about 17 minutes on an M4 Pro
python3 trainer.py <name> --method base --resume                     # a new song later: read it once, go on from the last model

# 5 sing
python3 sing.py <name> song.muser.json --method mel -o vocal.wav     # the vocal alone
# inside muser (ddsp only): export one file, then put "instrument": "yssinger:<name>" on the track
python3 export.py <name>                                             # writes singer.muser-singer (4 MB) into the singer's folder
python3 mix.py  <name> song.muser.json --method mel -o song.wav      # replaces the project's sung tracks and renders with the accompaniment
```

**How much to record.** Every line once per pitch; start with three pitches (low, middle, high), five are safer. A song of three and a half minutes is about 25 lines, five minutes per pitch. The page reports a signal-to-noise ratio for every take: green passes, red is to be redone. The microphone on a pair of wired earphones is enough, a fist away from the mouth.

**An optional layer: singing the melody.** Switch the page to "sing the melody", listen to the guide vocal, then record; a line can be transposed, and any number of lines will do. No method uses these takes unless trained with `--with-sung` (then the vibrato rate and depth and the onset glide of what it sings are also taken from them).

## Measured

One singer, two songs, **chanted takes only**: 165 lines, 1386 syllables, 19.9 minutes of chanting (in training every line also comes sped up 1.5x and 2.2x: 48 minutes in all). The three methods were trained from scratch on the same data, one after another (Apple M4 Pro, MPS; `tools/retrain_all.sh`).

| | `mel` | `ddsp` | `ddsp-gan` |
|---|---|---|---|
| Steps | 12000 | 16000 | 5000 more on the `ddsp` model |
| Training time | 27 min (1615 s) | 56 min (3358 s) | 43 min (2572 s); 99 min with `ddsp` |
| Per step | 0.13 s | 0.21 s | 0.51 s |
| Network parameters | 2.72 M | 1.07 M | 1.07 M + a 44 k refiner (1.11 M of discriminators, training only) |
| Model file | 10.9 MB (plus the shared 57 MB vocoder) | 4.3 MB | 4.5 MB |
| Re-singing the recordings, spectral difference: song 2 on C#3 / A3, song 1 on C4 | 2.6 / 3.1 / 2.6 dB (the vocoder's own ceiling: 2.3 / 2.8 / 2.3) | 3.4 / 3.5 / 3.1 dB | 3.8 / 3.9 / 3.5 dB |
| Singing 58 s of vocal (model loading included, CPU) | 9.4 s | 2.5 s | 3.1 s |
| Output sample rate | 44.1 kHz | 32 kHz | 32 kHz |

"Re-singing": the model sings a recorded line with that line's own timing and pitch and is compared with the recording (third-octave bands, frame by frame; lower is closer).

Also:
- Continuing for a new song: `ddsp` 3000 steps in 12 minutes comes out about as close as an hour from scratch; `mel` 3000 steps in 7 minutes takes the new song from 6.2 to 3.6 dB (3.1 from scratch). The old song is not harmed in either.
- Trained on one song only, another song (half of its syllables never recorded) is intelligible; after recording it too, the diction is clearly better.
- None of these numbers measure how good it sounds: the listener found `mel` the best sounding with the clearest diction and `ddsp` and `ddsp-gan` about the same, while `ddsp-gan` has the largest spectral difference. What was heard is recorded in `docs/` (Chinese).

## Known limits

- `mel`: breathy and hoarse (the spectrogram is regressed directly and comes out blurred). On pitches that were not recorded it stays clean by telling the network the nearest recorded pitch and giving the real pitch to the vocoder only (`--no-snap` turns that off).
- `ddsp`: the roughness comes from the network not fitting each line tightly (trained on a single line it is very close to the recording), not from the formula, and grows with the amount of data.
- It learns the chanting voice; no dynamics; the pitch curve is drawn by rules (glides, vibrato, a slight wander).
- The chiaki vocoder was trained mostly on a female voice; low male voices are reproduced less closely (it may be fine-tuned on your own recordings).
- Mandarin pinyin only; projects with a constant tempo and notes written directly in clips.

## Files

| | |
|---|---|
| (in muser) | the lines to record, the recording page, the guide vocal, alignment: `muser singer prep / record / align`, the Singer page of muser studio |
| `feats.py` `export.py` | reading muser's alignment (`align.json` → the `feats/*.npz` training reads); exporting a ddsp model for muser (`singer.muser-singer`) |
| `trainer.py` | the one entry for training (choose the method) |
| `train.py` `model.py` `disc.py` | `ddsp` / `ddsp-gan`: training, the network and the synthesis formula, refiner and discriminators |
| `meltrain.py` `melmodel.py` `vocode.py` `melfilter.py` | `mel`: training, the network, the vocoders, the mel filterbank |
| `basetrain.py` `basemodel.py` `basesing.py` | `base`: adapting the base model, the network with WORLD analysis and synthesis, singing |
| `sing.py` `melsing.py` `mix.py` | singing (the vocal alone), rendering with the accompaniment |
| `tools/` | checks and diagnostics: `holdout.py`, `meleval.py` (hold some takes out of training and measure the gap), `ganeval.py`, `diag.py`, `oracle.py`, `alplot.py` (plot the alignment), `retrain_all.sh` (train the three methods from scratch, timed) |
| `examples/` | the demo song 替我唱 (Sing for me) as muser projects, full and short: the sung track is written for muser's built-in tenor; `mix.py` replaces it with yours |
| `score.py` `common.py` | reading muser projects, shared code |
| `docs/` | how it works and the record of the experiments (Chinese) |

Models, vocoders and recordings are not in the repository.

## Try the demo song

```
muser singer prep <name> examples/tiwochang-short.muser.json --pitches E3,A3,E4     # 11 lines, once on each of three pitches, about 7 minutes
muser singer record <name> --for examples/tiwochang-short.muser.json --open         # record
muser singer align <name>
python3 trainer.py <name> --method mel --steps 6000
python3 mix.py <name> examples/tiwochang-short.muser.json --method mel -o tiwochang.wav
```

The accompaniment's instruments are in [muser-yinse](https://github.com/muser-audio/muser-yinse) (point `MUSER_YINSE_PATH` at it).

## Licence

Code: MIT or Apache-2.0, at your option (as muser). The demo song 替我唱 (words, music and arrangement: 克劳德·肥波) comes under the same terms.
The base model has its own page and licence (Apache-2.0, trained on AISHELL-3); adapt it only to your own voice or to a voice whose owner has agreed.
The vocoders are not in the repository and have their own licences: Chiaki-Vocoder is Apache-2.0 (© Chiaki.C; keep its LICENSE and NOTICE.txt when you use it); BigVGAN is MIT (NVIDIA).
Your recordings and the models trained on them are yours.
