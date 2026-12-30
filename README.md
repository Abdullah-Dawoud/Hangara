<h1 align="center">Hangara · حنجرة</h1>

<p align="center">
  <b>An Egyptian Arabic voice and sound studio that runs offline, made for AI agents to direct.</b><br>
  Characters, feelings and sound effects from one small script. No graphics card, no internet, no Python to install.
</p>

<p align="center">
  <a href="https://github.com/Abdullah-Dawoud/Hangara/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/Abdullah-Dawoud/Hangara?label=release&color=5b7cfa"></a>
  <img alt="Windows 64-bit" src="https://img.shields.io/badge/runs%20on-Windows%2064--bit-555">
  <img alt="Works offline" src="https://img.shields.io/badge/internet-not%20needed-2ea44f">
  <img alt="MCP" src="https://img.shields.io/badge/connects%20by-MCP%20%7C%20HTTP%20%7C%20command%20line-8a63d2">
</p>

<p align="center">
  <a href="#install"><b>Install</b></a> ·
  <a href="#write-a-scene">Write a scene</a> ·
  <a href="#direct-the-voice">Direct the voice</a> ·
  <a href="#connect-an-ai">Connect an AI</a> ·
  <a href="اقرأني.txt">بالعربي</a>
</p>

![The example scene: three speakers, their mouth movement and a door slam on one timeline](docs/timeline.svg)

The picture above is the real output of [`script.json`](script.json). **[Listen to it](https://github.com/Abdullah-Dawoud/Hangara/raw/main/docs/sample.mp3)** (12 seconds).

## What it does

- **Speaks Egyptian Arabic**, and says English words inside an Arabic line in the same voice. Whole lines can also be in English, French, Spanish or Italian.
- **Has characters.** `karim`, `nour`, `ziad`, `hakim`, `teta` and `tota` are ready. Describe a new person once and call them by name.
- **Acts.** Sixteen feelings, mixed or changing inside a line, with laughs, sighs and pauses where you ask for them.
- **Makes the sound effects.** 270 recorded sounds, described in plain words, in English or Egyptian.
- **Is ready for picture.** Every render comes with a timeline of syllables, phones, mouth, brows and effects, so an animation engine can follow the voice.

## Install

1. Download **`Hangara-Portable-win64.zip`** from the [latest release](https://github.com/Abdullah-Dawoud/Hangara/releases/latest) and extract it anywhere.
2. Double-click **`1-TEST.bat`**. The first run takes about a minute, then the sound plays.

Python and everything it needs are already in the zip.

> [!NOTE]
> This repository holds the engine without the 1 GB `python` folder. If you clone it, copy `python` from the release zip into the project folder.

## Write a scene

```json
{
  "items": [
    {"who": "karim", "say": "[sigh] اليوم كان طويل أوي.", "to": "nour"},
    {"fx": "door slam", "at": "+0.4"},
    {"who": "nour", "say": "[crying] سيبني لوحدي.", "at": "+0.3"}
  ]
}
```

```bat
python\python.exe -W ignore engine\code\studio.py script.json out
```

| File in `out` | What it is |
| --- | --- |
| `mix.wav` | Everything together |
| `voice.wav` | Speech only |
| `effects.wav` | Effects only |
| `timeline.json` | When each line, syllable and effect happens, and how the mouth and brows move |

`at` places an item: `1.5` is a second on the timeline, `"+0.4"` is after the previous line, `"-0.2"` overlaps it.

## Direct the voice

Write directions in square brackets inside the line, in English or Egyptian:

```text
[حزين] كان نفسي أشوفه. [pause 0.5] [بتعيط جدا] بس مالحقتش. [تنهيدة] [عادي] خلاص.
```

| | Examples |
| --- | --- |
| Feelings | `[happy]` `[sad]` `[angry]` `[scared]` `[tender]` `[sarcastic]` `[tired]` `[proud]` `[begging]` `[whisper]` |
| Strength | `[slightly angry]` `[very sad]` `[sad 0.5]` |
| Sounds | `[laugh]` `[chuckle]` `[sigh]` `[gasp]` `[sob]` |
| Pace | `[pause 1]` `[fast]` `[slow]` |

Without brackets the voice stays plain and natural.

## Connect an AI

**MCP.** Run `2-CONNECT-AI.bat`. It writes `mcp.json`; paste its contents into the MCP settings of your AI app. The agent gets one tool, `studio`, whose description teaches it the whole language.

**HTTP.** Run `3-SERVER.bat` for a local service at `http://127.0.0.1:8123` that answers the basic ElevenLabs calls, so a program that already speaks to ElevenLabs only needs a new address:

```text
GET  /v1/voices
POST /v1/text-to-speech/{voice}
POST /v1/sound-generation
POST /studio
```

It listens on your computer only.

## Good to know

- Windows 64-bit only for now.
- The voice is still being improved. Some words may need harakat, and some feelings are stronger than others.
- To hear how a line will be pronounced before rendering it, an agent can call the tool with `rehearse: true`.

## Credits and licences

Hangara stands on open models, dictionaries and recordings. **[THIRD_PARTY.md](THIRD_PARTY.md)** lists each one with its licence. The pronunciation dictionary in `engine/open/espeak-arz` is GPL-3.0, so that part must stay open in anything you distribute.
