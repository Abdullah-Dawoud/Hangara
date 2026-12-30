# What is inside, and who made it

Hangara builds on open work. This page lists the parts that ship with it, as recorded in the source files. Each part keeps its own licence.

| Part | Where | Origin | Licence |
| --- | --- | --- | --- |
| Pronunciation dictionary and rules | `engine/open/espeak-arz` | An Egyptian Arabic fork of [eSpeak NG](https://github.com/espeak-ng/espeak-ng) | GPL-3.0 (`COPYING`), with parts under Apache-2.0, BSD-2-Clause and the Unicode licence |
| Text front end | `engine/open/tiny-voca-neural-egyptian-code-switching` | Tiny Voca neural Egyptian code-switching model | Apache-2.0 (`LICENSE`), plus the CMUdict and homograph data licences in `phonemizer/` |
| Voice model | `engine/open/hangara8.bin`, `engine/open/kemetone` | Built from KemeTone, Nabra-82M and [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Apache-2.0 |
| Reader for other languages | `engine/open/tongues.bin` | Kokoro-82M | Apache-2.0 |
| Movement of feelings | `engine/open/soul.npz` | Measured from the EMNS corpus | Apache-2.0 |
| Movement of phrases | `engine/open/ruh.npz` | Measured from phrases generated with VoxCPM2 | Apache-2.0 |
| Laughs, sighs, sobs | `engine/open/nafas.bin` | Single clips from Freesound, through FSD50K | CC0 |
| Sound effects | `engine/data/nature` | 553 Freesound and 79 Wikimedia Commons recordings | CC0 or public domain |

The title, author and page of every sound effect source are in [`engine/data/nature/index.json`](engine/data/nature/index.json).

Some training and measuring scripts in `engine/code` refer to the ArzEn speech corpus (Hamed, Vu, Abdennadher, LREC 2020, CC BY-SA 4.0). The corpus itself is not included.

The release zip also contains Python 3.12 and its packages (PyTorch, NumPy, SciPy, Transformers, Kokoro and others). Their licences are in `python/LICENSE.txt` and in each package's `.dist-info` folder.
