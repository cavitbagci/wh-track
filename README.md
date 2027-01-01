<p align="center"><img src="assets/logo.svg" width="128" alt="wh-track logo"></p>

# wh-track

A webcam head tracker that feeds DCS World and other sims through [opentrack](https://github.com/opentrack/opentrack). It is built to stay steady in poor light and to keep the view from jumping when it loses your face.

## How it works

`camera → denoising → face detection → head pose → adaptive filter → UDP → opentrack → game`

- Uses the head pose models that ship with opentrack instead of facial landmarks. The models are not in this repository; they are read from your opentrack installation.
- Mixes the colour channels by how noisy each one is, instead of using a fixed greyscale.
- Brightens dark frames before looking for a face.
- The filter measures the noise itself: calm while you hold still, quick when you move. A still head locks the view completely.
- If your face is lost, the view stays where it is and blends back smoothly when you return.

The video never leaves your computer. Only six numbers (position and rotation) are sent to opentrack.

## Download

Get `wh-track.exe` from the [latest release](https://github.com/cavitbagci/wh-track/releases/latest) and run it. There is no installer and Python is not needed, but **opentrack must be installed**. Settings are saved next to the `.exe`, so keep it in a folder of its own.

The file is not code-signed, so Windows may show a warning the first time: *More info → Run anyway*.

## Requirements

- Windows 10/11
- opentrack 2026.1.0 in `C:\Program Files (x86)\opentrack` (if it is elsewhere, change `model_dir` in `config.toml`)
- A camera that delivers 640x480 (tested with a PS3 Eye)

## Usage

1. Open `wh-track.exe` and check that a green box follows your face.
2. In opentrack, choose **UDP over network** (port 4242) as the input and press Start.
3. Look straight ahead and press opentrack's center key.

The interface is in Turkish:

| Control | Meaning |
|---|---|
| Durdur / Başlat | Stop / Start |
| Ortala | Center |
| Test kaydı (40 sn) | Record a 40-second test clip |
| Önizleme | Preview |
| Dururken yumuşatma | Smoothing at rest: raise it if the view trembles |
| Harekette tepki | Response in motion: raise it if the view lags behind |
| Dururken kilit | Still lock: raise it if the view wanders while you hold still, lower it if small movements feel sticky (0 = off) |

Settings are written to `config.toml` when you close the window.

To generate a ready-made opentrack profile: `python make_profile.py wh-track.ini`

## Building

Requires [uv](https://docs.astral.sh/uv/).

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

This creates `wh-track.exe` in the project folder.

## Tests and benchmarks

```powershell
python -m pytest
python bench.py <recording.avi>
```

The tests use a computer-drawn head with known angles. Test clips are saved to `%USERPROFILE%\.wh-track\kayitlar` and stay on your computer.

## Credits

The head pose models and axis conventions come from opentrack's NeuralNet tracker.
