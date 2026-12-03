# Install plume

There are two ways in, and they are equal. Pick the one that fits you.

- **The app**: download, open, press Start. For players who want an app to
  open. On Mac, Windows and Linux it opens in a browser tab for now.
- **The command line**: one install line from a copy of the source. For agents,
  scripts and anyone who lives in a terminal.

The app carries the command line inside it too. Route 2 gives you nearly the
same plume when you install the extras it names below. The app carries no
ffmpeg, so "Add a video" there needs one already on the computer. Route 2
brings its own.

## What has been tried

A real Start, with a real mic, has been pressed on one Mac. No packaged build
(the `.dmg`, the Windows `.zip` or the Linux `.tar.gz`) has had a real Start
yet. The packaged builds pass an automatic self-check on build machines, which
opens no audio device. If you press Start on one, please tell us how it went
in an issue.

## Route 1: the app

Downloads live on the GitHub Releases page once a release exists:
<https://github.com/cyborg-garden/plume-music/releases>

Each download has a `.sha256` file next to it, if you want to check it.

### Mac

Pick the `.dmg` for your Mac: `macos-arm64` for Apple Silicon (M1 or later),
`macos-intel` for an Intel Mac. The Apple menu > **About This Mac** says which.

1. Download the `.dmg` and open it.
2. Drag **Plume** onto the **Applications** link in the same window.
3. Open Plume from Applications.

Plume is signed ad hoc. It has no Apple Developer ID, so the first open is
blocked by macOS. To get past it, once:

1. Try to open Plume. macOS says it cannot check it. Click **Done**.
2. Go to **System Settings > Privacy & Security**, scroll down and click
   **Open Anyway** next to Plume.
3. Open Plume again and confirm.

On macOS 14 and older, right-click (or Control-click) Plume in Applications and
choose **Open** also works. From macOS 15 on it does not, so use Open Anyway.

The first time you press Start, macOS asks if Plume may use the microphone.
Say yes, or plume cannot hear you. You can change this later in **System
Settings > Privacy & Security > Microphone**.

### Windows (64-bit)

1. Download the `.zip` and unpack it into a folder you keep.
2. Double-click **Plume.exe** to open the app.

Windows SmartScreen may say it protected your PC, because the app is not
signed. Click **More info**, then **Run anyway**.

The folder holds two programs:

- `Plume.exe` is the app. It has no console window.
- `plume-cli.exe` is the command line, for a terminal: `plume-cli.exe make "..."`.

### Linux (x64)

1. Download the `.tar.gz` and unpack it: `tar xzf plume-*-linux-x64.tar.gz`
2. Run `./plume` in the unpacked folder with no arguments to open the app.
   With arguments it is the command line: `./plume make "..."`.

PortAudio and libsndfile are inside the archive, so you do not install them.
You do need a working sound system. The bundled PortAudio reaches your sound
card through ALSA, which PipeWire and PulseAudio desktops usually provide too.

## Route 2: the command line

This is the route for agents and the command line. It needs Python 3.12 and
[uv](https://docs.astral.sh/uv/), and runs from a copy of the source:

```bash
git clone https://github.com/cyborg-garden/plume-music && cd plume-music
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .
```

Without uv, plain Python works too:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e .
```

That installs what offline rendering needs. To add what the app carries,
install the extras too:

```bash
uv pip install --python .venv/bin/python -e '.[play,midi,notes]'
```

Or with plain pip: `.venv/bin/pip install -e '.[play,midi,notes]'`.

`play` plays live and hears a mic, `midi` sends and reads MIDI, and `notes`
reads the key from transcribed notes.

Then `.venv/bin/plume` is the command. The [README](../README.md) shows a
first take, and [agents.md](agents.md) shows how a coding agent drives plume.

## Checking it works

`plume doctor` (or `plume-cli.exe doctor`, or `./plume doctor`) reports what
plume can find on your machine. It makes no sound.
