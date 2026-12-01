# Packaging Plume as an app

How Plume ships as a double-click app on Mac, Windows and Linux, and why.

The answers here come from a throwaway build that froze Plume and ran it in CI
on four runners: Mac on Apple Silicon, Intel Mac, Windows and Linux. The ffmpeg
licence finding comes from a check of the `imageio-ffmpeg` wheels. Where a
number was measured, this page gives it. Where something was not measured, or
was measured only with a stand-in, this page says so.

Status: decided, except where marked **Default**. A default is the recommended
answer. It holds until the owner picks something else. Money, publishing and
anything audible are never defaults: they wait for an explicit yes.

## The short version

- PyInstaller, one-folder build. It starts a simulated take from inside the
  bundle on all four runners.
- The shell is the default browser plus an in-page Quit on Windows and Linux.
  The Mac app carries pywebview and opens in a window of its own. It passed all
  8 window checks on a Mac runner, including as a frozen, signed build.
- Bundles are 164 to 329 MB unpacked. That is larger than first estimated.
  The top of that range includes ffmpeg, which v1 leaves out, so v1 ships in
  the 164 to 249 MB range.
- Inside a Mac `.app`, the page server takes 35 seconds to come up unless the
  server skips one name lookup. The fix is known and small, and is not in
  `gui.py` yet.
- The bundled ffmpeg must not ship: every build of it is GPL, and the Intel Mac
  one is marked unredistributable.
- On a Linux CI runner, the sound library does not load without a sound server.

## Decisions

| Question | Answer |
|---|---|
| Bundler | PyInstaller, one-folder only. |
| Shell | Browser plus in-page Quit on Windows and Linux. A pywebview window on Mac. |
| Extras | `play`, `midi` and `notes` are in. Voice is out. The bundled ffmpeg is out, for licence reasons. |
| Formats | Mac `.dmg`. Windows `.zip`. Linux `.tar.gz`. Installers are a stretch goal. |
| Paths | Nothing moves in v1. |
| CLI for agents | The uv install. The app installs no command. |
| Mic permission | A usage string in `Info.plist`, plus the audio-input entitlement. |
| Signing | Hardened runtime, ad-hoc signed, with no Developer ID certificate (**Default**). |
| Cold start | About 1 to 2 seconds to the page server answering, outside a `.app`. |
| Identity | "Plume", `garden.cyborg.plume`, the stone icon (**Default**). |
| Update check | None in v1. |
| Size | 164 to 249 MB unpacked without ffmpeg, 217 to 329 MB with it. |

The sections below give the evidence for each.

## Bundler: PyInstaller, one-folder

The one-folder build works on every runner. Briefcase, the fallback, was not
needed.

| Runner | Build | Simulated take in the bundle | Every lazy import | Self-test |
|---|---|---|---|---|
| Mac, Apple Silicon | pass | pass | pass | 18 of 18 |
| Mac, Intel | pass | pass | pass | 18 of 18 |
| Windows | pass | pass | pass | 18 of 18 |
| Linux | pass | pass | pass, with a sound server | 18 of 18, with a sound server |

What the self-test covers:

- Every `plume.*` module imports by name, as the CLI imports them.
- The data folders are found: styles, samples, page files and fonts, guide pages,
  and the pitch model. The pitch model runs.
- A simulated take runs `make`, `render` and `simlead`, each started as a
  detached child the way the page starts one. It writes a mix and a decisions
  file. No sound device is opened.
- A child started the way the page starts one runs the frozen program. The
  child leads its own process group, so the Windows stop path still works.
- The stop signal reaches a detached frozen child: SIGINT on Mac and Linux,
  SIGBREAK on Windows.
- The page server answers inside the bundle: token login, cookie flags, every
  static file, the guide, and the Host, Origin and Sec-Fetch-Site refusals.

One-file mode is out. It is likely to break the child's process group on
Windows. That is not tested.

The throwaway build ran on code from before `plume.childproc` existed. It
proved the frozen child path with a launcher hack of its own, not with
`childproc`. `plume.childproc` gives the child command for both an install and a
frozen build, but its frozen path has only run in a simulated layout. It has not
yet run inside a real bundle. The release build must check it there.

### What the build spec must collect

1. Every `plume` submodule. Plume imports its own modules by name.
2. `mido.backends.rtmidi` and `rtmidi`. mido loads its backend by name.
3. The data folders listed above.
4. Leave `pytest` out. When pytest is loaded, the page refuses real children.
5. Leave `imageio-ffmpeg` out. It is a core dependency, so a freeze collects it
   and its GPL ffmpeg binary unless the spec excludes it. See Extras.
6. Linux only: the system `libportaudio.so.2`, plus a runtime hook so
   sounddevice finds it. The sounddevice wheel carries PortAudio on Mac and
   Windows only. The soundfile wheel carries libsndfile on all three.

PyInstaller warns that three hidden imports are missing (`pycparser.lextab`,
`pycparser.yacctab`, `scipy.special._cdflib`). These warnings are harmless.
Everything runs.

### Build Python and wheels

- Build on Python 3.12. python-rtmidi has no Intel Mac wheel for Python 3.13.
- Every wheel exists for Intel Mac on Python 3.11 and 3.12.
- The Intel Mac build gets onnxruntime 1.23.2, which needs macOS 13 or later.
  Apple Silicon gets a newer onnxruntime. `packaging/constraints.txt` pins both.
- pywebview depends on `proxy_tools`, which ships no wheel. The Mac build
  installs wheels only, except for `proxy-tools`, which builds from its
  pure-Python source (`--no-binary proxy-tools`). `packaging/check_wheels.py`
  names it as the one exception.
- The Mac build refuses to build without pywebview and its Cocoa backend
  (`plume_entry.window_modules`), and the release self-check
  (`--expect-window`) fails unless they import inside the app.

## Shell: browser first, then a Mac window

Step 1, on every system: the app opens the page in the default browser. The page
gets a Quit button.

On Windows, `Plume.exe` starts `plume-cli.exe` in a console with no window and
passes its own pid in `PLUME_LAUNCHER_PID`. `plume app` watches that process and
quits the way Quit does once it is gone, so ending `Plume.exe` or a crash of it
stops the bridge and any take. A link no browser took is shown in a message box,
since that console's output goes nowhere.

Step 2, on Mac: a pywebview window (WKWebView), with no app bridge. The window
gets no `js_api`, so the page reaches Plume over HTTP only. pywebview still adds
its own message channel to each page, and it calls no Plume code. The window
stays on the bridge's own origin: `OPEN_EXTERNAL_LINKS_IN_BROWSER` is set
explicitly, so a link that opens a new window goes to the default browser, and a
page from anywhere else is replaced with a fresh link to Plume's page. The
window check ran three ways on a Mac runner: plain, with storage kept on disk,
and frozen and signed. Each run gave the same result.

| Checklist item | Result |
|---|---|
| One-time token becomes a login cookie | pass. No token in the address. Script cannot read the cookie. |
| API request with the login cookie and the page key | pass. The take list answers 200 and names the take. |
| Host, Origin and Sec-Fetch-Site checks | pass. No request refused. |
| File upload for "Add a video" | pass for the upload itself. |
| Saving `mix.wav` | pass. The server writes the file. No browser download is involved. |
| Audio playback | pass, muted. Range requests answer 206 and the playhead moves. |
| Reveal folder | pass. The server makes the call, not the window. |
| No app bridge | pass. |

The window came up and finished every check in about 7 seconds.

The page's content policy refuses `eval`, so Python cannot run script in the
page. The shell does not need to.

Not yet checked in the window, because these need a person at the machine: the
file chooser, playback with sound, window close and quit, and a real Start.

Step 2 ships only after a security pass on the packaged window.

## Extras

| Extra | In the app | Why |
|---|---|---|
| `play` | yes | Live input and output. |
| `midi` | yes | MIDI in and out. |
| `notes` | yes | Reads the key from transcribed notes. |
| `voice` | no | Speech models are large and slow to load. Voice stays in the uv install. |
| ffmpeg (`imageio-ffmpeg`) | no | Licence. It also adds 49 to 88 MB. |

Every ffmpeg binary that `imageio-ffmpeg` 0.6.0 carries is a GPL build. The
Intel Mac one is also built with nonfree parts and labels itself
"unredistributable". It must not ship inside the app. This is not a taste call.
The only other ways to give the app ffmpeg are an LGPL build shipped on purpose,
or the ffmpeg the user has on the PATH.

Without ffmpeg, only "Add a video" stops working. The page then shows its
no-tool message. Everything else passes the self-test. A double-clicked Mac app
gets a short system PATH, so an ffmpeg the user installed is unlikely to be
found. That is reasoned from the code, not tested.

onnxruntime is the largest single item: 78.6 MB on Apple Silicon, for a 230 kB
model. Leaving `notes` out would bring the Mac app to about 90 MB without
ffmpeg. That is an estimate, not a build. It changes how the key is read, so it
is a musical decision and stays open.

## Size

Unpacked folder, in MB:

| Runner | With ffmpeg | Without ffmpeg | ffmpeg's share |
|---|---|---|---|
| Mac, Apple Silicon | 217.1 | 168.0 | 49 |
| Mac, Intel | 240.9 | 164.3 | 77 |
| Windows | 278.1 | 190.4 | 88 |
| Linux | 329.0 | 249.1 | 80 |

- The first estimate was 110 to 150 MB with ffmpeg. The measured range is 164
  to 329 MB.
- v1 leaves ffmpeg out, so the app is the middle column.
- scipy is 40 to 70 MB, depending on the system. Samples are 10 MB.
- pywebview adds about 3 MB on Mac.
- Compressed download sizes (`.dmg`, `.zip`) are not measured yet.

## Cold start

Seconds:

| Runner | `plume styles --json`, first run | Later runs | Fresh start until the page answers |
|---|---|---|---|
| Mac, Apple Silicon (runner) | 2.05 | 1.2 to 1.4 | 1.12 |
| Mac, Apple Silicon (desktop) | 1.7 to 2.4 | 0.8 to 1.2 | 0.9 to 1.4 |
| Mac, Intel | 1.93 | 1.65 | 1.8 |
| Windows | 1.28 | 1.2 | 1.36 |
| Linux | 1.10 | 1.08 | 0.96 to 1.17 |

"Until the page answers" means: start the frozen program, import the page
server, bind it, and answer the token link and `/`. Imports take 0.7 to 1.6
seconds of that. Browser launch time is not included. These runs are a bare
one-folder build, not a `.app`, so they do not include the 35-second stall
below.

Rule for the shell: show the page skeleton at once, so a slow start never
looks like a blank window.

### The 35-second bind inside a Mac `.app`

Inside a `.app` bundle on macOS, `socket.getfqdn('127.0.0.1')` takes 35.0
seconds. `http.server.HTTPServer.server_bind` calls it, so the page server takes
35 seconds to come up. This happens on macOS 15, 26 and 27. The same program
outside a `.app` takes no measurable time, and so does plain Python. The cause
is not known.

The fix: override `server_bind` with a version that skips the lookup. The
server never uses the name. The throwaway build patched
`http.server.HTTPServer.server_bind` in its launcher, and with that patch the
server bound in no measurable time.

The override is not in `gui.py` yet. Adding it to `gui._Server` is the shell
work's job. It belongs in `gui.py`, not in a launcher, so every way of starting
the page gets it. Until it lands, a `.app` built from main stalls for 35 seconds
before the page answers.

## Formats

| System | Format | Notes |
|---|---|---|
| Mac | `.dmg` holding `Plume.app` | Apple Silicon and Intel builds. |
| Windows | `.zip` | One folder. |
| Linux | `.tar.gz` | Carries PortAudio and libsndfile. |

Installers (`.pkg`, `.msi`, AppImage) are a stretch goal.

### Linux needs a sound server

PortAudio on the current Linux CI image is built for PulseAudio. With no sound
server running, it fails to start, so `import sounddevice` raises. This happens
outside the bundle too, so the freeze does not cause it.

With a PulseAudio null sink running, and the system's own PortAudio and
libsndfile removed, the bundle passes 18 of 18. The libraries it carries work.

- Rule for the release CI: run the Linux bundle self-test with a null-sink
  sound server. Only the throwaway build's workflow does this today.
- The main test suite on a Linux runner may hit the same `import sounddevice`
  failure. The CI work should check, and start a null sink there if so.
- A Linux desktop with no PulseAudio or PipeWire-pulse would hit the same
  problem. That is not tested on real hardware.

## Paths

Nothing moves in v1. Take folders, `~/.plume`, and the temp socket and registry
paths stay where they are. Agents and the story feed find a take there, whether
the app started it or the CLI did.

## CLI for agents

Agents use the uv install. The app does not install a `plume` command in v1.

The name `plume` on PyPI belongs to an unrelated, old package that installs a
module with the same import name. Plume's PyPI name is `plume-music`. Installing
both in one environment breaks one of them.

## Mic permission

- `Info.plist` carries a mic usage string.
- The hardened runtime needs the `com.apple.security.device.audio-input`
  entitlement.
- Which process macOS names in the mic prompt, when the detached child opens the
  device, is not measured yet. That needs a real device, so it waits for a play
  session.

## Signing

The build uses the hardened runtime with an ad-hoc signature. When a certificate
arrives, only the signing identity changes.

- PyInstaller does not turn on the hardened runtime for an ad-hoc identity, so
  the build re-signs after the build step. `codesign --verify --deep --strict`
  passes.
- The full self-test passes under the hardened runtime on Apple Silicon and
  Intel, including the bundled ffmpeg, onnxruntime, numpy and scipy.
- The release signs inside-out. `--deep` is for the throwaway build only.

| Entitlement | Needed | Why |
|---|---|---|
| `com.apple.security.device.audio-input` | yes | The mic under the hardened runtime. |
| `com.apple.security.cs.disable-library-validation` | yes, for ad-hoc builds | On macOS 27 the app does not start without it: the loader refuses the bundled Python library. macOS 15 and 26 start without it. |
| `allow-jit`, `allow-unsigned-executable-memory`, `allow-dyld-environment-variables` | no | Nothing needs them. |

With a real Developer ID, every library shares one team, so library validation
can likely be turned back on. That is not tested.

**Default:** v1 ships ad-hoc signed, with no Developer ID certificate. Gatekeeper rejects an ad-hoc app, so a Mac user
opens the download with right-click, then Open. Windows shows a SmartScreen
warning. Buying a certificate waits for the owner's yes.

## Identity

**Default:** display name "Plume", bundle id `garden.cyborg.plume`, icon from the
stone.

- The bundle id is permanent once the app is signed.
- Music products already use the name "Plume": a hardware synth module and a
  loop and sample pack. Neither is software. "Plume Music" is the more distinct
  form and matches the PyPI name, but it is not unique. Run a fuller name
  search before the first signed build.

## Update check

None in v1. The app does not contact the network to look for updates.

## Still open

- A real Start from the frozen app on real gear.
- Which process the mic prompt names.
- The window items that need a person: file chooser, playback with sound, close
  and quit.
- Compressed download sizes.
- Whether the `notes` extra stays, which decides about 80 MB on Mac.
