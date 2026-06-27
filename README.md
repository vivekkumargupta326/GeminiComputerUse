# Gemini computer-use demo (mocked Android client)

Runs a single task end-to-end against Gemini's computer-use mode, using a
mocked client that plays back real pre-captured screenshots instead of a
live device.

Task: from the home screen, navigate
`Settings -> Display -> Font style and size -> Font -> select Gothic`.

## Setup

```bash
pip install -U "google-genai>=2.7.0"
export GEMINI_API_KEY="your-api-key-here"   # or GOOGLE_API_KEY
```

## Run

```bash
python3 run_computer_use_demo.py
```

It prints, for every step: the model's reasoning text, the raw action
(`name` + `args`), the normalized (0-999) coordinates it picked, those
coordinates scaled to the real device resolution, and the `intent` string
the model gives for the action. The loop stops when the model emits a
`done` action, returns no action, the mocked screenshots run out, or the
`MAX_STEPS` guard (15) is hit.

## Screenshots

Drop screenshots in `./resources/`. The script expects:

- One home-screen screenshot with `One UI Home` in the filename (the
  starting state).
- Numbered screenshots named `1_...`, `2_...`, ... `8_...` (sorted
  numerically by the leading digit), representing the device state after
  each subsequent model action, in order.

This repo's `resources/` folder already has both, captured from a real
Samsung One UI device at **1086x2355** — that resolution is hardcoded in
`run_computer_use_demo.py` (`DEVICE_WIDTH` / `DEVICE_HEIGHT`) for coordinate
scaling. If you swap in screenshots from a different device, update those
two constants.

## Notes on the model name

This script uses `gemini-3.5-flash`, where computer use is a built-in tool
(verified against the official Gemini docs/model list and Google's June 2026
blog post announcing it). The older `gemini-2.5-computer-use-preview-10-2025`
standalone model still exists as a legacy option if you need to fall back —
just change `MODEL_NAME` in the script. `gemini-3.5-flash` (the name you
mentioned originally) is *not* a typo-correction target here — it's real;
the name to watch out for as wrong is anything implying a model series that
doesn't exist (e.g. there is no "computer-use" variant under Gemini 1.x).

## Wiring into the real gRPC server later

- Replace `MockAndroidClient` with calls into your real gRPC client (capture
  screenshot, execute action via the relevant Android API/automation layer).
- The `denormalize()` function is what you'll reuse to convert model
  coordinates into real taps/swipes on-device.
- `contents` in `run_task()` is exactly the action history you'd want to cap
  or summarize for long-running multi-step tasks in production, since it's
  resent in full every turn.
