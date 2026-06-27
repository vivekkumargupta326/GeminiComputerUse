"""
End-to-end demo: Gemini computer-use mode driving a *mocked* Android client.

Task: starting from the home screen, navigate
  Settings -> Display -> Font style and size -> Font -> select Gothic (Bold)

This script does NOT talk to a real device. Instead it plays back a fixed
sequence of screenshots from ./resources (already captured from a real
Samsung One UI device) and feeds them to the model one at a time, exactly as
the real gRPC server would feed back a fresh screenshot after executing an
action on-device.

Model / SDK notes (verified against official sources, not memory):
  - Model: "gemini-3.5-flash" -- computer use is now a *built-in tool* of this
    model (previously it required the standalone "gemini-2.5-computer-use-
    preview-10-2025" model). Confirmed against ai.google.dev/gemini-api/docs/
    models, the computer-use docs page, and the Jun 2026 Google blog post
    announcing computer use in Gemini 3.5 Flash.
  - SDK: google-genai >= 2.7.0 (pip install -U google-genai).
  - Loop shape (confirmed against the real google-gemini/computer-use-preview
    reference repo's agent.py and the google-genai types.py source):
      client.models.generate_content(
          model=model_name,
          contents=contents,
          config=types.GenerateContentConfig(tools=[tool]),
      )
    The model returns one or more `Part`s. A `Part.function_call` carries the
    next UI action: `function_call.name` (e.g. "click", "type", "scroll",
    "open_app") and `function_call.args`, a dict that includes normalized
    coordinates (0-999 range, NOT pixels) such as "x"/"y", plus an "intent"
    field with the model's stated reasoning for the action.
  - You feed the *result* of an action back as a new Content(role="user")
    containing a Part(function_response=...). The screenshot bytes go in
    FunctionResponse.parts[0].inline_data (a FunctionResponseBlob), not in
    `response` (which is reserved for small JSON-able state like the current
    URL/activity name).
  - `environment=types.Environment.ENVIRONMENT_MOBILE` is the correct choice
    for an Android client (vs ENVIRONMENT_BROWSER / ENVIRONMENT_DESKTOP).

Run:
    export GEMINI_API_KEY="your-api-key"
    python3 run_computer_use_demo.py

See README.md (next to this file) for full setup instructions.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME = "gemini-3.5-flash"

# Real device resolution, measured directly from the mocked screenshots
# (all 9 images in ./resources are 1086x2355). Gemini computer-use returns
# coordinates normalized to a 0-999 grid regardless of the actual image
# size, so we must scale them back to real device pixels before "executing"
# them on the (mocked) client.
DEVICE_WIDTH = 1086
DEVICE_HEIGHT = 2355
NORMALIZED_RANGE = 999  # model coordinates are 0..999 inclusive

MAX_STEPS = 15  # hard cap so a confused model loop can't run forever

RESOURCES_DIR = Path(__file__).parent / "resources"

GOAL_PROMPT = (
    "You are controlling an Android phone via screenshots. "
    "Starting from the home screen, complete this task: "
    "Open Settings, go to Display, go to 'Font style and size', "
    "go to 'Font', and select the 'Gothic' font (Bold variant if both "
    "regular and bold are shown, otherwise just 'Gothic'). "
    "Take one action at a time based on the latest screenshot. "
    "When the Gothic font has been successfully selected/applied, call the "
    "'done' action (or state in your reasoning that the task is complete) "
    "and stop issuing further actions."
)


# ---------------------------------------------------------------------------
# Mocked Android client
# ---------------------------------------------------------------------------


# A small fake app inventory returned for the `list_apps` query action.
# In the real gRPC client this would come from Android's PackageManager
# (e.g. `adb shell pm list packages` + label resolution). Per the official
# computer-use docs, `list_apps` returns app *names and package names*; the
# response JSON shape itself is free-form (FunctionResponse.response is
# dict[str, Any], not server-validated), so these key names are our choice.
FAKE_INSTALLED_APPS = [
    {"name": "Settings", "package_name": "com.android.settings"},
    {"name": "Phone", "package_name": "com.samsung.android.dialer"},
    {"name": "Messages", "package_name": "com.samsung.android.messaging"},
    {"name": "Chrome", "package_name": "com.android.chrome"},
    {"name": "Camera", "package_name": "com.sec.android.app.camera"},
    {"name": "Gallery", "package_name": "com.sec.android.gallery3d"},
    {"name": "Clock", "package_name": "com.sec.android.app.clockpackage"},
    {"name": "Calculator", "package_name": "com.sec.android.app.popupcalculator"},
]


@dataclass
class MockAndroidClient:
    """Stands in for the real gRPC Android client.

    Holds an ordered list of pre-captured screenshots. For *UI* actions
    (click, drag_and_drop, ...) the mock just hands back the next screenshot
    in the list -- it does not actually interpret the action coordinates
    (there is no real device to click on). For *query* actions like
    `list_apps`, the mock returns structured data instead and does NOT
    advance the screen, since a query changes nothing on-screen. This is
    enough to observe the model's step-by-step behavior end-to-end.
    """

    screenshot_paths: list[Path] = field(default_factory=list)
    _cursor: int = 0

    def initial_screenshot(self) -> bytes:
        """The home-screen screenshot the task starts from."""
        return self.screenshot_paths[0].read_bytes()

    def next_screenshot(self) -> bytes | None:
        """Advance to the next mocked screen state, or None if exhausted."""
        self._cursor += 1
        if self._cursor >= len(self.screenshot_paths):
            return None
        return self.screenshot_paths[self._cursor].read_bytes()

    def list_apps(self) -> list[dict[str, str]]:
        """Answer a `list_apps` query. Returns the fake app inventory WITHOUT
        advancing the screen (a query doesn't change the displayed UI)."""
        return FAKE_INSTALLED_APPS

    def resolve_app(self, identifier: str) -> dict[str, str] | None:
        """Look up an app in the inventory by package name OR display name
        (case-insensitive). The model emits `open_app` with either, so the
        real client should accept both. Returns the matched app or None."""
        if not identifier:
            return None
        ident = identifier.strip().lower()
        for app in FAKE_INSTALLED_APPS:
            if ident in (app["package_name"].lower(), app["name"].lower()):
                return app
        return None

    @property
    def current_label(self) -> str:
        idx = min(self._cursor, len(self.screenshot_paths) - 1)
        return self.screenshot_paths[idx].name


def build_mock_client() -> MockAndroidClient:
    """Order: home screen first, then the numbered 1_.. 8_ step screenshots.

    If a dedicated "One UI Home" screenshot is present, it's used as the
    starting state and the numbered screenshots are the steps after it.
    Otherwise (e.g. only 1_.. 8_ are present), screenshot 1_ itself is taken
    as the starting/home state and 2_.. 8_ are the subsequent steps.
    """
    home = sorted(RESOURCES_DIR.glob("*One UI Home*.jpg"))

    numbered = sorted(
        RESOURCES_DIR.glob("[0-9]_*.jpg"),
        key=lambda p: int(p.name.split("_", 1)[0]),
    )
    if not numbered:
        raise FileNotFoundError(f"Could not find numbered screenshots in {RESOURCES_DIR}")

    ordered = [home[0], *numbered] if home else numbered
    print(f"[mock-client] Loaded {len(ordered)} screenshots:")
    for p in ordered:
        print(f"    - {p.name}")
    return MockAndroidClient(screenshot_paths=ordered)


# ---------------------------------------------------------------------------
# Coordinate scaling: model's normalized 0-999 space -> real device pixels
# ---------------------------------------------------------------------------


def denormalize(x_norm: float, y_norm: float) -> tuple[int, int]:
    """Scale a model-reported (x, y) in the 0-999 normalized grid to actual
    device pixel coordinates, given DEVICE_WIDTH/DEVICE_HEIGHT."""
    px = round((x_norm / NORMALIZED_RANGE) * DEVICE_WIDTH)
    py = round((y_norm / NORMALIZED_RANGE) * DEVICE_HEIGHT)
    return px, py


# ---------------------------------------------------------------------------
# Gemini computer-use agent loop
# ---------------------------------------------------------------------------


def get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        print(
            "ERROR: set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment.",
            file=sys.stderr,
        )
        sys.exit(1)
    return key


def build_screenshot_response_content(
    function_call: types.FunctionCall, screenshot_bytes: bytes, screen_label: str
) -> types.Content:
    """Result of a *UI* action: a fresh screenshot of the new screen state.
    The image goes in FunctionResponse.parts (a FunctionResponseBlob); the
    `response` dict carries small JSON-able state alongside it (a real client
    would put e.g. current activity/package name here)."""
    function_response = types.FunctionResponse(
        name=function_call.name,
        id=function_call.id,
        response={"screen": screen_label},
        parts=[
            types.FunctionResponsePart(
                inline_data=types.FunctionResponseBlob(
                    mime_type="image/jpeg",
                    data=screenshot_bytes,
                )
            )
        ],
    )
    return types.Content(role="user", parts=[types.Part(function_response=function_response)])


def build_data_response_content(
    function_call: types.FunctionCall, data: dict
) -> types.Content:
    """Result of a *query* action (e.g. `list_apps`): structured data, no
    screenshot, because nothing on-screen changed. The data goes in the
    `response` dict, which the model reads as the function's return value."""
    function_response = types.FunctionResponse(
        name=function_call.name,
        id=function_call.id,
        response=data,
    )
    return types.Content(role="user", parts=[types.Part(function_response=function_response)])


def run_task() -> None:
    client = genai.Client(api_key=get_api_key())
    mock_client = build_mock_client()

    computer_use_tool = types.Tool(
        computer_use=types.ComputerUse(environment=types.Environment.ENVIRONMENT_MOBILE)
    )
    config = types.GenerateContentConfig(tools=[computer_use_tool])

    # `contents` is the full conversation we resend every turn (the SDK is
    # stateless per-call) -- this *is* our action history, fed back to the
    # model automatically because every step's function_call and
    # function_response get appended to it before the next generate_content.
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[
                types.Part(text=GOAL_PROMPT),
                types.Part(
                    inline_data=types.Blob(
                        mime_type="image/jpeg", data=mock_client.initial_screenshot()
                    )
                ),
            ],
        )
    ]

    print("\n=== Starting Gemini computer-use agent loop ===")
    print(f"Model: {MODEL_NAME}")
    print(f"Device resolution: {DEVICE_WIDTH}x{DEVICE_HEIGHT}")
    print(f"Goal: {GOAL_PROMPT}\n")

    for step in range(1, MAX_STEPS + 1):
        print(f"--- Step {step}/{MAX_STEPS} (current screen: {mock_client.current_label}) ---")

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=config,
        )

        candidate = response.candidates[0]
        model_parts = candidate.content.parts or []

        # Print everything the model said this turn: reasoning text and the
        # raw action(s) it chose, so behavior is fully observable.
        function_call: types.FunctionCall | None = None
        for part in model_parts:
            if part.text:
                print(f"[model reasoning] {part.text.strip()}")
            if part.function_call:
                function_call = part.function_call
                fc = function_call
                print(f"[model action] name={fc.name!r} args={dict(fc.args or {})}")
                if fc.args and "x" in fc.args and "y" in fc.args:
                    px, py = denormalize(fc.args["x"], fc.args["y"])
                    print(
                        f"    -> normalized=({fc.args['x']}, {fc.args['y']}) "
                        f"scaled-to-device=({px}, {py})"
                    )
                intent = (fc.args or {}).get("intent")
                if intent:
                    print(f"    -> intent: {intent}")

        # Append the model's turn to history (this is the action history
        # being carried forward for the next request).
        contents.append(candidate.content)

        if function_call is None:
            print("\n[loop] Model returned no function_call -- treating as task complete.")
            break

        if function_call.name == "done":
            print("\n[loop] Model explicitly signaled 'done'. Task complete.")
            break

        # Dispatch on action type, exactly as the real gRPC client must:
        #
        #   - QUERY actions (e.g. `list_apps`) return structured DATA and do
        #     NOT change the screen, so we answer from the device's app
        #     inventory and leave the current screenshot in place.
        #   - SCREEN-CHANGING actions (open_app, click, drag_and_drop, ...)
        #     mutate the UI, so we "execute" them by advancing to the next
        #     pre-captured screenshot.
        if function_call.name == "list_apps":
            apps = mock_client.list_apps()
            print(f"    -> [mock-client] returning {len(apps)} apps (screen unchanged)")
            contents.append(build_data_response_content(function_call, {"apps": apps}))
            continue

        if function_call.name == "open_app":
            # The model emits the target as `package_name` or `app_name`.
            args = function_call.args or {}
            target = args.get("package_name") or args.get("app_name") or ""
            app = mock_client.resolve_app(target)
            if app:
                print(f"    -> [mock-client] launching {app['name']} ({app['package_name']})")
            else:
                print(f"    -> [mock-client] WARNING: {target!r} not in app inventory")
            # Launching an app changes the screen -> fall through to advance
            # the screenshot, same as any other UI action.

        next_screenshot = mock_client.next_screenshot()
        if next_screenshot is None:
            print("\n[loop] Mock client ran out of screenshots. Stopping.")
            break

        contents.append(
            build_screenshot_response_content(
                function_call, next_screenshot, mock_client.current_label
            )
        )
    else:
        print(f"\n[loop] Hit MAX_STEPS={MAX_STEPS} guard without the model signaling done.")

    print("\n=== Agent loop finished ===")


if __name__ == "__main__":
    run_task()
