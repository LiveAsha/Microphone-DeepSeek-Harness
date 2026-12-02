#!/usr/bin/env python3
"""
TalkType - Push-to-talk voice typing for your terminal.
Мой микрофон — голосовой ввод с зажатой клавиши (push-to-talk).

Press a hotkey, speak, press again - your words appear wherever you're typing.
Works on Linux, Windows, and macOS with local Whisper transcription.

Usage:
    python talktype.py [--api URL] [--model MODEL] [--hotkey KEY]

Examples:
    python talktype.py                          # Use faster-whisper locally
    python talktype.py --api http://localhost:8002/transcribe  # Use API
    python talktype.py --model small            # Use small model
    python talktype.py --hotkey f8              # Use F8 instead of F9
"""

import argparse
import atexit
import io
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyperclip
import requests
import sounddevice as sd
from pynput import keyboard
from scipy.io import wavfile
import yaml

# === Configuration ===
SAMPLE_RATE = 16000
DEFAULT_MODEL = "base"
SYSTEM = platform.system()  # "Linux", "Windows", "Darwin" (macOS)

# Terminal identifiers per OS
TERMINALS = {
    "Linux": [
        "gnome-terminal", "xterm", "konsole", "alacritty", "kitty",
        "terminator", "tilix", "xfce4-terminal", "urxvt", "st",
        "sakura", "guake", "tilda", "hyper", "wezterm"
    ],
    "Windows": [
        "WindowsTerminal", "cmd.exe", "powershell", "pwsh",
        "ConEmu", "mintty", "Hyper", "Terminus"
    ],
    "Darwin": [
        "Terminal", "iTerm", "iTerm2", "Hyper", "kitty",
        "alacritty", "wezterm"
    ]
}


# === State ===
class State:
    IDLE = 0
    RECORDING = 1
    TRANSCRIBING = 2


state = State.IDLE
state_lock = threading.Lock()
audio_chunks: list[np.ndarray] = []
stream: sd.InputStream | None = None
target_window = None
# When True, the current recorded dictation must be pasted into the DeepSeek
# Harness window (found by title) instead of the foreground window. Set by the
# in-UI microphone button via POST /trigger {"target":"dsh"}.
_remote_dsh = False
# When True, the dictation must be sent immediately after pasting (Enter),
# like the green send button / F8. Set when that recording session started.
_auto_send = False
whisper_model = None
config = None
history = None  # TranscriptionHistory instance

# Debouncing to prevent double-paste and accidental re-triggers
_last_hotkey_time: float = 0.0
_last_paste_time: float = 0.0
_last_send_time: float = 0.0
HOTKEY_DEBOUNCE_MS = 300  # Ignore hotkey presses within 300ms
PASTE_DEBOUNCE_MS = 500   # Ignore paste calls within 500ms
SEND_DEBOUNCE_MS = 500    # Ignore duplicate send (Enter) presses within 500ms
# Minimum recording length to accept (ms). Shorter recordings are almost
# always accidental clicks (mouse double-click / FAB double-trigger); they
# would feed Whisper a near-empty clip that it "hallucinates" on ("АААА...").
MIN_RECORD_MS = 500
_record_start_time: float = 0.0

# === Long-dictation auto-splitting ===
# If a single recording runs longer than MAX_RECORD_SECONDS the client
# automatically: stops the current clip, saves it as a segment (in memory AND
# as a .wav in ~/.cache/talktype/segments), and immediately starts a new clip
# so the user can keep talking. On the final F9 all segments are transcribed
# in order and the merged text is pasted once. A 20-minute talk never loses a
# word and never becomes one giant audio clip.
MAX_RECORD_SECONDS = 300.0  # override via config: recording.max_seconds
_segments: list[np.ndarray] = []

# Debug logging for paste investigation (set to True to diagnose issues)
DEBUG_PASTE = False

# File-based diagnostics for paste (independent of console visibility)
_PASTE_LOG = Path(__file__).resolve().parent / "tt_paste.log"

def _log_paste(msg: str):
    try:
        with open(_PASTE_LOG, "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} | {msg}\n")
    except Exception:
        pass

def _get_foreground_title():
    try:
        import ctypes
        u = ctypes.windll.user32
        h = u.GetForegroundWindow()
        if not h:
            return None
        b = ctypes.create_unicode_buffer(256)
        u.GetWindowTextW(h, b, 256)
        return b.value or str(h)
    except Exception:
        return None

def _force_foreground(hwnd):
    """Robustly bring a window to the foreground (Windows, foreground-lock bypass).

    IMPORTANT: never un-maximize the window. SW_RESTORE on a maximized window
    collapses it to its normal (compact) size - that was the bug where the DSH
    window shrank after every dictation. We only restore when minimized and
    re-apply maximized state when it was maximized.
    """
    if not hwnd:
        return False
    try:
        import ctypes
        u32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        SW_RESTORE = 9
        SW_SHOWMAXIMIZED = 3
        if u32.GetForegroundWindow() == hwnd:
            return True
        # Preserve size state: minimized -> restore, maximized -> keep maximized,
        # normal -> leave untouched (just activate below).
        if u32.IsIconic(hwnd):
            u32.ShowWindow(hwnd, SW_RESTORE)
        elif u32.IsZoomed(hwnd):
            u32.ShowWindow(hwnd, SW_SHOWMAXIMIZED)
        cur_tid = k32.GetCurrentThreadId()
        fg = u32.GetForegroundWindow()
        fg_tid = u32.GetWindowThreadProcessId(fg, None)
        tgt_tid = u32.GetWindowThreadProcessId(hwnd, None)
        if fg_tid:
            u32.AttachThreadInput(int(cur_tid), int(fg_tid), True)
        if tgt_tid:
            u32.AttachThreadInput(int(cur_tid), int(tgt_tid), True)
        u32.keybd_event(0x12, 0, 0, 0)   # Alt press
        u32.keybd_event(0x12, 0, 2, 0)   # Alt release
        u32.BringWindowToTop(hwnd)
        u32.SetForegroundWindow(hwnd)
        time.sleep(0.05)
        if fg_tid:
            u32.AttachThreadInput(int(cur_tid), int(fg_tid), False)
        if tgt_tid:
            u32.AttachThreadInput(int(cur_tid), int(tgt_tid), False)
        return u32.GetForegroundWindow() == hwnd
    except Exception as e:
        try:
            _log_paste(f"_force_foreground error: {e}")
        except Exception:
            pass
        return False


class TranscriptionHistory:
    """Persists transcriptions to ~/.cache/talktype/history.jsonl for recovery."""

    def __init__(self, max_entries: int = 100):
        self.max_entries = max_entries
        self.cache_dir = Path.home() / ".cache" / "talktype"
        self.history_file = self.cache_dir / "history.jsonl"
        self.pending_audio = self.cache_dir / "pending.wav"
        self._last: dict | None = None
        self._ensure_dir()

    def _ensure_dir(self):
        """Create cache directory if needed."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def add(self, text: str):
        """Add transcription to history."""
        entry = {"timestamp": datetime.now().isoformat(), "text": text}
        self._last = entry
        try:
            with open(self.history_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            self._maybe_trim()
        except Exception:
            pass  # Don't crash on history write failure

    def get_last(self) -> str | None:
        """Get last transcription text."""
        if self._last:
            return self._last["text"]
        # Fallback: read from file
        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
                if lines:
                    return json.loads(lines[-1])["text"]
        except Exception:
            pass
        return None

    def _maybe_trim(self):
        """Trim history file if it exceeds max_entries."""
        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
            if len(lines) > self.max_entries * 1.5:  # Only trim when 50% over
                with open(self.history_file, "w", encoding="utf-8") as f:
                    f.writelines(lines[-self.max_entries:])
        except Exception:
            pass

    def save_pending_audio(self, wav_buffer: io.BytesIO):
        """Save audio before transcription attempt."""
        try:
            wav_buffer.seek(0)
            with open(self.pending_audio, "wb") as f:
                f.write(wav_buffer.read())
            wav_buffer.seek(0)  # Reset for transcription
        except Exception:
            pass

    def clear_pending_audio(self):
        """Delete pending audio after successful transcription."""
        try:
            self.pending_audio.unlink(missing_ok=True)
        except Exception:
            pass

    def get_pending_audio(self) -> bytes | None:
        """Get pending audio for retry (expires after 1 hour)."""
        try:
            if self.pending_audio.exists():
                # Check if not too old (1 hour max)
                age = time.time() - self.pending_audio.stat().st_mtime
                if age > 3600:
                    self.clear_pending_audio()
                    return None
                return self.pending_audio.read_bytes()
        except Exception:
            pass
        return None


# === Config File Loading ===
CONFIG_PATH = Path.home() / ".config" / "talktype" / "config.yaml"


def load_config_file() -> dict:
    """Load config from YAML file if it exists."""
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH) as f:
                return yaml.safe_load(f) or {}
        except Exception:
            pass
    return {}


# === Argument Parsing ===
def parse_args():
    # Load config file first (CLI args will override)
    file_config = load_config_file()
    hotkeys = file_config.get("hotkeys", {})
    trans = file_config.get("transcription", {})
    ui = file_config.get("ui", {})
    hist = file_config.get("history", {})
    layout = file_config.get("layout", {})
    rec = file_config.get("recording", {})

    # Determine API default from config
    api_default = None
    if trans.get("mode") == "api":
        api_default = trans.get("api_url")

    parser = argparse.ArgumentParser(
        description="Push-to-talk voice typing for your terminal.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python talktype.py                     # Use local faster-whisper
  python talktype.py --api http://localhost:8002/transcribe
  python talktype.py --model small       # Use 'small' model for better accuracy
  python talktype.py --hotkey f8         # Use F8 instead of F9
  python talktype.py --setup             # Run setup wizard
        """
    )
    parser.add_argument(
        "--api", "-a",
        default=api_default,
        help="Whisper API URL (if not set, uses local faster-whisper)"
    )
    parser.add_argument(
        "--api-model",
        default=None,
        help="Model name for OpenAI-compatible APIs (default: whisper-1)"
    )
    parser.add_argument(
        "--model", "-m",
        default=trans.get("model", DEFAULT_MODEL),
        help=f"Whisper model size: tiny, base, small, medium, large-v3 (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--hotkey", "-k",
        default=hotkeys.get("record", "f9"),
        help="Hotkey to use (default: f9). Examples: f8, f10, f12"
    )
    parser.add_argument(
        "--language", "-l",
        default=trans.get("language"),
        help="Language code for transcription (default: auto-detect)"
    )
    parser.add_argument(
        "--minimal", "-M",
        action="store_true",
        default=ui.get("minimal", False),
        help="Minimal UI - only show status (great for demos)"
    )
    parser.add_argument(
        "--history-limit",
        type=int,
        default=hist.get("limit", 100),
        help="Maximum transcriptions to keep in history (default: 100)"
    )
    parser.add_argument(
        "--recovery-hotkey",
        default=hotkeys.get("recovery", "f8"),
        help="Hotkey to recover/re-paste last transcription (default: f8)"
    )
    parser.add_argument(
        "--retry-hotkey",
        default=hotkeys.get("retry", "f7"),
        help="Hotkey to retry failed transcription from saved audio (default: f7)"
    )
    parser.add_argument(
        "--send-hotkey",
        default=hotkeys.get("send", "f8"),
        help="Hotkey to send the DSH composer text immediately (default: f8)"
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Run setup wizard (reconfigure settings)"
    )
    parser.add_argument(
        "--no-auto-layout",
        action="store_true",
        default=False,
        help="Disable auto-switching the target window to the Russian layout after paste"
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=rec.get("max_seconds", MAX_RECORD_SECONDS),
        help="Auto-split long recordings into segments of this many seconds (default: 300)"
    )
    args = parser.parse_args()
    # Auto-switch layout after DSH paste unless explicitly disabled.
    args.auto_switch_layout = not args.no_auto_layout and layout.get("auto_switch_layout", True)
    return args


# === Dependency Checks ===
def check_dependencies():
    """Verify system dependencies based on OS."""
    if SYSTEM == "Linux":
        missing = []
        for cmd in ("xdotool", "xclip"):
            try:
                subprocess.run(["which", cmd], capture_output=True, check=True)
            except (subprocess.CalledProcessError, FileNotFoundError):
                missing.append(cmd)
        if missing:
            print(f"Missing Linux dependencies: {', '.join(missing)}")
            print(f"Install with: sudo apt install {' '.join(missing)}")
            sys.exit(1)

    # Check microphone
    try:
        devices = sd.query_devices()
        if not any(d['max_input_channels'] > 0 for d in devices):
            print("No microphone detected!")
            sys.exit(1)
    except Exception as e:
        print(f"Audio device error: {e}")
        sys.exit(1)


def load_whisper_model():
    """Load local Whisper model if not using API."""
    global whisper_model
    if config.api:
        # Test API connection
        try:
            health_url = config.api.rsplit('/', 1)[0] + "/health"
            resp = requests.get(health_url, timeout=2)
            info = resp.json()
            print(f"Using Whisper API: model={info.get('default_model', 'unknown')}")
        except:
            print(f"Using Whisper API: {config.api}")
    else:
        try:
            from faster_whisper import WhisperModel
            print(f"Loading Whisper model '{config.model}'... (first run downloads ~150MB)")
            whisper_model = WhisperModel(config.model, device="auto", compute_type="auto")
            print("Model loaded.")
        except ImportError:
            print("faster-whisper not installed!")
            print("Install with: pip install faster-whisper")
            print("Or use --api flag to connect to a Whisper API server")
            sys.exit(1)


# === Audio Feedback ===
# ALL BEEPS ARE CURRENTLY DISABLED (user asked for total silence first).
# Set BEEPS_ENABLED = True to re-enable; the start/stop chime calls already
# exist in the code (beep_start / beep_success) and will just start working.
#
# NOTE about Bluetooth "device connected" sounds: opening a 16 kHz mono
# output stream on BT headphones (Soundcore) made Windows flip the BT
# profile (A2DP <-> Hands-Free) and replay "new device" sounds on every
# beep. If re-enabling beeps later, keep ONE persistent 44.1 kHz stereo
# output stream (see _ensure_beeper_stream below) instead of sd.play().
BEEPS_ENABLED = True
_BEEP_SR = 44100
_beeper_stream = None


def _ensure_beeper_stream():
    global _beeper_stream
    if _beeper_stream is not None:
        return _beeper_stream
    try:
        _beeper_stream = sd.OutputStream(
            samplerate=_BEEP_SR,
            channels=2,
            dtype="float32",
        )
        _beeper_stream.start()
    except Exception:
        _beeper_stream = None  # e.g. Bluetooth device temporarily gone
    return _beeper_stream


def beep(freq: float, duration: float, volume: float = 0.08):
    """Play a soft pleasant beep via the persistent output stream. No-op while
    BEEPS_ENABLED is False."""
    if not BEEPS_ENABLED:
        return
    stream = _ensure_beeper_stream()
    if stream is None:
        return
    n = max(1, int(_BEEP_SR * duration))
    t = np.linspace(0, duration, n, False)
    wave = np.sin(2 * np.pi * freq * t)
    # Smooth attack (avoid click) and exponential decay (natural "ding")
    attack = min(int(0.008 * _BEEP_SR), max(1, n // 4))
    env = np.ones(n)
    env[:attack] = np.linspace(0, 1, attack)
    env *= np.exp(-3.5 * t)
    wave = (volume * wave * env).astype(np.float32)
    stereo = np.column_stack([wave, wave])
    try:
        stream.write(stereo)
    except Exception:
        # Stream died (BT device gone) — drop it; next beep reopens it
        global _beeper_stream
        _beeper_stream = None


# User-provided start/stop sounds. Drop start.wav / stop.wav next to this
# script (16-bit PCM WAV recommended; any sample rate/mono-stereo is fine,
# it is resampled to 44.1 kHz automatically). If a file is missing, the
# built-in soft chime is used instead.
_START_WAV = Path(__file__).resolve().parent / "start.wav"   # Начало записи (зелёный)
_MID_WAV = Path(__file__).resolve().parent / "mid.wav"       # Середина записи / конвертация (оранжевый)
_STOP_WAV = Path(__file__).resolve().parent / "stop.wav"     # Конец записи / вставка (готово)

# Общая громкость пользовательских start/stop-звуков (0..1). Клиент
# нормализует любой файл по пику, поэтому тише звук делается здесь, а не в
# самих wav. 0.13 = громкость ~40% от прежней 0.33 (пользователь просил
# убавить в ~2-2.5 раза: было 100% -> стало ~40%).
_USER_SOUND_VOLUME = 0.13


def _read_wav(path, vol=None):
    """Read a WAV into a mono float32 array resampled to _BEEP_SR Hz.
    vol overrides _USER_SOUND_VOLUME (applied after peak normalization).
    Returns None if the file is missing or unreadable."""
    try:
        import wave as _wavmod
        with _wavmod.open(str(path), "rb") as w:
            sr = w.getframerate()
            nch = w.getnchannels()
            sw = w.getsampwidth()
            frames = w.readframes(w.getnframes())
        if not frames:
            return None
        if sw == 1:
            raw = np.frombuffer(frames, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        elif sw == 2:
            raw = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            raw = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            return None
        audio = raw
        if nch > 1:
            audio = audio.reshape(-1, nch).mean(axis=1)  # downmix to mono
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak  # normalize to full volume
        audio = audio * (vol if vol is not None else _USER_SOUND_VOLUME)
        # Resample to the output stream rate
        if sr != _BEEP_SR and len(audio) > 1:
            n_out = max(1, int(len(audio) * _BEEP_SR / sr))
            x_old = np.linspace(0, 1, len(audio))
            x_new = np.linspace(0, 1, n_out)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)
        return audio
    except Exception:
        return None


def _play_wav(path, vol=None):
    """Play a user WAV through the persistent stream. Returns True if the
    audio was (attempted to be) played, False if the file is unusable."""
    audio = _read_wav(path, vol)
    if audio is None or len(audio) == 0:
        return False
    stream = _ensure_beeper_stream()
    if stream is None:
        return True  # no output device right now; consumed silently
    stereo = np.column_stack([audio, audio])
    try:
        stream.write(stereo)
    except Exception:
        global _beeper_stream
        _beeper_stream = None
    return True


def beep_start():
    # Sound played when recording starts (user's start.wav if present)
    if not BEEPS_ENABLED:
        return
    if not _play_wav(_START_WAV):
        beep(660, 0.09)


def beep_success():
    # Sound played when the text has actually been pasted (user's stop.wav)
    if not BEEPS_ENABLED:
        return
    if not _play_wav(_STOP_WAV):
        beep(880, 0.20)


def beep_processing():
    # Sound played when recording stops and transcription starts
    # (the "orange" transcribing state, second F9 press) — user's mid.wav.
    # Mid sound is ~45% quieter than start/stop so it doesn't stand out.
    if not BEEPS_ENABLED:
        return
    if not _play_wav(_MID_WAV, vol=_USER_SOUND_VOLUME * 0.455):
        beep(700, 0.09)


# === Terminal Title (visual status) ===
def set_terminal_title(title: str):
    """Set terminal window title for visual status.

    Runs under pythonw (no console) by default: the ANSI OSC sequence is only
    emitted when stdout is a real TTY, and the status always mirrors to the
    system tray tooltip when the tray icon is active.
    """
    _tray_set_title(title)
    try:
        if sys.stdout is not None and getattr(sys.stdout, "isatty", lambda: False)():
            # ANSI OSC sequence to set the title. Terminated with ESC-\ (ST)
            # instead of BEL (\x07): the BEL terminator makes the console play
            # its built-in "beep" sound on EVERY status change (not controlled
            # by the Windows sound scheme), which the user asked to eliminate.
            sys.stdout.write(f"\033]0;{title}\033\\")
            sys.stdout.flush()
    except Exception:
        pass


def show_status(status: str, detail: str = ""):
    """Show status in minimal mode (clears and centers).

    Printing happens inside the pynput hotkey callback: ANY exception here
    (e.g. UnicodeEncodeError) kills the listener and takes the whole process
    down. So all output is best-effort and never raises.
    """
    if not config.minimal:
        try:
            if detail:
                print(f"{status} {detail}")
            else:
                print(status)
        except Exception:
            pass
        return

    # Clear screen and show centered status
    sys.stdout.write("\033[2J\033[H")  # Clear screen, move to top
    sys.stdout.write("\n" * 8)  # Padding from top
    sys.stdout.write(f"{'─' * 40}\n")
    sys.stdout.write(f"{status:^40}\n")
    if detail:
        # Truncate detail if too long
        detail = detail[:36] + "..." if len(detail) > 36 else detail
        sys.stdout.write(f"{detail:^40}\n")
    sys.stdout.write(f"{'─' * 40}\n")
    sys.stdout.flush()


# === Window Management (OS-specific) ===
def get_active_window():
    """Get the currently focused window identifier."""
    try:
        if SYSTEM == "Linux":
            return subprocess.check_output(
                ["xdotool", "getactivewindow"],
                stderr=subprocess.DEVNULL
            ).strip()
        elif SYSTEM == "Windows":
            import ctypes
            return ctypes.windll.user32.GetForegroundWindow()
        elif SYSTEM == "Darwin":
            script = 'tell application "System Events" to get name of first process whose frontmost is true'
            result = subprocess.check_output(["osascript", "-e", script], stderr=subprocess.DEVNULL)
            return result.strip()
    except:
        return None
    return None


def focus_window(window_id):
    """Focus a specific window."""
    if not window_id:
        return
    try:
        if SYSTEM == "Linux":
            subprocess.run(
                ["xdotool", "windowactivate", "--sync", window_id],
                stderr=subprocess.DEVNULL
            )
        elif SYSTEM == "Windows":
            import ctypes
            ctypes.windll.user32.SetForegroundWindow(window_id)
        elif SYSTEM == "Darwin":
            # macOS: window_id is app name
            script = f'tell application "{window_id.decode()}" to activate'
            subprocess.run(["osascript", "-e", script], stderr=subprocess.DEVNULL)
    except:
        pass


def is_terminal_window(window_id) -> bool:
    """Check if the window is a terminal."""
    try:
        if SYSTEM == "Linux":
            wm_class = subprocess.check_output(
                ["xprop", "-id", window_id, "WM_CLASS"],
                stderr=subprocess.DEVNULL
            ).decode().lower()
            return any(t in wm_class for t in TERMINALS.get("Linux", []))

        elif SYSTEM == "Windows":
            import ctypes
            buffer = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetWindowTextW(window_id, buffer, 256)
            title = buffer.value.lower()
            class_buffer = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetClassNameW(window_id, class_buffer, 256)
            class_name = class_buffer.value
            return any(t.lower() in title or t.lower() in class_name.lower()
                      for t in TERMINALS.get("Windows", []))

        elif SYSTEM == "Darwin":
            # window_id is app name on macOS
            app_name = window_id.decode() if isinstance(window_id, bytes) else str(window_id)
            return any(t.lower() in app_name.lower() for t in TERMINALS.get("Darwin", []))
    except:
        pass
    return False


# === Recording ===
def audio_callback(indata, frames, time_info, status):
    """Accumulate audio chunks."""
    audio_chunks.append(indata.copy())


def _open_mic_stream():
    """Open the microphone stream and reset the chunk buffer."""
    global stream, audio_chunks
    audio_chunks = []
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='float32',
        callback=audio_callback
    )
    stream.start()


def start_recording():
    """Start recording from microphone."""
    global target_window
    target_window = get_active_window()
    _open_mic_stream()
    beep_start()
    set_terminal_title("🎤 RECORDING...")
    show_status("🎤 RECORDING", "Press hotkey to stop")


def _capture_current_segment() -> np.ndarray:
    """Stop the stream and return the audio captured so far (no status change).

    Used by both the final stop and the auto-split, so the stream state is
    always handled in one place.
    """
    global stream, audio_chunks
    if stream:
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass
        stream = None
    if not audio_chunks:
        return np.array([], dtype=np.float32)
    data = np.concatenate(audio_chunks).flatten()
    audio_chunks = []
    return data


def stop_recording() -> np.ndarray:
    """Stop recording, return audio array."""
    audio = _capture_current_segment()
    set_terminal_title("⏳ Transcribing...")
    show_status("⏳ TRANSCRIBING", "Processing speech...")
    return audio


# === Segment buffer (long-dictation safety net) ===
# Every finished segment is also written as a WAV into ~/.cache/talktype/
# segments/ BEFORE transcription, so a crash during a long dictation never
# loses recorded audio. Files are removed only after a successful paste.
_SEGMENT_DIR = Path.home() / ".cache" / "talktype" / "segments"


def _segments_dir() -> Path:
    try:
        _SEGMENT_DIR.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return _SEGMENT_DIR


def _save_segment_wav(audio: np.ndarray, index: int) -> Path | None:
    """Persist one segment WAV (16-bit PCM, 16 kHz) into the segment buffer."""
    try:
        audio_int16 = (audio * 32767).astype(np.int16)
        buf = io.BytesIO()
        wavfile.write(buf, SAMPLE_RATE, audio_int16)
        path = _segments_dir() / f"seg_{index:04d}.wav"
        path.write_bytes(buf.getvalue())
        return path
    except Exception:
        return None


def _clear_segments_dir():
    """Remove all segment WAVs (called after a successful paste)."""
    try:
        for f in _SEGMENT_DIR.glob("seg_*.wav"):
            try:
                f.unlink()
            except Exception:
                pass
    except Exception:
        pass


def _auto_split():
    """Split the running recording: save the current clip as a segment, then
    immediately keep recording in a fresh clip so the user never has to stop.

    Must be called with state_lock held and state == State.RECORDING.
    """
    global _segments, _record_start_time
    try:
        audio = _capture_current_segment()
        if len(audio) >= SAMPLE_RATE * 0.5:  # ignore tiny tail clips
            _segments.append(audio)
            _save_segment_wav(audio, len(_segments))
            _log_paste(f"auto_split saved segment {len(_segments)} len={len(audio)}")
    except Exception as e:
        _log_paste(f"auto_split capture error: {e}")
    # Reopen the mic and keep recording (target window stays unchanged).
    try:
        _open_mic_stream()
    except Exception as e:
        _log_paste(f"auto_split reopen error: {e}")
    _record_start_time = time.time()
    n = len(_segments) + 1
    set_terminal_title(f"🎤 RECORDING... #{n}")
    show_status(f"🎤 RECORDING #{n}", "Auto-continued")


def _segment_watcher():
    """Background thread: while recording, auto-split every max_seconds."""
    while True:
        time.sleep(0.5)
        with state_lock:
            if state != State.RECORDING:
                return
            if time.time() - _record_start_time >= config.max_seconds:
                _auto_split()


# === Transcription ===
# Common Whisper hallucinations on silence/noise
# Phrases that indicate Whisper is hallucinating on silence
HALLUCINATION_PHRASES = [
    "thanks for watching", "thank you for watching", "thanks for listening",
    "thank you for listening", "thank you", "thanks", "subscribe",
    "like and subscribe", "see you next time", "see you later",
    "the end", "silence", "no speech", "inaudible", "[music]", "(music)",
    "please subscribe", "don't forget to subscribe", "hit the bell",
    "leave a comment", "see you in the next", "bye bye", "good bye",
    "take care", "have a nice day", "have a good day", "peace out",
    "cheers", "ciao", "adios", "auf wiedersehen", "さようなら",
    "...", "♪", "music playing", "background noise", "applause",
]
# Single words that are hallucinations when they're the ENTIRE output
HALLUCINATION_WORDS = {
    "you", "i", "so", "uh", "um", "hmm", "huh", "ah", "oh", "bye",
    "goodbye", "thanks", "okay", "ok", "yes", "no", "yeah", "yep",
    "nope", "well", "right", "hey", "hi", "hello", "what", "hm",
}


def is_hallucination(text: str) -> bool:
    """Check if text is likely a Whisper hallucination."""
    t = text.lower().strip()
    if len(t) < 3:
        return True
    # Long runs of ONE repeated character ("ААААА...", "!!!!!") are classic
    # Whisper loop hallucinations on noise/silence - reject them outright.
    if len(t) >= 8:
        compact = t.replace(" ", "").replace("\n", "")
        if compact:
            most_common = max(set(compact), key=compact.count)
            if compact.count(most_common) / len(compact) > 0.8:
                return True
    # Check if entire text is just a hallucination word
    if t in HALLUCINATION_WORDS:
        return True
    # Check for hallucination phrases in short outputs
    if len(t) < 40:
        return any(phrase in t for phrase in HALLUCINATION_PHRASES)
    return False


def has_speech(audio: np.ndarray, threshold: float = 0.01, segment_ms: int = 50) -> bool:
    """Check if audio contains actual speech using segment-based detection.

    Instead of averaging energy over the entire recording (which dilutes
    short phrases surrounded by silence), this checks if ANY segment
    exceeds the threshold. This catches quick phrases much better.
    """
    segment_samples = int(SAMPLE_RATE * segment_ms / 1000)

    # Check each segment for speech
    for i in range(0, len(audio), segment_samples):
        segment = audio[i:i + segment_samples]
        if len(segment) < segment_samples // 2:
            continue  # Skip tiny trailing segments
        energy = np.sqrt(np.mean(segment ** 2))
        if energy > threshold:
            return True

    return False


def is_openai_api(url: str) -> bool:
    """Check if URL looks like an OpenAI-compatible API."""
    openai_patterns = ["/v1/audio/transcriptions", "/v1/audio/", "openai", "groq", "deepgram"]
    return any(p in url.lower() for p in openai_patterns)


def transcribe_api(wav_buffer: io.BytesIO) -> str:
    """Transcribe using API (supports OpenAI-compatible and custom APIs)."""
    wav_buffer.seek(0)

    headers = {}
    if is_openai_api(config.api):
        # OpenAI-compatible API format
        files = {"file": ("audio.wav", wav_buffer, "audio/wav")}
        data = {
            "model": config.api_model or "whisper-1",
            "language": config.language,
            "response_format": "json"
        }
        
        # Add Authorization header if API key is set
        if "groq" in config.api.lower():
            api_key = os.getenv("GROQ_API_KEY")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        elif "openai" in config.api.lower():
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
    else:
        # Custom API format (e.g., local faster-whisper server)
        files = {"file": ("audio.wav", wav_buffer, "audio/wav")}
        data = {"language": config.language}

    resp = requests.post(config.api, files=files, data=data, headers=headers, timeout=240)
    resp.raise_for_status()

    # Handle both JSON {"text": "..."} and plain text responses
    try:
        result = resp.json()
        return result.get("text", "").strip()
    except:
        return resp.text.strip()


def transcribe(audio: np.ndarray) -> str:
    """Transcribe audio to text."""
    if len(audio) < SAMPLE_RATE * 0.5:  # < 500ms
        return ""

    # Check if audio has enough energy (not just silence)
    if not has_speech(audio):
        return ""

    # Convert to int16 WAV
    audio_int16 = (audio * 32767).astype(np.int16)
    wav_buffer = io.BytesIO()
    wavfile.write(wav_buffer, SAMPLE_RATE, audio_int16)

    # Save pending audio BEFORE transcription (for retry on failure)
    if history:
        history.save_pending_audio(wav_buffer)

    wav_buffer.seek(0)

    if config.api:
        text = transcribe_api(wav_buffer)
    else:
        # Use local model
        wav_buffer.seek(0)
        audio_for_whisper = audio.astype(np.float32)
        segments, _ = whisper_model.transcribe(audio_for_whisper, language=config.language)
        text = " ".join(seg.text for seg in segments).strip()

    # Clear pending audio on success
    if history and text:
        history.clear_pending_audio()

    return text


# === Paste ===
def _send_ctrl_v_native():
    """Send Ctrl+V using explicit VK codes (keyboard-layout independent).

    Two traps fixed:
    1. pyautogui.hotkey('ctrl', 'v') resolves 'v' through VkKeyScanW(), which
       returns -1 when the current layout is not Latin (e.g. Russian 0x0419).
       pyautogui then silently drops the key (_pyautogui_win.py 275-277).
    2. The INPUT struct must be the full union (cbSize=40 on x64). A flat
       KEYBDINPUT-only struct gives cbSize=32 and SendInput returns
       ERROR_INVALID_PARAMETER (87) in strict targets (Electron/Chromium),
       so nothing is ever pasted. Notepad3 accepted the wrong size, which is
       why such a test looked fine.
    """
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    VK_CONTROL = 0x11
    VK_V = 0x56

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                    ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                    ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    def send(vk, up=False):
        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.u.ki.wVk = vk
        if up:
            inp.u.ki.dwFlags = KEYEVENTF_KEYUP
        return user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    # Small pause between events; strict targets (Electron) drop too-rapid input.
    try:
        if not send(VK_CONTROL) or not send(VK_V):
            return False
        time.sleep(0.03)
        send(VK_V, up=True)
        time.sleep(0.03)
        send(VK_CONTROL, up=True)
        return True
    except Exception:
        return False


def _send_vk(vk: int) -> bool:
    """Send a single key press (down+up) using explicit VK codes.

    Same layout-independent approach as _send_ctrl_v_native. Used for the
    "send" (Enter) action in the DSH composer.
    """
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                    ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                    ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    def send(vk, up=False):
        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.u.ki.wVk = vk
        if up:
            inp.u.ki.dwFlags = KEYEVENTF_KEYUP
        return user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    try:
        if not send(vk):
            return False
        time.sleep(0.03)
        send(vk, up=True)
        return True
    except Exception:
        return False


def do_send() -> bool:
    """Send the current DSH composer text: focus DSH and press Enter.

    Used by the green send button in the DSH UI (POST /send) and by the F8
    hotkey. Returns True if Enter was sent. No-op while recording or
    transcribing (the text is not in the composer yet).
    """
    global target_window
    with state_lock:
        if state != State.IDLE:
            return False  # don't send while recording/transcribing
    hwnd = find_dsh_window()
    if not hwnd:
        set_terminal_title("Мой микрофон ❌")
        show_status("❌ NO DSH", "DeepSeek Harness window not found")
        return False
    target_window = hwnd
    _restore_window(hwnd)
    time.sleep(0.1)
    _force_foreground(hwnd)
    time.sleep(0.1)
    ok = _send_vk(0x0D)  # VK_RETURN = Enter
    _log_paste(f"send enter ok={ok} fg={_get_foreground_title()!r}")
    if ok:
        beep_success()
        set_terminal_title("Мой микрофон ↩️")
        show_status("↩️ SENT", "Text sent")
    else:
        set_terminal_title("Мой микрофон ❌")
        show_status("❌ SEND FAIL", "Enter failed")
    return ok


def paste_text(text: str):
    """Paste text into the target window."""
    global _last_paste_time

    # Debounce: prevent pasting twice within PASTE_DEBOUNCE_MS
    now = time.time() * 1000
    if now - _last_paste_time < PASTE_DEBOUNCE_MS:
        if DEBUG_PASTE:
            print(f"[DEBUG] paste_text BLOCKED by debounce (delta={now - _last_paste_time:.0f}ms)")
        return  # Skip duplicate paste
    _last_paste_time = now

    if DEBUG_PASTE:
        import traceback
        print(f"[DEBUG] paste_text called at {now:.0f}ms")
        print(f"[DEBUG] text length: {len(text)}, preview: {text[:50]!r}")
        print(f"[DEBUG] call stack:\n{''.join(traceback.format_stack()[-4:-1])}")

    # Save old clipboard
    try:
        old_clipboard = pyperclip.paste()
    except:
        old_clipboard = None

    # Set new clipboard
    pyperclip.copy(text)
    time.sleep(0.05)
    # Verify the clipboard really holds our text (debug aid)
    try:
        actual = pyperclip.paste()
        _log_paste(f"clipboard_after_copy len={len(actual)} ok={actual == text}")
    except Exception as e:
        _log_paste(f"clipboard_verify_err={e}")

    # Focus original window
    focus_window(target_window)
    time.sleep(0.05)

    # Determine paste shortcut
    is_terminal = is_terminal_window(target_window) if target_window else False

    if SYSTEM == "Linux":
        key = "ctrl+shift+v" if is_terminal else "ctrl+v"
        if DEBUG_PASTE:
            print(f"[DEBUG] xdotool sending: {key} (is_terminal={is_terminal})")
        # Use --clearmodifiers to prevent interference from held modifier keys
        # Use --delay to ensure clean key release
        subprocess.run(["xdotool", "key", "--clearmodifiers", "--delay", "50", key], stderr=subprocess.DEVNULL)
        if DEBUG_PASTE:
            print(f"[DEBUG] xdotool completed")

    elif SYSTEM == "Windows":
        _log_paste(f"paste_text target={target_window} fg_before={_get_foreground_title()!r} text_len={len(text)}")
        forced = _force_foreground(target_window)
        _log_paste(f"force_foreground={forced} target={target_window} fg_after_force={_get_foreground_title()!r}")
        time.sleep(0.1)
        # Keyboard-layout-independent Ctrl+V (pyautogui drops 'v' on RU layout).
        ok = _send_ctrl_v_native()
        _log_paste(f"sendinput_ctrl_v={ok} fg_after={_get_foreground_title()!r}")

    elif SYSTEM == "Darwin":
        import pyautogui
        pyautogui.hotkey('command', 'v', interval=0.05)  # 50ms between keys for cold start reliability

    # Restore old clipboard (scale delay by text length to avoid race condition)
    # NOTE: delayed 15s and only if our text is still there, so we never wipe
    # the user's own later copy, and the dictation stays paste-able by hand.
    if old_clipboard:
        def restore():
            time.sleep(15)
            try:
                if pyperclip.paste() == text:
                    pyperclip.copy(old_clipboard)
            except:
                pass
        threading.Thread(target=restore, daemon=True).start()


# === Main Logic ===
# === DSH-window targeting + local IPC (in-UI mic button) ===
def _is_window_visible(hwnd) -> bool:
    import ctypes
    return bool(ctypes.windll.user32.IsWindowVisible(hwnd))


def _window_title(hwnd) -> str:
    import ctypes
    buf = ctypes.create_unicode_buffer(512)
    ctypes.windll.user32.GetWindowTextW(hwnd, buf, 512)
    return buf.value


def find_dsh_window():
    """Find the DeepSeek Harness top-level window handle (by process name or title).

    Tolerates a minimized/hidden DSH window: candidates are collected even when
    not currently visible, so F8 can bring DSH forward from anywhere (Start
    search, desktop, tray) instead of falling back to the foreground window.
    The best candidate wins: visible, non-empty title, otherwise any main handle.
    """
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        cands = []

        def _is_ime_window(hwnd):
            t = _window_title(hwnd).lower()
            return "ime" in t or not t  # IME/all-black helper windows

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _cb(hwnd, _lparam):
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            try:
                import psutil
                name = (psutil.Process(pid.value).name() or "").lower()
            except Exception:
                name = ""
            title = _window_title(hwnd)
            is_dsh = (
                name == "deepseek harness.exe"
                or "deepseek harness" in title.lower()
                or "deepseek-harness" in title.lower()
            )
            if is_dsh and not _is_ime_window(hwnd):
                cands.append((_is_window_visible(hwnd), title.strip() != "", hwnd))
            return True

        user32.EnumWindows(_cb, 0)
        if not cands:
            return None
        # Prefer a visible main window with a title; fall back to any handle.
        cands.sort(key=lambda c: (not c[0], not c[1]))
        return cands[0][2]
    except Exception:
        return None


def _restore_window(hwnd) -> None:
    try:
        import ctypes
        user32 = ctypes.windll.user32
        SW_SHOW, SW_RESTORE, SW_SHOWMAXIMIZED = 5, 9, 3
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)       # unminimize
        elif not user32.IsWindowVisible(hwnd):
            # "Close-to-tray" hides the DSH window entirely (not a real minimize).
            # ShowWindow(SW_SHOW) renders it wrong there; SW_RESTORE brings it
            # back properly, preserving the maximized state.
            if user32.IsZoomed(hwnd):
                user32.ShowWindow(hwnd, SW_SHOWMAXIMIZED)
            else:
                user32.ShowWindow(hwnd, SW_RESTORE)
        user32.SetForegroundWindow(hwnd)
        user32.BringWindowToTop(hwnd)
        time.sleep(0.15)
    except Exception:
        pass


# Russian keyboard layout HKL (0x0419 = language, 0x0419 = layout).
RU_HKL = 0x04190419


def _switch_layout_to_ru(hwnd):
    """Ask the target window to switch its keyboard layout to Russian.

    Clipboard paste itself is already layout-independent, but switching the
    layout afterwards keeps the user's *subsequent typing* in Russian too, so
    dictation and typing never disagree about the language.
    """
    try:
        import ctypes
        WM_INPUTLANGCHANGEREQUEST = 0x0050
        return bool(ctypes.windll.user32.PostMessageW(
            hwnd, WM_INPUTLANGCHANGEREQUEST, 0, RU_HKL))
    except Exception:
        return False


# === System tray icon (Windows, pythonw) ===
# The client is normally launched with pythonw.exe (no console window) by
# TalkType.bat. All status is then shown through the tray icon near the clock.
# The tray menu has a single "Выход" item: that is the ONLY way to quit, so the
# program never "hangs" as a full-screen console.
_tray_icon = None
_tray_icon_lock = threading.Lock()
# Currently active server model (small/medium/large-v3); drives the radio
# marker in the tray menu "Движок распознавания".
_current_model = None
# Persisted engine preference (engine.txt next to the client/server): the
# server reads it at startup so the chosen engine survives reboots.
ENGINE_FILE = Path(__file__).resolve().parent / "engine.txt"


def _save_engine(name: str) -> None:
    """Save the chosen engine so it is restored after reboot."""
    try:
        ENGINE_FILE.write_text(name.strip().lower() + "\n", encoding="utf-8")
    except Exception:
        pass


def _make_tray_image():
    """Draw a simple microphone icon (orange) without any external asset."""
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        # Mic body
        d.rounded_rectangle([24, 6, 40, 38], radius=8, fill=(217, 119, 6, 255))
        # Mic stem + stand
        d.rectangle([30, 38, 34, 50], fill=(217, 119, 6, 255))
        d.arc([16, 40, 48, 60], start=180, end=360, fill=(217, 119, 6, 255), width=5)
        return img
    except Exception:
        return None


def _tray_on_exit(icon, item):
    try:
        icon.stop()
    except Exception:
        pass
    os._exit(0)


def _pick(name):
    def _on_click(icon, item):
        switch_model(name)
    return _on_click


def _build_model_menu():
    """Submenu "Движок распознавания" — radio markers reflect the server engine."""
    import pystray
    return pystray.Menu(
        pystray.MenuItem(
            "Малый (small) — быстрый",
            _pick("small"),
            checked=lambda item: _current_model == "small",
            radio=True,
        ),
        pystray.MenuItem(
            "Средний (medium) — сбалансированный",
            _pick("medium"),
            checked=lambda item: _current_model == "medium",
            radio=True,
        ),
        pystray.MenuItem(
            "Большой (large-v3) — точный",
            _pick("large-v3"),
            checked=lambda item: _current_model == "large-v3",
            radio=True,
        ),
    )


def _build_menu():
    """Full tray menu; the "Движок" label shows the ACTIVE engine."""
    import pystray
    label = "Движок распознавания"
    if _current_model:
        label += f": {_current_model}"
    return pystray.Menu(
        pystray.MenuItem("Мой микрофон — голосовой ввод (ru)", None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem(label, _build_model_menu()),
        pystray.MenuItem(
            "Повторно вставить последнюю фразу",
            lambda icon, item: do_recover(),
        ),
        pystray.MenuItem(
            "Повторить распознавание аудио",
            lambda icon, item: do_retry(),
        ),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Выход", _tray_on_exit),
    )


def _refresh_tray_menu():
    """Rebuild the tray menu so the engine label/radio stay in sync."""
    with _tray_icon_lock:
        icon = _tray_icon
    if icon is None:
        return
    try:
        icon.menu = _build_menu()
    except Exception:
        pass


def start_tray():
    """Start the tray icon in a daemon thread (no console needed)."""
    global _tray_icon
    if SYSTEM != "Windows":
        return
    try:
        import pystray
    except Exception:
        return  # pystray not installed -> fall back to console mode
    img = _make_tray_image()
    if img is None:
        return
    try:
        icon = pystray.Icon(
            "Мой микрофон",
            img,
            "Мой микрофон — голосовой ввод (ru)",
            _build_menu(),
        )
        with _tray_icon_lock:
            _tray_icon = icon
        threading.Thread(target=icon.run, daemon=True).start()
    except Exception:
        _tray_icon = None


def _tray_set_title(title: str):
    """Mirror status into the tray tooltip (best-effort)."""
    with _tray_icon_lock:
        icon = _tray_icon
    if icon is None:
        return
    try:
        icon.title = title
    except Exception:
        pass


def paste_to_dsh(text: str) -> bool:
    """Bring the DSH window forward and paste *text* into its composer."""
    global target_window
    hwnd = find_dsh_window()
    if not hwnd:
        return False
    # Point the paste at the DSH window itself (not the foreground window, which
    # may be the Start search or the desktop), so the text lands in the DSH
    # composer even when started from anywhere.
    target_window = hwnd
    try:
        # Phase 1: bring the (possibly minimized / tray-hidden) window back and
        # let it finish redrawing BEFORE we send any keystrokes. Typing straight
        # into a still-hidden window freezes the DSH GUI thread.
        _restore_window(hwnd)
        time.sleep(0.4)
        # Phase 2: activate it. Once it is the foreground window, the paste path
        # below short-circuits its own foreground attempt
        # (GetForegroundWindow() == hwnd) and does NOT re-attach input threads,
        # which avoids the classic "window frozen after tray-restore" freeze.
        _force_foreground(hwnd)
        time.sleep(0.3)
        paste_text(text)
        if getattr(config, "auto_switch_layout", True):
            _switch_layout_to_ru(hwnd)
        beep_success()
        return True
    except Exception:
        return False


def toggle_record(remote_dsh: bool = False, auto_send: bool = False):
    """Shared F9-toggle logic, usable also from the in-UI mic via IPC.

    The RECORDING START is identical for both keys/buttons — the flag that
    matters is decided at STOP time:

    - remote_dsh=True => the dictation is pasted into the DeepSeek Harness
      window (found by title) rather than the foreground window.
    - auto_send=True  => the dictation is pasted AND sent immediately (Enter).

    So: finish with F9 / mic  → text stays in the composer (editable).
        finish with F8 / send → text is sent right away.
    Regardless of which key started the recording.

    Long dictations: if the recording exceeds max_seconds, a background
    watcher auto-splits it into segments (each saved to the segment buffer),
    so the user never has to lift a finger. On the final stop every segment is
    transcribed in order and the merged text is pasted once.
    """
    global state, _remote_dsh, _auto_send, _record_start_time, _segments
    with state_lock:
        if state == State.IDLE:
            _remote_dsh = remote_dsh
            # The outcome is decided by the STOP key, not the start key.
            _auto_send = False
            state = State.RECORDING
            _segments = []  # fresh dictation session
            _clear_segments_dir()  # drop leftovers of a crashed old session
            start_recording()
            _record_start_time = time.time()  # after the stream actually started
            threading.Thread(target=_segment_watcher, daemon=True).start()
        elif state == State.RECORDING:
            elapsed_ms = (time.time() - _record_start_time) * 1000
            if elapsed_ms < MIN_RECORD_MS and not _segments:
                # Accidental click (mouse double-click / FAB double-trigger):
                # start+stop landed within MIN_RECORD_MS. Discard silently so
                # Whisper never sees a near-empty clip and "hallucinates".
                _log_paste(f"toggle_record TOO_SHORT elapsed_ms={elapsed_ms:.0f} -> discarded")
                state = State.IDLE
                try:
                    stop_recording()
                except Exception:
                    pass
                _segments = []
                _auto_send = False
                show_status("● READY", "Press F9 to record")
                set_terminal_title("Мой микрофон - Ready")
                return
            state = State.TRANSCRIBING
            beep_processing()  # звук «конвертация началась» (оранжевый статус)
            # The STOP key decides the outcome:
            #   F9 / mic  -> paste only (editable text)
            #   F8 / send -> paste + Enter (send immediately)
            _auto_send = auto_send
            if _auto_send:
                _remote_dsh = True  # sending always targets DSH
            audio = stop_recording()
            # Final segment: keep it if it has real content (>= 500ms).
            if len(audio) >= SAMPLE_RATE * 0.5:
                _segments.append(audio)
                _save_segment_wav(audio, len(_segments))
            segments = list(_segments)
            _segments = []
            threading.Thread(
                target=transcribe_and_paste,
                args=(segments,),
                daemon=True,
            ).start()
        # TRANSCRIBING: ignore


# --- Local IPC used by the in-UI microphone button ---
IPC_PORT = 8003


class _IpcHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._cors()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("/status"):
            names = {State.IDLE: "idle", State.RECORDING: "recording",
                     State.TRANSCRIBING: "transcribing"}
            self._json(200, {"state": names.get(state, "idle")})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.startswith("/trigger"):
            length = int(self.headers.get("Content-Length") or 0)
            body = b""
            if length:
                body = self.rfile.read(length)
            try:
                data = json.loads(body.decode("utf-8") or "{}")
            except Exception:
                data = {}
            remote_dsh = bool(data.get("target") == "dsh")
            toggle_record(remote_dsh)
            names = {State.IDLE: "idle", State.RECORDING: "recording",
                     State.TRANSCRIBING: "transcribing"}
            self._json(200, {"state": names.get(state, "idle")})
            return
        if self.path.startswith("/send"):
            # Green send button in the DSH UI (and F8): first press starts the
            # recording, second press finishes it, pastes and sends (Enter).
            length = int(self.headers.get("Content-Length") or 0)
            body = b""
            if length:
                body = self.rfile.read(length)
            try:
                data = json.loads(body.decode("utf-8") or "{}")
            except Exception:
                data = {}
            remote_dsh = bool(data.get("target") == "dsh")
            toggle_record(remote_dsh=remote_dsh, auto_send=True)
            names = {State.IDLE: "idle", State.RECORDING: "recording",
                     State.TRANSCRIBING: "transcribing"}
            self._json(200, {"state": names.get(state, "idle")})
            return
        self._json(404, {"error": "not found"})


def start_ipc_server():
    """Run the local IPC server in a daemon thread (127.0.0.1:8003)."""
    try:
        server = ThreadingHTTPServer(("127.0.0.1", IPC_PORT), _IpcHandler)
    except Exception:
        return
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
def transcribe_and_paste(segments: list[np.ndarray]):
    """Background thread: transcribe every segment in order, merge, and paste.

    Long dictations are split into several segments (auto-split or manual);
    each segment is transcribed separately and the texts are joined with a
    space so the whole thing reads as one dictation. If a segment yields no
    speech it is skipped, the rest is still pasted.

    If the session was started in auto-send mode (green button / F8), the
    text is sent immediately after pasting (Enter).
    """
    global state, _remote_dsh, _auto_send
    auto_send = _auto_send
    _auto_send = False  # consume the flag for this session
    try:
        texts: list[str] = []
        for i, audio in enumerate(segments):
            t = transcribe(audio)
            if t and not is_hallucination(t):
                texts.append(t)
            else:
                _log_paste(f"segment {i} rejected: len={len(t) if t else 0} preview={(t or '')[:50]!r}")
        text = " ".join(texts).strip()
        if text:
            if _remote_dsh:
                _remote_dsh = False
                if not paste_to_dsh(" " + text):  # bring DSH forward and paste
                    paste_text(" " + text)        # fallback: foreground window
            else:
                paste_text(" " + text)  # Space to separate from previous
            # Save to history for recovery
            if history:
                history.add(text)
            _clear_segments_dir()  # segments were transcribed successfully
            if auto_send:
                # Send immediately: focus the paste target and press Enter.
                time.sleep(0.1)
                _send_vk(0x0D)  # VK_RETURN
                _log_paste("auto_send Enter after paste")
                set_terminal_title("Мой микрофон ↩️")
                show_status("↩️ SENT", text[:50])
            else:
                beep_success()
                set_terminal_title("Мой микрофон ✅")
                show_status("✅ DONE", text[:50])
        else:
            _log_paste(f"transcribe REJECTED all segments ({len(segments)})")
            set_terminal_title("Мой микрофон")
            show_status("❌ NO SPEECH", "Nothing detected")
            # Clear pending audio - no point retrying silence
            if history:
                history.clear_pending_audio()
    except Exception as e:
        set_terminal_title("TalkType ❌")
        show_status("❌ FAILED", str(e)[:50])
        # Keep segment WAVs + pending audio for retry - don't clear them
    finally:
        with state_lock:
            state = State.IDLE
        # Reset to ready after a moment
        time.sleep(1.5)
        set_terminal_title("Мой микрофон - Ready")
        show_status("● READY", "Press F9 to record")


def get_hotkey(key_name: str):
    """Convert key name string to pynput key."""
    key_name = key_name.lower().strip()
    key_map = {
        "f1": keyboard.Key.f1, "f2": keyboard.Key.f2, "f3": keyboard.Key.f3,
        "f4": keyboard.Key.f4, "f5": keyboard.Key.f5, "f6": keyboard.Key.f6,
        "f7": keyboard.Key.f7, "f8": keyboard.Key.f8, "f9": keyboard.Key.f9,
        "f10": keyboard.Key.f10, "f11": keyboard.Key.f11, "f12": keyboard.Key.f12,
    }
    return key_map.get(key_name, keyboard.Key.f9)


def create_hotkey_handler(hotkey, send_key=None):
    """Create the hotkey handler function.

    - F9 (config.hotkey): toggles recording; finishing with F9 pastes only.
    - F8 (send_key, default from config hotkeys.send): toggles recording;
      finishing with F8 pastes and sends (Enter).
    The start key does not matter — only the key used to stop decides.
    """
    def on_press(key):
        global _last_hotkey_time, _last_send_time
        now = time.time() * 1000

        if key == hotkey:
            # Debounce: ignore rapid key repeats
            if now - _last_hotkey_time < HOTKEY_DEBOUNCE_MS:
                _log_paste(f"hotkey F9 debounced")
                return
            _last_hotkey_time = now
            _log_paste(f"hotkey F9 pressed -> toggle_record(auto_send=False)")
            toggle_record(remote_dsh=False, auto_send=False)
            return

        if send_key is not None and key == send_key:
            if now - _last_send_time < SEND_DEBOUNCE_MS:
                _log_paste(f"hotkey F8 debounced")
                return
            _last_send_time = now
            _log_paste(f"hotkey F8 pressed -> toggle_record(auto_send=True)")
            toggle_record(remote_dsh=True, auto_send=True)

    return on_press


def do_recover() -> bool:
    """Re-paste the last successful transcription (F8 / tray menu).

    Returns True if a phrase was actually re-pasted, False otherwise. Used
    both by the F8 hotkey handler and by the tray context-menu item, so the
    "extreme case" recovery is always one click away in the menu.
    """
    global target_window
    with state_lock:
        if state != State.IDLE:
            return False  # Only recover when idle
    if not history:
        return False
    last_text = history.get_last()
    if not last_text:
        show_status("❌ NO HISTORY", "Nothing to recover")
        return False
    # Store the current window so we know where to paste back
    target_window = get_active_window()
    # Re-paste the last transcription
    paste_text(" " + last_text)
    beep_success()
    set_terminal_title("Мой микрофон ↩️")
    show_status("↩️ RECOVERED", last_text[:50])
    return True


def do_retry() -> bool:
    """Re-transcribe from saved pending audio (F7 / tray menu).

    Returns True if a retried phrase was pasted, False otherwise. Used both
    by the F7 hotkey handler and by the tray context-menu item.
    """
    global target_window
    with state_lock:
        if state != State.IDLE:
            return False  # Only retry when idle
    if not history:
        return False
    pending = history.get_pending_audio()
    if not pending:
        show_status("❌ NO PENDING", "Nothing to retry")
        return False
    # Store the current window so we know where to paste back
    target_window = get_active_window()
    # Re-transcribe from saved WAV
    set_terminal_title("Мой микрофон 🔄")
    show_status("🔄 RETRYING", "Re-transcribing...")
    try:
        wav_buffer = io.BytesIO(pending)
        if config.api:
            text = transcribe_api(wav_buffer)
        else:
            # Load audio from WAV for local transcription
            wav_buffer.seek(0)
            # Skip WAV header (44 bytes) and convert to float32
            audio = np.frombuffer(wav_buffer.read()[44:], dtype=np.int16).astype(np.float32) / 32767
            segments, _ = whisper_model.transcribe(audio, language=config.language)
            text = " ".join(seg.text for seg in segments).strip()
        if text and not is_hallucination(text):
            paste_text(" " + text)
            if history:
                history.add(text)
                history.clear_pending_audio()
            beep_success()
            set_terminal_title("Мой микрофон ✅")
            show_status("✅ RETRIED", text[:50])
            return True
        else:
            show_status("❌ NO SPEECH", "")
            if history:
                history.clear_pending_audio()
    except Exception as e:
        set_terminal_title("Мой микрофон ❌")
        show_status("❌ RETRY FAILED", str(e)[:30])
        # Keep pending audio for another retry attempt
    return False


def create_recovery_handler(recovery_key):
    """Create the recovery hotkey handler (re-paste last transcription)."""
    def on_press(key):
        if key != recovery_key:
            return
        do_recover()

    return on_press


def create_retry_handler(retry_key):
    """Create the retry hotkey handler (re-transcribe from saved audio)."""
    def on_press(key):
        if key != retry_key:
            return
        do_retry()

    return on_press


def switch_model(name: str):
    """Switch the Whisper server model by name (small/medium/large-v3).

    Used by the tray menu ("Движок распознавания"). The server preloads the
    new model before answering, so the very first switch takes a few seconds,
    later switches are instant. Updates the tray tooltip so the menu's radio
    marker (_current_model) stays in sync.
    """
    global _current_model
    if not config.api:
        set_terminal_title("Мой микрофон ❌")
        show_status("❌ LOCAL MODE", "Model switch needs API server")
        return
    base = config.api.rsplit("/transcribe", 1)[0] if config.api.endswith("/transcribe") else config.api.rstrip("/")
    set_terminal_title(f"Мой микрофон 🧠 {name}")
    show_status(f"🧠 MODEL: {name}", "Loading...")
    try:
        r = requests.post(base + "/model", json={"model": name}, timeout=180)
        r.raise_for_status()
        new_cur = r.json().get("current", name)
        _current_model = new_cur
        _save_engine(new_cur)
        _refresh_tray_menu()
        set_terminal_title(f"Мой микрофон 🧠 {new_cur}")
        show_status(f"✅ MODEL: {new_cur}", "Ready")
    except Exception as e:
        set_terminal_title("Мой микрофон ❌")
        show_status("❌ MODEL FAIL", str(e)[:30])


def refresh_current_model():
    """Fetch the active model from the server into _current_model (best-effort).

    Runs once at startup so the tray radio marker shows the right engine.
    """
    global _current_model
    if not config.api:
        return
    base = config.api.rsplit("/transcribe", 1)[0] if config.api.endswith("/transcribe") else config.api.rstrip("/")
    for _attempt in range(5):
        try:
            r = requests.get(base + "/model", timeout=5)
            r.raise_for_status()
            _current_model = r.json().get("current")
            _refresh_tray_menu()
            return
        except Exception:
            time.sleep(2)


class _WindowsLock:
    def __init__(self, handle):
        self._handle = handle

    def close(self):
        import ctypes
        if self._handle:
            ctypes.windll.kernel32.CloseHandle(self._handle)
            self._handle = None


def acquire_instance_lock():
    """Ensure only one instance of TalkType runs at a time."""
    lock_file = Path.home() / ".cache" / "talktype" / "talktype.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)

    if SYSTEM == "Windows":
        import ctypes
        handle = ctypes.windll.kernel32.CreateMutexW(None, True, "TalkTypeSingleInstance")
        if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
            try:
                with open(lock_file, 'r') as f:
                    pid = f.read().strip()
                print(f"Мой микрофон уже запущен (PID {pid})")
            except Exception:
                print("Мой микрофон уже запущен")
            ctypes.windll.kernel32.CloseHandle(handle)
            sys.exit(1)
        try:
            with open(lock_file, 'w') as f:
                f.write(str(os.getpid()))
        except Exception:
            pass
        return _WindowsLock(handle)
    else:
        import fcntl
        lock_fd = open(lock_file, 'w')
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_fd.write(str(os.getpid()))
            lock_fd.flush()
            return lock_fd
        except BlockingIOError:
            try:
                with open(lock_file, 'r') as f:
                    pid = f.read().strip()
                print(f"Мой микрофон уже запущен (PID {pid})")
            except Exception:
                print("Мой микрофон уже запущен")
            sys.exit(1)


def main():
    global config, history

    # pythonw.exe (no console) may leave sys.stdout/stderr as None. Give them a
    # real sink so print()/show_status() never crash when the bat runs without
    # a log redirect (e.g. manual launch).
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="replace")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="replace")
    # Redirected logs default to the ANSI codepage (cp1251), which cannot encode
    # emoji (🎤 etc.) used in status lines. Force UTF-8 with error replacement so
    # print() never raises UnicodeEncodeError inside the hotkey callback (that
    # killed the whole process once: listener died -> port 8003 went down).
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    # Ensure single instance
    lock_fd = acquire_instance_lock()
    atexit.register(lambda: lock_fd.close())

    # Check for first run or --setup flag
    if "--setup" in sys.argv or not CONFIG_PATH.exists():
        try:
            from setup_wizard import run_wizard
            result = run_wizard()
            # run_wizard returns (config, should_run)
            if isinstance(result, tuple):
                _, should_run = result
                if not should_run:
                    sys.exit(0)
        except ImportError:
            print("Setup wizard not available. Using defaults.")
        except KeyboardInterrupt:
            print("\nSetup cancelled.")
            sys.exit(0)

    config = parse_args()
    history = TranscriptionHistory(max_entries=config.history_limit)

    # Tray icon (Windows): shows status near the clock, "Выход" is the only exit.
    start_tray()

    # Ask the server which model is active so the tray radio marker is correct.
    threading.Thread(target=refresh_current_model, daemon=True).start()

    # Local IPC server so the in-UI microphone button can start/stop a
    # dictation / target the DSH window (127.0.0.1:8003).
    start_ipc_server()

    print("Мой микрофон — голосовой ввод (ru)")
    print("=" * 45)
    print(f"System: {SYSTEM}")

    check_dependencies()
    load_whisper_model()

    hotkey = get_hotkey(config.hotkey)
    send_key = get_hotkey(config.send_hotkey)
    set_terminal_title("TalkType - Ready")

    if config.minimal:
        show_status("● READY", f"Press {config.hotkey.upper()} to record")
    else:
        print(f"\nReady! Press {config.hotkey.upper()} to record. F8 — сразу отправить текст в DSH. Повторная вставка и повторное распознавание — через трей («Повторно вставить последнюю фразу» / «Повторить распознавание аудио»).")
        print("Press Ctrl+C to exit.\n")

    # F9 — запись (единственная рабочая клавиша записи). F8 — «отправить»:
    # фокусирует DSH и нажимает Enter, чтобы текущий текст из поля сразу
    # ушёл. F7 отключён — повторное распознавание через трей.
    record_handler = create_hotkey_handler(hotkey, send_key)

    # Use signal handler for clean Ctrl+C exit
    import signal
    def signal_handler(sig, frame):
        print("\nBye!")
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)

    with keyboard.Listener(on_press=record_handler) as listener:
        listener.join()


if __name__ == "__main__":
    main()
