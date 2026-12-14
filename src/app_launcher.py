"""Smart Antigravity launcher: focuses existing window or launches executable."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class LaunchResult:
    status: str  # "focused" | "launched" | "cooldown" | "not_found" | "error"
    message: str


class AntigravityLauncher:
    """Finds, focuses, or launches the Antigravity desktop application on Windows."""

    def __init__(
        self,
        candidate_paths: Iterable[str],
        cooldown_seconds: float = 6.0,
    ) -> None:
        self.candidate_paths = list(candidate_paths)
        self.cooldown_seconds = cooldown_seconds
        self._last_trigger_time: float = -1e9
        self._resolved_path: Optional[Path] = self.find_executable()

    @property
    def executable_path(self) -> Optional[Path]:
        return self._resolved_path

    def cooldown_remaining(self, now: Optional[float] = None) -> float:
        current = time.monotonic() if now is None else now
        remaining = self.cooldown_seconds - (current - self._last_trigger_time)
        return max(0.0, remaining)

    def find_executable(self) -> Optional[Path]:
        for raw_path in self.candidate_paths:
            expanded = Path(os.path.expandvars(os.path.expanduser(raw_path)))
            if expanded.is_file():
                return expanded

        for cli_name in ("Antigravity.exe", "antigravity"):
            found = shutil.which(cli_name)
            if found:
                return Path(found)

        local_programs = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs"
        if local_programs.is_dir():
            for child in local_programs.iterdir():
                if child.is_dir() and "antigravity" in child.name.lower():
                    candidate = child / "Antigravity.exe"
                    if candidate.is_file():
                        return candidate
        return None

    def _find_running_window(self) -> Optional[int]:
        """Find a visible top-level window belonging to Antigravity.exe."""
        if os.name != "nt":
            return None

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        own_pid = os.getpid()
        matched_hwnd: list[int] = []

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _get_process_exe_name(pid: int) -> str:
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return ""
            try:
                buf_len = ctypes.c_uint32(1024)
                buf = ctypes.create_unicode_buffer(1024)
                if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
                    return Path(buf.value).name.lower()
                return ""
            finally:
                kernel32.CloseHandle(handle)

        def _callback(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True

            pid = ctypes.c_uint32(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value == own_pid or pid.value == 0:
                return True

            title_len = user32.GetWindowTextLengthW(hwnd)
            if title_len <= 0:
                return True

            exe_name = _get_process_exe_name(pid.value)
            if exe_name == "antigravity.exe":
                matched_hwnd.append(hwnd)
                return False
            return True

        user32.EnumWindows(EnumWindowsProc(_callback), 0)
        return matched_hwnd[0] if matched_hwnd else None

    def _focus_window(self, hwnd: int) -> bool:
        """Restore (if minimized) and bring a Windows HWND to the foreground."""
        if os.name != "nt":
            return False

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        SW_RESTORE = 9
        SW_SHOW = 5

        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        else:
            user32.ShowWindow(hwnd, SW_SHOW)

        fg_hwnd = user32.GetForegroundWindow()
        fg_thread = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        target_thread = user32.GetWindowThreadProcessId(hwnd, None)
        cur_thread = kernel32.GetCurrentThreadId()

        attached_fg = False
        attached_target = False
        try:
            if fg_thread and fg_thread != cur_thread:
                attached_fg = bool(user32.AttachThreadInput(cur_thread, fg_thread, True))
            if target_thread and target_thread != cur_thread:
                attached_target = bool(user32.AttachThreadInput(cur_thread, target_thread, True))

            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        finally:
            if attached_target:
                user32.AttachThreadInput(cur_thread, target_thread, False)
            if attached_fg:
                user32.AttachThreadInput(cur_thread, fg_thread, False)
        return True

    def trigger(self, now: Optional[float] = None) -> LaunchResult:
        current = time.monotonic() if now is None else now
        rem = self.cooldown_remaining(current)
        if rem > 0:
            return LaunchResult(
                status="cooldown",
                message=f"Cooldown aktif ({rem:.1f}s)",
            )

        self._last_trigger_time = current

        hwnd = self._find_running_window()
        if hwnd is not None:
            try:
                self._focus_window(hwnd)
                return LaunchResult(
                    status="focused",
                    message="Antigravity sudah aktif -> jendela difokuskan!",
                )
            except Exception as exc:
                return LaunchResult(
                    status="error",
                    message=f"Gagal memfokuskan Antigravity: {exc}",
                )

        if self._resolved_path is None or not self._resolved_path.is_file():
            self._resolved_path = self.find_executable()

        if self._resolved_path is None:
            return LaunchResult(
                status="not_found",
                message="Antigravity.exe tidak ditemukan (cek config.json)",
            )

        try:
            creation_flags = 0
            if os.name == "nt":
                creation_flags = (
                    getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                )
            subprocess.Popen(
                [str(self._resolved_path)],
                creationflags=creation_flags,
                close_fds=True,
            )
            return LaunchResult(
                status="launched",
                message="Membuka aplikasi Antigravity...",
            )
        except OSError as exc:
            return LaunchResult(
                status="error",
                message=f"Gagal membuka Antigravity: {exc}",
            )
