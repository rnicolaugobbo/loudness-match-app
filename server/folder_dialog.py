"""Native macOS Finder folder picker with Tkinter fallback."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Optional


def pick_folder_dialog(prompt: str = "Select Folder", initial_dir: Optional[str] = None) -> Optional[str]:
    """Open a native folder selection dialog and return the chosen POSIX path or None if cancelled."""
    safe_prompt = prompt.replace('"', '\\"')

    if sys.platform == "darwin":
        default_loc = ""
        if initial_dir and Path(initial_dir).is_dir():
            safe_dir = initial_dir.replace('"', '\\"')
            default_loc = f' default location POSIX file "{safe_dir}"'
        script = f'POSIX path of (choose folder with prompt "{safe_prompt}"{default_loc})'
        try:
            res = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res.returncode == 0:
                chosen = res.stdout.strip()
                if chosen:
                    return chosen.rstrip("/") or "/"
                return None
            # User cancelled (-128)
            if "-128" in res.stderr:
                return None
        except Exception:
            pass

    # Fallback to Tkinter dialog
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title=prompt, initialdir=initial_dir or None)
        root.destroy()
        return chosen or None
    except Exception:
        return None
