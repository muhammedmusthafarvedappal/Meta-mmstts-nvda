# -*- coding: utf-8 -*-
"""Runs when NVDA removes the add-on: delete every downloaded file (voices, numpy)."""
import os
import shutil


def onUninstall():
    try:
        import globalVars
        base = globalVars.appArgs.configPath
    except Exception:
        return
    shutil.rmtree(os.path.join(base, "MMSTTS"), ignore_errors=True)
