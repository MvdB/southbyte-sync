#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# xet liefert hier 0–5 MB/s, klassisches HTTP 27 MB/s je Datei (gemessen 04.12.2026).
# Gilt für Cron und manuellen Start; einmalig mit HF_HUB_DISABLE_XET=0 wieder an.
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
.venv-linux/bin/python hf_sync.py "$@"
