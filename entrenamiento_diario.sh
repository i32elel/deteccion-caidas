#!/usr/bin/env bash
# Lo lanza el temporizador cada noche: importa vídeos nuevos y reentrena.
cd "$(dirname "$0")"
LOG="logs/diario_$(date +%Y%m%d).log"
mkdir -p logs
{
  echo "=== $(date) ==="
  .venv/bin/python importar_videos.py
  .venv/bin/python entrenar.py
} >> "$LOG" 2>&1
