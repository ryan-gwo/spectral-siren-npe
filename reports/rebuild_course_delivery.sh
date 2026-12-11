#!/bin/bash
# Rebuild the frozen course delivery from existing results. No research jobs.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHON=${SPECTRAL_PYTHON:-"$ROOT/.venv/bin/python"}
XELATEX=${SPECTRAL_XELATEX:-/Library/TeX/texbin/xelatex}
NODE_DEPS="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
if [[ -z "${NODE_PATH:-}" && -d "$NODE_DEPS" ]]; then
  export NODE_PATH="$NODE_DEPS"
fi
LOGS="$ROOT/results/logs/course_delivery"
mkdir -p "$LOGS/fontconfig"

"$PYTHON" reports/build_delivery_assets.py
node reports/build_course_slides.cjs
(
  cd reports
  pandoc technical_report.md --resource-path=.:.. --pdf-engine="$XELATEX" \
    -o technical_report.pdf > "$LOGS/report_pdf.log" 2>&1
  pandoc speaker_notes.md --pdf-engine="$XELATEX" \
    -o speaker_notes.pdf > "$LOGS/speaker_pdf.log" 2>&1
  pandoc qa_preparation.md --pdf-engine="$XELATEX" \
    -V documentclass=scrartcl -V mainfont='Microsoft YaHei' \
    -V sansfont='Microsoft YaHei' -V CJKmainfont='Microsoft YaHei' \
    -V geometry:margin=24mm -V lang=zh-CN \
    -o qa_preparation.pdf > "$LOGS/qa_pdf.log" 2>&1
)

"$PYTHON" - "$LOGS/fontconfig/fonts.conf" <<'PY'
from pathlib import Path
import sys
from xml.sax.saxutils import escape
directories = [Path.home() / 'Library/Fonts', Path('/Library/Fonts'), Path('/System/Library/Fonts')]
body = ''.join('<dir>' + escape(str(p)) + '</dir>' for p in directories)
body += '<cachedir prefix="xdg">fontconfig</cachedir>'
body += '<match target="pattern"><test name="lang"><string>zh-cn</string></test>'
body += '<edit name="family" mode="prepend" binding="strong"><string>Microsoft YaHei</string></edit></match>'
Path(sys.argv[1]).write_text('<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>' + body + '</fontconfig>')
PY
CODEX_SOFFICE="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/soffice"
if [[ -n "${SPECTRAL_SOFFICE:-}" ]]; then
  SOFFICE="$SPECTRAL_SOFFICE"
elif command -v soffice >/dev/null 2>&1; then
  SOFFICE=$(command -v soffice)
elif [[ -x "$CODEX_SOFFICE" ]]; then
  SOFFICE="$CODEX_SOFFICE"
else
  SOFFICE=/Applications/LibreOffice.app/Contents/MacOS/soffice
fi
FONTCONFIG_FILE="$LOGS/fontconfig/fonts.conf" FONTCONFIG_PATH="$LOGS/fontconfig" SAL_VCLPLUGIN=svp \
  "$SOFFICE" -env:UserInstallation=file:///tmp/spectral-siren-course-final \
    --headless --convert-to pdf --outdir reports reports/spectral_siren_course_talk.pptx \
    > "$LOGS/slides_pdf.log" 2>&1
printf '%s\n' 'Rebuilt the course PPTX and four PDFs. Check rendered pages after any content change.'
