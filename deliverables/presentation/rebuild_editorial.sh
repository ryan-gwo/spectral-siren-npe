#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    printf 'Usage: %s OUTPUT_DIRECTORY [ARTIFACT_MODULE]\n' "$0" >&2
    exit 2
fi
root="$(cd "$(dirname "$0")/../.." && pwd)"
out="$(mkdir -p "$1" && cd "$1" && pwd)"
python="$root/.venv/bin/python"
artifact="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs"
if [ "$#" -ge 2 ]; then
    artifact="$2"
fi
if [ -e "$out/spectral_siren_cosmology.key" ] || [ -e "$out/spectral_siren_cosmology.pdf" ]; then
    printf 'Choose an output directory without an existing course deck or PDF.\n' >&2
    exit 1
fi
scratch="$(mktemp -d /tmp/spectral-siren-editorial.XXXXXX)"
figures="$root/deliverables/figures/presentation_quality/editorial"

cd "$root"
"$python" deliverables/presentation/render_editorial.py --out "$figures"
node deliverables/presentation/build_editorial.mjs \
    "$root" "$scratch/slide_geometry.pptx" "$scratch/placements.json" "$artifact"
"$python" deliverables/presentation/format_scientific_text.py \
    "$scratch/slide_geometry.pptx" "$scratch/slide_typeset.pptx"
osascript -l JavaScript deliverables/presentation/build_keynote.js \
    "$scratch/slide_typeset.pptx" "$scratch/placements.json" \
    "$root/deliverables/presentation/speaker_notes_zh.md" "$figures" \
    "$out/spectral_siren_cosmology.key" "$out/spectral_siren_cosmology.pdf" > "$out/native_readback.json"
printf 'Native Keynote and its PDF saved in %s\n' "$out"
