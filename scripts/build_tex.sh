#!/usr/bin/env bash
# Build the LaTeX documents (report, final deck, talk script, check-in deck) with latexmk.
# Figures are tracked in figures/; regenerate them with the scripts listed in README.md.
#   scripts/build_tex.sh            # all documents
#   scripts/build_tex.sh slides/final.tex paper/main.tex
#   scripts/build_tex.sh clean      # remove LaTeX build files
set -euo pipefail
cd "$(dirname "$0")/.."

DOCS=(paper/main.tex slides/final.tex slides/script.tex slides/checkin.tex)

if [[ "${1:-}" == "clean" ]]; then
    for tex in "${DOCS[@]}"; do
        (cd "$(dirname "$tex")" && latexmk -C -quiet "$(basename "$tex")")
    done
    exit 0
fi

(( $# )) && DOCS=("$@")
for tex in "${DOCS[@]}"; do
    echo "building $tex"
    (cd "$(dirname "$tex")" && latexmk -pdf -interaction=nonstopmode -halt-on-error -quiet "$(basename "$tex")")
done
