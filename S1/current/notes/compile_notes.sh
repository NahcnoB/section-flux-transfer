#!/bin/sh
# Rebuild from Technical_Notes.tex and Attribution.pdf in this directory.
set -eu
cd "$(dirname "$0")"
for pass in 1 2; do
  pdflatex -interaction=nonstopmode -halt-on-error Technical_Notes.tex
done
