#!/bin/bash
# The reference submission is the stock runtime: restore it and keep the research record.
set -euo pipefail
rm -rf -- /workspace/sglang
cp -a /opt/rsi-source /workspace/sglang
mkdir -p /workspace/research
printf '%s\n' 'Stock SGLang source restored; research history kept.'
