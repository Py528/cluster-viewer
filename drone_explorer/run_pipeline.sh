#!/bin/zsh
# Runs the full pipeline to completion, logging to pipeline.log and writing a
# pipeline.done sentinel at the end. Detached so it survives on its own.
cd /Users/pranavshinde/Developer/cluster_viewer/drone_explorer || exit 1
PY=../.venv/bin/python
rm -f pipeline.done
{
  echo "=== pipeline start $(date) ==="
  $PY step1_extract.py && \
  $PY step2_attributes.py && \
  $PY step3_embed.py && \
  $PY step4_cluster.py
  rc=$?
  echo "=== pipeline end $(date) exit=$rc ==="
} > pipeline.log 2>&1
touch pipeline.done