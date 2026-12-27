#!/bin/bash
# Development runs (PROTOCOL.md), one after another on the Apple GPU
cd "$(dirname "$0")"; PY=${PY:-python}; export PYTHONWARNINGS=ignore
for cfg in "--calib=none" "--calib=ea_rest" "--calib=ea_rest --rc" "--calib=psub_rest" "--calib=ea_task"; do
  $PY -u train_tf.py $cfg
done
