#!/bin/bash
# OpenBMI locked test: run ONCE. Creates TEST_OPENED (code hashes + time), then the frozen final models (FROZEN.md).
set -e; cd "$(dirname "$0")"; PY=${PY:-python}; export PYTHONWARNINGS=ignore
[ -e TEST_OPENED ] && { echo "locked test already opened"; exit 1; }
{ date; shasum -a 256 cdlib.py train_tf.py classical.py PROTOCOL.md FROZEN.md split.json; } > TEST_OPENED
$PY -u classical.py --final
for s in 0 1 2; do for cfg in "--calib=none" "--calib=ea_rest" "--calib=ea_rest --rc" "--calib=ea_task20"; do $PY -u train_tf.py $cfg --final --seed=$s; done; done
$PY -u train_tf.py --calib=psub_rest --final --seed=0
$PY -u train_tf.py --calib=ea_task --final --seed=0
$PY -u final_stats.py
