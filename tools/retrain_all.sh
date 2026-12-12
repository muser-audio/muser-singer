#!/bin/sh
# 三种方法从头训练，一个接一个（不同时跑，时间才可比）。默认只用平着念的录音。
# 用法：tools/retrain_all.sh <歌手>     各自用了多少秒记在 <歌手目录>/re_times.txt，日志在 re_*.log
cd "$(dirname "$0")/.."; S=${1:?歌手名}; L=$(python3 -c "from common import singer_dir; print(singer_dir('$S'))")
t() { date +%s; }
rm -f "$L/re_times.txt" "$L/model_gan.pt"
a=$(t); python3 trainer.py "$S" --method mel --steps 12000 > "$L/re_mel.log" 2>&1; b=$(t); echo "mel $((b-a))" >> "$L/re_times.txt"
a=$(t); python3 trainer.py "$S" --method ddsp --steps 16000 > "$L/re_ddsp.log" 2>&1; b=$(t); echo "ddsp $((b-a))" >> "$L/re_times.txt"
a=$(t); python3 trainer.py "$S" --method ddsp-gan --steps 5000 > "$L/re_gan.log" 2>&1; b=$(t); echo "ddsp-gan $((b-a))" >> "$L/re_times.txt"
echo ALLDONE >> "$L/re_times.txt"
