#!/usr/bin/env bash
# 一鍵：跑 Artificial Dopamine agent 玩迷宮，用 matplotlib 畫成動畫並錄成影片，最後自動開啟。
# 用法： ./run_demo.sh
cd "$(dirname "$0")"
TF_CPP_MIN_LOG_LEVEL=3 PYTHONPATH=. ./.venv/bin/python play_demo.py
# 自動開啟產生的影片（mp4 優先，否則 gif）
if [ -f ad_demo.mp4 ]; then
  open ad_demo.mp4
elif [ -f ad_demo.gif ]; then
  open ad_demo.gif
fi
