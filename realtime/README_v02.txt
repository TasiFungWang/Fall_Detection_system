Realtime System v0.2 — 開發驗證套件
將三個 .py 檔案解壓縮到 fall_detection2/realtime/，與原本 realtime_joint9.py 並列。
保持原始模型、原始錄影資料與原始 batch_webcam_eval.py 不變。
執行：
  conda activate fall
  python batch_webcam_eval_v2.py
先測 15 段：
  python batch_webcam_eval_v2.py --mode fall
指定版本：
  python batch_webcam_eval_v2.py --variants baseline A B C D
可選初始目標 ROI（歸一化座標 x1 y1 x2 y2，僅首次選取使用，預設不用）：
  python batch_webcam_eval_v2.py --roi 0.1 0.1 0.9 1.0
不同視角不一定適用相同 ROI，初次測試不要設定。
版本：
 baseline 原始 Session 與 AdaptiveAlarm。
 A 短骨架時間窗暖機、EMA tau=.15s、無 fast branch。
 B A + 目標 ID 鎖定、短暫遮擋重連（重建 buffer）、有效骨架至少 6 點。
 C B + 髖部垂直位移、軀幹角度的有限分數修正（實驗性，不判定人的意圖）。
 D C + 快慢雙路：高分 .65 或 threshold+.25（取較高）持續 .10s，
   一般分數持續 .45s。所有版本使用同一組 YOLO 追蹤輸出。
B~D 保守鎖定目標：若長期消失而不能安全重連，維持 UNKNOWN，
不自動挑另一個背景人物。初始仍可能選錯人，並非完整多人追蹤。
警報事件可重新觸發；latched 欄位一旦觸發即保留，UNKNOWN 不清除 latch。
目前沒有硬體或即時介面改動，先做批次實驗。
排除標籤：slow_collapse_sim，只排除主要評估，保留在 all_including_slow。
輸出 webcam_eval_v2_outputs/<timestamp>/
 metrics.csv：variant、scope、group 各組指標，primary/all 為主要比較。
 clip_results.csv：每影片每版本，prediction、ready_coverage、unknown_fraction、警報時間。
 excluded_clips.csv：排除影片；pose_quality.csv：原錄影骨架統計。
 samples/<clip_id>/<variant>/samples.csv：分數、警報、追蹤、動作輔助。
 errors.csv：有異常才產生。run_config.json：設定。
空白 prediction 代表完全無可用判斷，單獨統計，不當作正常；
部分未知時間也須檢視 ready_coverage，不應只看 FPR。
pre_cue / post_cue 只是以錄影提示音時間為界，不等於實際事件時間。
原本 95 段已經查看過結果，現在是開發驗證集，不是獨立測試集。
此套件僅語法及部分邏輯測試，沒有使用真實 checkpoint 進行端到端推論。
