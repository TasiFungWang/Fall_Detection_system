Realtime v0.4 — System Integration Ready (development prototype)

安裝：將四個 .py 放在原專案 realtime 資料夾，保留 v0.3、alarm_v2.py、tracking_manager.py、realtime_joint9.py 及原始 v0.9 D checkpoint。
不需要重新訓練、不需要安裝新套件。
預設 camera=0（依最後實測），prep=10，legacy（原 v0.3 採樣），baseline tracking。
conda activate fall
python realtime_joint9_v04.py
外接鏡頭：python realtime_joint9_v04.py --camera 1
完全保留舊取樣對照：python realtime_joint9_v04.py --scheduler legacy
實驗追蹤：python realtime_joint9_v04.py --tracking adaptive
可選 ROI：--tracking adaptive --roi 0.05 0.05 0.95 0.95（正規化座標，僅示例，需按畫面調整）

10 秒倒數後連續監控。Q 結束；A 人工解除鎖定警報（AI 仍為 FALL 時拒絕解除）。
沒有自動警報音，只有準備/開始/結束提示音。
AI 狀態與鎖定警報分離。原始 new_alarm 保留，每次觸發有 trigger_id；同一尚未確認的警報以同一 event_id 記錄 OPEN/REPEAT，不能把 incident_count 當跌倒次數。
程序結束時保留未確認狀態並寫入 SESSION_END_PENDING；重新啟動不會自動恢復舊警報（尚未建立跨程序事件資料庫）。
選用 adaptive 追蹤仍是單人，沒有身份保證；ID 改變重建模型緩衝，不跨人串接。
grid 以固定目標時間槽取樣，使用真實時間戳，不補造遺失影格；硬體不足時無法保證 10Hz。

輸出：專案根目錄 realtime_v04_outputs/時間戳/
samples.csv、events.jsonl、system_state.json（最新快照）、summary.json、config.json。
未開始即取消不產生完整測試資料。system_state.json 用於後續整合；讀取時需檢查 running、時間戳與檔案新鮮度，不可把未更新檔案當正常。
批次測試（建議先只測 fall）：python batch_webcam_eval_v04.py --mode fall
全部：python batch_webcam_eval_v04.py
快速比較：python batch_webcam_eval_v04.py --mode fall --variants legacy grid
每種模式獨立追蹤，需重新跑 YOLO。主評估排除 slow_collapse_sim，仍保留完整結果。
輸出 realtime/webcam_eval_v04_outputs/時間戳/metrics.csv、clip_results.csv、samples 等。
自測：python test_system_v04.py
使用上次 CSV：python test_system_v04.py --samples "舊 samples.csv 的完整路徑"
六項純 Python 單元測試通過；實測 1403 筆記錄重播保留 3 次原始觸發（未確認事件合併為 1 件）。
實際攝影機、模型權重、批次影像推論未在本環境執行。非經驗證的安全監控設備。

修正版：預設 legacy，批次預設也只跑 legacy。grid/adaptive 僅供實驗，不建議現場使用。Windows JSON 替換遇鎖定時重試，失敗保留舊快照並警告，不中斷 AI；讀取端須注意狀態可能過期。
