Realtime v0.3 第一階段：警報重播與即時候選版
1. replay_alarm_v03.py 不需要 GPU。將 clip_results(1).csv 和 samples(1).zip 放在工作目錄，
   python replay_alarm_v03.py
   或 --clips 路徑 --samples 路徑。需 pandas、numpy。
2. 本次已實際跑完 87 組。replay_v03_results 內含所有結果。
   selected_config.json 是只依 P01 選擇的設定（ID 1），不是即時候選版。
   trial_26_metrics.csv / trial_26_clips.csv 是事後全開發集比較之 ID 26。
3. 即時候選版採 ID 26：threshold=.30, tau=.15, confirm=.30。
   將 realtime_joint9_v03_trial.py 放入原本 realtime 資料夾，
   保留 alarm_v2.py、tracking_manager.py、realtime_joint9.py 及 v0.9 D 原始模型。
   python realtime_joint9_v03_trial.py --camera 1
   Q 結束，R 手動重置。預設 camera=1；若桌機需 0，指定 --camera 0。
   結果寫入專案根目錄 realtime_v03_outputs。
4. 未改善追蹤或骨架，沒有重新訓練。重播無法測試追蹤重新取得。
   提示音 5 秒僅作參考，非真實跌倒 onset。
   全部結果均為已查看的開發集，不是獨立測試。即時程式僅通過語法檢查。
   本系統尚未驗證，不能用於真實安全監控或取代照護。
