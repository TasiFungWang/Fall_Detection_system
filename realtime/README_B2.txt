B2 六類居家姿態辨識
解壓到 fall_detection2/realtime；posture_features.py 與 B1 完全相同。
保留 A v0.4 Fixed，不覆蓋 A 的任何程式。
先確認 posture_b_outputs/posture_features.npz 與 extraction_audit.json 存在。
conda activate fall
python -m pip install scikit-learn joblib
python train_posture_b2.py
或開啟 B2_train_and_evaluate.ipynb，選 fall kernel，Run All。
Notebook 額外需要 pandas matplotlib。
不需要重新執行 YOLO，不需要重新錄影。
輸出 posture_b2_outputs/posture_b2.joblib、metrics.json、clip_predictions.csv。
python realtime_posture_b2.py
外接鏡頭：python realtime_posture_b2.py --camera 1
10 秒準備；不限時間；Q 結束；不必模擬跌倒。
即時採用三筆機率平均及暫定 .45 信心門檻；低信心輸出 UNKNOWN。
影片級平均機率的拒絕測試不等同即時門檻驗證。
本包不含預訓練 joblib，請在本機訓練以避免 sklearn 版本差異。
reference_results 為本次使用上傳資料的實際跨人物結果。
模型以六類開發資料訓練，不保證未知姿態被拒絕；不干涉 A 警報。
