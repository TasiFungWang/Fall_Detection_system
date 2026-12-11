B1 安裝：全部檔案放在 fall_detection2/realtime，不覆蓋 A 方案。
conda activate fall
python -m pip install scikit-learn joblib
python train_posture.py
或在相同目錄開啟 B1_train_and_evaluate.ipynb（兩種擇一）。
已提取完成可用 python train_posture.py --reuse。
模型完成後：python realtime_posture_b1.py --camera 0
預備 10 秒，不限時，Q 結束。
只使用 complete=true 的 pose/activity 九類，排除動態轉換及 fall。
資料路徑依原 recorder_common.py metadata.json、frames.csv、raw.mp4。
按人物留一驗證，逐影片平均機率分類；最終模型使用全部可用資料。
此為開發集選模，不是獨立測試。無有效時間窗的影片只列於 audit，
不能當作正確；metrics 只含可用影片。即時 UNKNOWN 門檻 .55 為初始值，
離線指標未套用此門檻，不能直接等同即時正確率。
只使用可信本機產生的 joblib 檔案。YOLO 權重預設專案根目錄。
