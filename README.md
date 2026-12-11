# 智慧居家跌倒監控 — 最終整理版 (Home Monitoring v2.1)

## 正式執行
使用原本 Windows 的 conda `fall` 環境。若在新電腦，先安裝與原訓練相容的 PyTorch / torchvision（CUDA 依電腦而定），再執行：
```
python -m pip install -r requirements.txt
python -m pip install -r monitoring/requirements.txt
```
原始 ZIP 沒有套件精確版本紀錄；尤其 scikit-learn 的 joblib 相容性需要注意。請在原環境執行 `python -m pip freeze > requirements_final.txt` 保存精確版本。
將 `monitoring/.env.example` 複製成 `monitoring/.env`，自行設定 LINE Token、User ID、密碼。預設本機 127.0.0.1；LINE 可以先關閉。
Arduino Uno 燒錄 `realtime/FallAlarmUno/FallAlarmUno.ino`（已燒錄正確韌體者不用重燒）。綠 D4、黃 D5、紅 D6、蜂鳴器 D7，注意限流電阻與蜂鳴器規格。MATLAB 備案在 `realtime/matlab_alarm_backup.m`。
在根目錄且已啟用 fall 環境：
```
.\start_system.bat --camera 0 --port COM4
.\stop_system.bat
```
正常網頁 http://127.0.0.1:5000/；影像測試 /snapshot.jpg。區網使用請設定強密碼，勿直接公開 HTTP 攝影機。
本版保持上傳檔案中的 V2.1 app.py 及 AI/硬體實作原樣。AI 視窗 A 鍵或網頁確認安全後解除警報。實際硬體與整套 Windows 執行仍須本機確認。

## 模型與訓練流程
- A：models/joint9_D.pth；Joint9 D 骨架+Motion BiGRU/MIL。根目錄 joint9_*、ms6_*、rgb8_data 等相依程式皆保留。
- B：realtime/posture_b2_outputs/posture_b2.joblib；六類姿態 Extra Trees ET_bal，原始 B2 特徵及 audit 保留。
- YOLO11n-Pose：根目錄與 realtime 各一份，以符合原本工作目錄及訓練/執行路徑。
- A 的三份 Notebook 在 notebooks/（22 資料擷取、23 訓練、24 評估）；完整 outputs/joint9_data.npz 與 Joint9 結果保留。
- B 的特徵擷取 train_posture.py、B2 訓練 train_posture_b2.py、B2_train_and_evaluate.ipynb 在 realtime/。已有 NPZ 可直接在 realtime 執行 `python train_posture_b2.py`，建議先備份現有權重及結果。
- 自錄工具 recorder_common.py 與三個 recorder 入口保留。

## 缺少的原始資料（上傳 ZIP 本來就沒有）
- data/manifest_fusion.csv：A 的 load() 驗證 manifest 雜湊，不可用猜測的 manifest 替代。請從原始資料備份複製同一份。
- data/ 下的 Le2i、GMDCSA24、URFD 原始影片及標註：重新擷取和影片評估需要。
- realtime/recordings/：95 段自錄影片與 metadata，重新擷取 B 特徵及完整批次測試需要。
- 歷代即時整合輸出資料夾內沒有實際檔案；不聲稱有保留未提供的測試記錄。
- 完整 A 訓練/評估重現因此尚不具備全部輸入；正式即時執行使用已附模型，不依賴上述原始資料。
- replay_alarm_v03.py 的預設輸入檔名為 clip_results(1).csv 與 samples(1).zip；保存的 v2 batch 目錄含對應 CSV 與 samples 樹，重播時需依原腳本要求打包並指定路徑。

## 實驗成果
outputs/ 內包含 Joint9 A–F 比較、訓練歷史、OOF、測試指標及案例影片。realtime/webcam_eval_outputs/、webcam_eval_v2_outputs/、replay_v03_results/ 保存原始警報實驗。B1/B2 的評估結果及 B2 即時測試亦保留。不同任務及開發驗證不可直接當成獨立盲測比較。
原 README.md 歷代開發說明移至 docs/DEVELOPMENT_HISTORY.md，README_V2*.txt 及各模組說明保留供查閱。

## 隱私及整理
未包含原 monitoring/.env、私人 SQLite、demo session、暫存檔、程序控制檔及舊版非相依主程式。原始 ZIP 不變。實驗影片/Notebook 輸出可能包含人物影像及本機路徑，公開前仍須確認授權與隱私。請勿將憑證或原始私有影片直接公開。
保留與排除清單見 docs/FILE_INVENTORY.csv。此版是原始檔案整理，不重新訓練或改寫正式程式。
