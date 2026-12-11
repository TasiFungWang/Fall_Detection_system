# 智慧跌倒偵測 v0.2 — 無攝影機開發版
預設影片輸入，保留未來 Webcam / Arduino / LINE。先訓練並驗證 AI，再整合實體裝置。原始資料不包含在 ZIP。
## 安裝
若既有 fall 環境已安裝 Python 3.13 + PyTorch cu132，直接 conda activate fall，不需重建。
在專案根目錄：
```powershell
conda activate fall
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```
新環境可使用 Python 3.11–3.13 和相容 PyTorch GPU 版（https://pytorch.org/get-started/locally/）。
VS Code 選 fall Kernel（需要時 python -m ipykernel install --user --name fall）。
## 資料
把已解壓的原始 data/GMDCSA24/Subject 1...4 和 data/Le2i/Coffee_room_01... 放進新專案 data，不用重新下載或改名。資料非 ZIP 內含。
## 執行順序
1. 01_pose_demo.ipynb：預設 GMDCSA24/Subject 1/Fall/01.mp4，測一張影格，首次下載 YOLO11n-pose.pt。
2. 00_dataset_preparation.ipynb：解析原始 CSV/TXT，輸出 data/manifest.csv（GMD）和 manifest_le2i_test.csv。
   檢查 outputs/dataset_audit.csv；GMD 不完整區間跳過；Le2i Office/Lecture room 無標註不加入評估。
3. 02_fall_features.ipynb：分析影片骨架/角度曲線，選做。
4. 03_train_lstm.ipynb：萃取共用 15x4 時序特徵、受測者分割、訓練 LSTM，輸出 models/fall_lstm.pth。首次抽取可能較久。每部片重設追蹤器；檢查 window_audit.csv；沒有真實資料或模型權重不代表已訓練。
5. 04_evaluate_le2i.ipynb：獨立外部測試。不重新訓練。0,0 無跌倒候選需人工核對才進入評估。
6. 影片推論（兩種方法可比較）：
```powershell
python main.py --method fsm --device 0 --save-video
python main.py --method lstm --device 0 --save-video
python main.py --method lstm --device 0 --source "data/Le2i/Coffee_room_01/Videos/video (1).avi"
```
預設 GMD Fall/01.mp4（可能屬訓練集，因此只看畫面，不用作獨立評估）。Q/Esc 離開，R 重設。
--save-video 輸出 outputs/annotated_fsm.mp4 或 annotated_lstm.mp4，同方法重跑覆寫；可用 --no-display。
LSTM 分類分數不是醫療風險。等待窗口時標 WAITING，3 次連續陽性觸發，10 次連續陰性恢復。
訓練窗口級與影片級統計不是完整事件級準確率；不同資料集標註定義不同，Le2i 評估報告含 coverage。
## 未來攝影機及 Arduino
```powershell
python main.py --source 0 --method lstm --device 0
python main.py --source 0 --method lstm --device 0 --arduino COM4
```
Arduino IDE 燒錄 arduino/fall_alarm/fall_alarm.ino。D4紅、D5黃、D6綠各串 220Ω 後接 LED 到 GND；D7 接有驅動、5V 相容 active-high 蜂鳴器模組 SIG；模組 VCC/GND 接電源。關閉 Serial Monitor/MATLAB COM。115200 baud。
## LINE
建立 LINE Official Account / Messaging API：https://manager.line.biz/ 與 https://developers.line.biz/console/
複製 .env.example 為 .env，填入 LINE_CHANNEL_ACCESS_TOKEN、LINE_USER_ID（請用自己的測試帳號）。
加 --line 才啟用文字通知；影片通知會標記測試。未加入圖片上傳及 webhook，--save-snapshots 只存本機。
## 限制與測試
```powershell
python -m unittest discover -s tests -v
```
真實 GPU、影片全集、Arduino、LINE 尚未在本環境驗證。FSM 和 LSTM 可能漏報慢速跌倒、遮擋或誤報正常躺下。資料集僅四位受測者，須再校準與跨資料集驗證。ST-GCN 尚未納入。本專案為學術原型，非醫療設備。勿用實際跌倒危險動作測試。

## v0.3 改良版（先保留 v0.2 基準）
原本 00–04 不變。已有 manifest.csv、manifest_le2i_test.csv 以及 fall_lstm.pth 可直接複製到新版；否則重跑 00。不要覆寫基準權重。
05_train_enhanced.ipynb：68 特徵（17*3 骨架相對座標與信心值 + 17 幾何/動態特徵），15 點窗口；LSTM 與 BiGRU 比較，驗證集選 threshold、early stopping、sqrt class weight。保留獨立 subject 測試。輸出 models/fall_enhanced.pth。
06_evaluate_enhanced.ipynb：盲測 Le2i，相同 threshold，不更新權重；輸出窗口分類、時間對齊事件 FP/FN/TP、coverage。已確認無跌倒的 0,0 影片路徑可逐行填入 data/le2i_verified_normal.txt（需人工核對）。不把未標註影片當正常。
```powershell
python main.py --method enhanced --device 0 --save-video
python main.py --method enhanced --device 0 --source "data/Le2i/Coffee_room_01/Videos/video (1).avi"
```
新版不需要攝影機、新增套件或下載另一份資料集。cache 只在影片、權重、標註、特徵完全相同時重用。
新模型尚未實際訓練；不保證提高準確率，尤其只四位受測者。仍須進一步做多 subject fold、更多正常資料及 ST-GCN 比較。原始 v0.2 結果已看過，不能再宣稱改良模型同一測試集完全盲測。

## v0.4 多資料集 / ST-GCN 版本（2026-11-30）
保留 00–07、Arduino、LINE 與舊版權重，不需重新下載 GMDCSA24 / Le2i / URFD。
把舊專案 data、models 複製到此版本；保留舊專案以便回復。不要覆寫原始資料。
URFD 依 download_urfd.py 建立 Fall、ADL、labels；RGB ZIP 不需要解壓。
若已有 data/manifest.csv、data/manifest_le2i_test.csv 則不必重跑 00；但 manifest 內相對路徑必須符合現有專案。

### 順序
1. 08_dataset_fusion.ipynb：萃取 68 維資料、三資料集分組、per-video cache，輸出 manifest_fusion.csv / fusion_windows.npz / fusion_audit.csv。先確認各 split 有兩類。未知標籤不當正常。每個資料集的分組獨立。
2. 09_train_stgcn.ipynb：訓練 BigRU、輕量 ST-GCN、雙分支，訓練集限定增強 / hard negative sampling，validation 選模型與警報分數門檻、持續秒數；輸出 models/fall_fusion.pth。
3. 10_model_comparison.ipynb：同一 holdout 測試，比較 v0.4 三種架構與原本 v0.3。
4. 影片示範（不傳 LINE，不必接 Arduino / 鏡頭）：
   python main.py --method fusion --device 0 --save-video --source "data/Le2i/Coffee_room_01/Videos/video (1).avi"
5. 之後接鏡頭：python main.py --method fusion --device 0 --source 0
   Arduino COM4 可加 --arduino COM4；LINE 使用原本 .env 設定並明確加 --line。
   這些是真實警報，先在安全的測試帳號/硬體測試。

資料集：GMD subject / Le2i scene / URFD sequence stratified，皆禁止同組跨 split。URFD 無 actor ID，不能宣稱跨人測試；所有三個資料集曾用於先前開發，不是全新外部盲測。
URFD 官方標記是深度影格姿態，與 RGB 以編號和同步 CSV 對齊，跌倒序列 0/1 視為過渡/倒地，-1 為正常；ADL 全段視為無跌倒事件，正常躺下仍是 negative。缺少標籤視為 unknown（-1），不參與窗口分類訓練。
GMD / Le2i 的 fall annotation 定義不同，跨資料集事件配對僅近似。測試缺少窗口的跌倒計為漏報，正常不視為正確陰性，單獨報 coverage。任何分數都不是臨床風險。
本版資料與模型尚未在真實 GPU / 全集上訓練，不能承諾精度；使用者須檢查 audit。ST-GCN 為簡化的原創實作，不是論文官方權重。
URFD citation: Bogdan Kwolek and Michal Kepski, Human fall detection on embedded platform using depth maps and wireless accelerometer, CMPB 117(3), 489–501, 2014.

## v0.5 三折交叉驗證 + TCN + Adaptive Alarm
完整保留 00–10 與舊模型。此版本不需要重新萃取骨架。
從 v0.4 複製 data/、models/、outputs/fusion_windows.npz（必要）；若有 fusion_cache 可選複製。
必要：data/manifest_fusion.csv 與 outputs/fusion_windows.npz 須同一次 08 產生。
若缺少，執行 08；否則直接執行：
1. 11_group_cv.ipynb：原 train/val 三折 Group CV，9 次訓練，OOF 分數及 Loss。
2. 12_cv5_model_selection.ipynb：BiGRU、ST-GCN、TCN、2 模型與 3 模型 ensemble，OOF 選架構，再以原 train/val 訓練與校準，存 models/fall_cv5.pth。
3. 13_cv5_evaluate.ipynb：固定原 v0.4 test，與 v0.4 selected/各候選模型公平比較。
影片測試：
python main.py --method cv5 --device 0 --save-video --source "data/Le2i/Coffee_room_01/Videos/video (1).avi"
實體鏡頭（之後才使用）：python main.py --method cv5 --device 0 --source 0
Arduino 可加 --arduino COM4；LINE 需設定 .env 並明確加 --line。
原 test 已在 v0.4 看過，非全新盲測；URFD 分組依序列非人物。
快慢雙路警報、EMA 平滑、滯後恢復、幾何軟加分，不以速度作硬性限制。
不新增六動作分類，現有標註不足以可靠區分六類；不生成猜測標籤。
本機只驗證語法、分組與警報單元測試，尚未完成真實 PyTorch/GPU 訓練。

## v0.6 模型研究階段（不啟用硬體）
保留 v0.5.1 自適應 CV 修正。新模型採用因果 8/15/30 點三尺度，短尺度暖機先啟用；共享 BiGRU encoder，Masked Attention 與單尺度對照，短期缺點補償及多幀高度尺度正規化。
從 v0.5.1 複製 data/、models/、outputs/fusion_windows.npz（後者僅供 v0.5 比較）。
原 data/manifest_fusion.csv 必須保留，固定原 split。14 需要原影片和 URFD ZIP，重新萃取新特徵；不覆寫舊 cache。
14_ms6_data_and_preview.ipynb：訓練前原始影片+GT（只挑 train）、多尺度骨架擷取、資料品質 audit。
15_ms6_train_and_architecture.ipynb：印出真實 v0.5 選定模型（若權重存在）、v0.6 全層與參數、架構 PNG、未訓練分數影片、single/multi 訓練、Loss/Accuracy、驗證選模。
16_ms6_evaluate_and_video.ipynb：原固定 test、混淆矩陣、整體與各資料集 Accuracy/Precision/Recall/F1/FPR/Coverage、v0.5 比較、真正 TP/TN/FP/FN 影片 GIF/MP4（6 FPS，最多30秒，非原始完整片）。
所有 GIF、MP4、CSV、PNG 生成到 outputs/；模型 fall_ms6.pth。新版只做資料集離線實驗，原 main.py 保留舊版推論，不宣稱 v0.6 即時 Webcam/Arduino/LINE 已整合。
目標 sequence Accuracy 90%，不是承諾。若 coverage 下降，另報 all-expected accuracy lower bound。時間配對 proxy 與 sequence 指標分開。原 test 已多次用於開發，最終需全新盲測。

## v0.7 二階段事件驗證（離線研究）
保留 v0.6 權重，不重新萃取骨架、不重新訓練 Stage1。
從 v0.6 複製 data/、models/fall_ms6.pth、outputs/ms6_windows.npz；data/manifest_fusion.csv 必須是同一版本。
17_event7_train.ipynb：印實際 Stage1 架構、事件特徵、二階段架構 PNG。只用原 train 產生警報候選與高分負樣本，訓練 Logistic Regression/RandomForest，以原 val 選模型/門檻，允許 bypass 不啟用。
18_event7_evaluate_and_video.ipynb：同一固定 test，比 v0.6、v0.7 Stage1、v0.7 final；報告新增 FN/FP、修正 FP/FN、延遲及影片 GIF/MP4。輸出 models/fall_event7.joblib（僅載入自己生成的可信檔案）。
Stage2 使用以觸發點為基準的2.5秒過去資訊及最多約0.65秒觀察，所有報警延遲計入評估；不足觀察採截止時 pass-through。警報分數非臨床機率。現階段 main.py 仍保留舊版，未接 Webcam/Arduino/LINE。
Stage1 在 train 上已訓練過，訓練 verifier 用的是 in-sample score，不是 OOF；val/test 不參與訓練。固定 test 已多次參與開發，不是新盲測。目標提升準確率且避免降低 Recall，不保證達90%。

## v0.8 RGB + Skeleton 雙模態改版（本次）
本版以影片離線訓練與測試為唯一重點；不啟用 Webcam / Arduino / LINE。v0.7 的驗證選擇為 bypass，故不再使用其事件分類器作必要前置。

### 從 v0.7 升級
1. 解壓縮至新的資料夾，保留舊專案。複製原 data/（含 manifest_fusion.csv 及完整影片/URFD ZIP/標註）、outputs/ms6_windows.npz、舊模型 models/。若要自動比較歷史版本，另複製 outputs/cv5_test_sequences.csv、ms6_test_sequences.csv、event7_test_sequences.csv（有哪個就複製哪個）。原樣保留 split，不用重做 00–18。
2. 原環境下確認 PyTorch 與 torchvision 相容（ultralytics 原本已依賴 torchvision）：
   ```powershell
   conda activate fall
   python -c "import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.cuda.is_available())"
   ```
   若 torchvision 無法 import，依 PyTorch 官網配對目前 CUDA 版安裝，不任意覆蓋已運作的 GPU 環境。首次執行 19 會下載 ImageNet ResNet18 權重。若缺少 ms6_windows.npz 或資料已變，先執行 14 重建；不可用錯版本的骨架快取。
3. 19_rgb8_data_and_preview.ipynb：完整 RGB 場景 letterbox 224²、凍結 ResNet18 512 維 embedding 約 10Hz；每部片獨立快取，可中斷續跑，檢查 rgb8_audit.csv。輸出 rgb8_frames.npz，並檢查 pose coverage。顯示一部正常及一部跌倒原始訓練片。
4. 20_rgb8_train_and_architecture.ipynb：訓練前模型層、參數數量、超參數、架構圖；三個候選 skeleton/rgb/fusion；相同 fusion 初始化前後重播訓練影片。只使用 validation 選模型與警報參數。輸出 fall_rgb8.pth、rgb8_selection.csv、learning curves。
5. 21_rgb8_evaluate_and_video.ipynb：三架構與 selected、舊版相同序列比較（舊 CSV 存在時），輸出整體/資料集級混淆矩陣、sequence metrics、event metrics、coverage、警報時間、修正/新增錯誤、TP/TN/FP/FN 真實影片 GIF/MP4 及三模型分數曲線。
6. 交回 outputs/rgb8_selection.csv、rgb8_test_metrics.csv、rgb8_test_sequences.csv、rgb8_delays.csv、rgb8_changes.csv（若有）與圖表以評估下一版。

### 模型
- Skeleton: 8/15/30×68 → 共用 Linear 68→48 + BiGRU32雙向 → masked attention 64。
- RGB: 凍結 ResNet18（完整場景、無人體 crop）→ 24 個歷史 embedding (512) → 96 + valid mask → BiGRU32雙向 → 64。暖機以左側 padding mask；RGB 不依賴 YOLO 偵測。BiGRU 只看當下已取得的有限歷史，不使用未來影格。
- Fusion: 兩支 64 維特徵 + pose available → learned gate → 加權 concatenation → 129→48→1。訓練有 15% pose modality dropout、兩支輔助 BCE (各 0.25)，缺骨架直接採 RGB head。僅 CNN 凍結，時間模型皆訓練。沒有強迫融合勝出。
- 訓練 30 epochs max、early stop 6、batch64、AdamW lr.0005、weight decay .006、class/dataset sampling、hard negative reweight。CNN 提取 batch32；embedding float16 儲存，batch 內 float32；避免將整個重疊 RGB window 實體化。GPU 8GB 以凍結 CNN 設計，實際需求需本機驗證。
- RGB 時間戳使用來源真實時間；pose 最新過去時間差 <=.2s 才能使用。缺 pose 不冒充正常。骨架快取沿用 v0.6 離線選主要 track 方式，尚非嚴格即時多人追蹤。完整場景有背景/場景偏差風險，外部資料驗證必不可少。
- 影片分類指標獨立於 event proxy：序列中任何警報即預測 Fall；未覆蓋不算 TN。accuracy_all_lower_bound 將未覆蓋計為不正確；Le2i 若全是跌倒，FPR 不可估計。first_alarm delay 是相對首個取樣標註點，非真實物理跌倒瞬間；可能為負值或前次誤報。不代表串流運算延遲。
- 既有 test 已被歷代反覆觀察，不能聲稱新盲測，也不能用其選門檻。90% 以上是目標，尚無真實 v0.8 結果。下一步應另外保留未使用的資料集/受測者作盲測。
- 新增版本尚未在真實 GPU 及完整影片訓練；測試環境無 torch / OpenCV，僅可跑非 GPU 單元測試與語法檢查。影片與 CNN/YOLO 權重不包含 ZIP。

## v0.9（本次）人體 ROI、動態與 Window + Sequence 聯合訓練
v0.5.1 保留為歷史最佳 baseline，v0.6 多尺度概念保留；v0.7/0.8 不作部署模型。仍只進行離線模型研究，Webcam/Arduino/LINE 不啟用。
1. 解壓至新資料夾，複製舊版 data/（包含原始影片、標註、manifest_fusion.csv）、models/、以及 outputs/ 裡 cv5_test_sequences.csv、ms6_test_sequences.csv、event7_test_sequences.csv、rgb8_test_sequences.csv（有哪個就複製哪個）。不要改舊 split。需要原始影片；本版重新抽取，不需要舊骨架/RGB cache。
2. 使用原本 fall 環境，確認 CUDA 與 torch/torchvision。第一次 ResNet18/YOLO 權重需下載（已有則快取）。執行 notebooks/22_joint9_data_and_preview.ipynb；每影片 cache 可中斷續跑。檢查 joint9_audit.csv。此步較慢。
3. 23_joint9_group_cv_and_training.ipynb：印出模型架構、超參數、CNN 參數，六種實驗 A–F；Group CV 自動依最少開發組數降至 2 folds，原 test 不參與；固定 10 epochs，OOF 比較，最終以所有開發資料重訓 A–F。通常共 18 次訓練（2 folds × 6 + 6 refits），比舊版久，無需人工反覆選模。顯示同樣兩個 training 影片前後預測。輸出權重 fall_joint9.pth、各候選模型、OOF selection、CV 與 final history。
4. 24_joint9_test_and_video.ipynb：固定原 test，六個候選與入選模型、舊版同序列比較，輸出序列級/事件時間配對指標、coverage、混淆矩陣、延遲與案例影片。不要在 test 上重新選模型。

### A–F 與架構
A skeleton-only window BCE；B 同樣 skeleton net + MIL；C ROI+MIL；D Skeleton+Motion+MIL；E Skeleton+ROI+MIL；F 三分支+MIL。A/B 同網路，同固定 epoch、抽樣規則；Hard Negative Mining 根據各模型的訓練分數更新。
- 每個來源影格約10Hz；同一因果追蹤 ID 同時提取骨架8/15/30×68、人體 ROI (1.15×) 與 context ROI (1.8×)，共用凍結 ImageNet ResNet18，兩個512維拼接；Motion 10維為 bbox 正規化位置/大小、速度、ROI 灰階差分、有效旗標。ROI 歷史24點，追蹤換 ID 重設歷史；缺 ROI 或骨架以 mask 標示。兩個 ROI 都缺且沒有骨架時沒有預測，而非判定正常。此原型只追蹤一個主要人物，不是多人偵測。
- RGB augmentation：每開發影片另存一種固定的水平翻轉（機率約半數）、亮度/對比變化、遮擋；僅訓練的 bag 隨機選用原始或增強 embedding。未實作 temporal augmentation 或隨機裁切，避免影響標註時間與追蹤。
- 各 branch BiGRU hidden32×2，64維 embedding，masked learned gate，Dense 32→1。只有過去與當前歷史進入 window model；MIL 使用訓練影片抽樣 bag（最多160個時間窗，確保有已知正樣本時至少選一個）。
- MIL 是 max-logit pooling BCE，共用 window head，而非獨立 sequence 分類器；正常影片最高分窗口也受罰。A 僅 window loss；B–F loss=window BCE+0.65×MIL BCE。未知窗不參與 window BCE；影片標籤參與 MIL。推論不需要完整影片，使用因果 AdaptiveAlarm。
- OOF 選 threshold/持續時間/EMA 與模型，目標兼顧全序列 accuracy lower bound、macro recall、worst dataset FPR、event recall；優先 recall≥.85、FPR≤.20、coverage≥.95，若無候選符合則用平衡 utility，不再只追 recall。無資料不當正常。OOF 是開發選擇結果不是獨立 test。
- 原 test 已反覆觀察，不能視為全新盲測；90% 是研究目標，不能保證提升。本版沒有使用真實資料/GPU 訓練。若結果未改善，保留原 v0.5.1，不覆蓋歷史權重。
- 請回傳 joint9_selection.csv、joint9_test_metrics.csv、joint9_test_sequences.csv、joint9_changes.csv（有則傳）、joint9_delays.csv、joint9_cv_history.csv。
