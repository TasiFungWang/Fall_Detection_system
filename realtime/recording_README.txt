錄影工具：將四個 .py 放在同一個 realtime 資料夾。
conda activate fall
python pose_fullbody_manual.py --person P01 --view front

python activity_dataset_recorder.py --person P01 --view front

python fall_dataset_recorder.py --person P01 --view front

替換 P02、oblique、side；--session S02 可區別不同場次。

按 1~9 選類別；B 切換頁；X 取消；Q 結束。請先點選預覽窗。
按鍵後短音、5 秒後高音開始、低音結束。fall 模式開始後第 5 秒另有動作提示音。
使用軟墊與協助者，只做可安全控制的模擬，不要真的摔倒。無安全環境就跳過。
raw.mp4 是原始影像；pose 另存 annotated.mp4、骨架座標與 pose_summary.csv。
frames.csv 是逐幀實際主機時間；MP4 為固定 30fps，不可用播放時間代替 CSV 精確時間。
metadata.json 及 manifest.jsonl 保存類別、人員、視角、場次、是否完整、提示時間。
實際事件起止需事後標註；取消或中斷的片段不可直接納入訓練或評估。
預設 fall 資料 holdout，其餘 development。若使用同一人資料調參，該人不可再算獨立人物測試。
可加 --height 1.3 --distance 3.5；--prep 10 可增加準備時間。

--second 20 延長錄製時間到20秒