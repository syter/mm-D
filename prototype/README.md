# prototype：離線分析腳本

這些是 2026-12-15 在臨時目錄裡邊做邊寫的腳本，原樣歸檔進來。**路徑都是寫死的**（臨時目錄 `/private/tmp/claude-501/...`，素材在 `/Volumes/syterSsd/Downloads/`），下次用之前要先改成參數或配置。

## 依賴

```
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
```

另外需要 ffmpeg，中文字體用的是 macOS 自帶的 STHeiti。

## 運行順序（整段分析）

| 步驟 | 腳本 | 輸入 → 輸出 |
|---|---|---|
| 1 | `detall.py <video> det.json` | 視頻 → 每幀球候選點 |
| 2 | `onset.py a.raw` | 16k 單聲道 s16le 音頻 → 擊球聲候選時間（輔助用） |
| 3 | `teal.py <video> corners_raw.json` | 視頻 → 每幀近半場四角 |
| 4 | `calib.py` | corners_raw.json → 平滑後的 corners.npy，並打印焦距估計 |
| 5 | `fit.py <開始秒> <結束秒>` | 每段來回 → segs_<開始>.json（自動切分 + 物理擬合） |
| 6 | `shots3.py` | 所有 segs → 篩選後的 shots3.json（來回時間窗寫在 `RALLY_WIN`） |
| 7 | `merge.py` | 剔除非擊球段、合併 → shots_final.json（剔除列表 `DROP` 是針對 test2 手工填的） |
| 8 | `render3.py <video> <模板背景.png> <out.mp4> [抽查秒數...]` | 生成俯視看板視頻；帶抽查秒數時只輸出那幾幀的 png |

`cam.py` 是相機模型（焦距寫死為 554，相機位姿從 corners.npy 求），被 fit.py 等引用。
`render.py` 是早期的單拍版本（只有發球段，帶慢放和原視頻上的軌跡）。

模板背景圖在 `assets/template_bg.png`（從 pikeqiutest3 截的一幀），test2 的中間數據在 `data/test2/`，可以直接拿來跑第 6 步以後的腳本（改一下路徑）。

`archive/` 裡是被替代掉的版本：`shots.py`（端點法）、`shots2.py`（首尾串聯）、`render2.py`（斜俯視 + 場邊視角版）。失敗原因見 docs 的「試過但失敗的做法」。

## tools/（排查用）

- `ball_frames.py`：在一組已導出的幀上看球的檢測結果。
- `plotr.py`：把球在畫面裡的 x/y 隨時間畫成曲線，疊上音頻候選點，用來人工找擊球點。
- `candsheet.py`：把每個音頻候選時刻的畫面拼成大圖。
- `chkcal.py`：把標定出來的整個球場和網投影回畫面，檢查標定準不準。

## 要改進的地方

- 去掉寫死的路徑和 test2 專用參數（`RALLY_WIN`、`DROP`、焦距 554）。
- 自動切分每一分（現在的來回時間窗是人工給的）。
- fit.py 太慢：積分步長、初值組合和迭代次數都可以減。
- 魚眼畸變矯正（Action 5 素材需要）。
