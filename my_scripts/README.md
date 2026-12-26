# 擺餐具實驗：在 GlowsAI 上執行

所有步驟都用 `my_scripts/run.sh`。直接執行 `bash my_scripts/run.sh` 會列出全部指令。

## 1. 建立機器
RTX 4090，映像檔 `img-nlb95mqg`（Isaac Sim 5.1.0 Isaac Lab 2.3.2）。開機後就開始計費，用完要按 Release。

## 2. 第一次登入
```bash
conda deactivate          # 提示字元若有 (env_isaaclab) 才需要
sudo apt-get update && sudo apt-get install -y git tmux ffmpeg cmake build-essential zip
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"

git clone https://github.com/<你的帳號>/physical-ai26-course-project.git
cd physical-ai26-course-project
git apply ~/cutlery_entry.patch

tmux new -s cp            # SSH 斷線後用 tmux attach -t cp 接回來
bash my_scripts/run.sh check    # 出現 READY 才往下做
bash my_scripts/run.sh setup    # 下載約 20 GB
```

## 3. 試錄（不存資料，只比較腳本）
```bash
bash my_scripts/run.sh pilot 20
bash my_scripts/run.sh pack
```
看 `results/pilot_n20.txt`，再決定正式錄製的次數。

## 4. 每一輪
```bash
export HF_USER=<Hugging Face 帳號>
bash my_scripts/run.sh record  <名稱> <default|aligned> <次數> <種子>
bash my_scripts/run.sh verify  <名稱>
bash my_scripts/run.sh train   <名稱> <步數>
bash my_scripts/run.sh eval    <名稱> <次數> <種子>
bash my_scripts/run.sh compare <名稱> <種子>
bash my_scripts/run.sh frames  <名稱> 3 <種子>   # 報告用的操作截圖
```
每輪用不同名稱，舊結果不會被覆蓋。

## 5. 關機前
```bash
uv run hf auth login      # 自己貼上 token
bash my_scripts/run.sh upload <名稱>
bash my_scripts/run.sh pack
```
Release 之後，機器上的檔案就沒有了。

## 錄製條件
| | 起始位置、光照、用詞 | 示範腳本 | 成功判定 |
|---|---|---|---|
| `default` | 課程預設 | 先放刀 | 離盤子 15 cm 內 |
| `aligned` | 對齊評估檔，位置多留 1 cm | 先放叉，放在方框中央 | 與評估檔相同 |
