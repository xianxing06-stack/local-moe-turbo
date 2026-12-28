# Local MoE Turbo (`Qwen4-35B-A3B` + `Gemma-4-26B-A4B` + `Inkling-2-Mini-Base`)

コンシューマー向け **Windows 11 / 10 + NVIDIA CUDA GPU（6GB〜24GB+ VRAM）+ AVX2 / AVX-VNNI 対応 CPU + 16GB+ RAM** 環境で、26B〜35B クラスの大型 MoE（Mixture-of-Experts）LLM を品質劣化を最小限に抑えながら実用速度で動作させるための高速化・実行スイートです。

### 対応モデル

| モデル | 用途 | 量子化 / サイズ | エンジン | 特徴 / 目安速度 |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen4 35B-A3B 系**（事後学習済 / 派生 FT・Abliterated 対応） | 対話・推論・コード・画像（Web UI / OpenAI API） | `GSQ-RCO IQ3_XXS` (14.47 GiB) / `IQ2_S` (12.47 GiB) / Unsloth UD 各版 + 共有 n-gram (10.73 GiB) | `llama.cpp` (`--moe-cache-fit` + 内蔵 MTP) | 8GB VRAM で ~60+ tok/s、6GB〜24GB+ 自動適合、Shard 2 自動共有 |
| **Gemma 4 26B-A4B-it** + MTP | 対話・チャット（Web UI / OpenAI API） | `UD-IQ3_XXS` (10.63 GiB) + MTP `Q8_0` (0.43 GiB) | `llama.cpp` (`--moe-cache-mib` + `draft-mtp`) | 6GB VRAM 実測 **26.2〜35.9 tok/s** |
| **Gemma 4 26B-A4B Base** | 生テキスト補完（`/v1/completions`） | `UD-IQ3_XXS` (10.63 GiB, 自作量子化レシピ付) | `llama.cpp` (`--moe-cache-mib`) | 6GB VRAM 実測 **29.8〜33.5 tok/s** |
| **Inkling-2-Mini-Base** | 生テキスト補完（`/v1/completions`） | `AD-IQ2_S` (10.84 GiB) / `AD-IQ3_XXS` (11.79 GiB) | `mantissa-ik2-turbo` (CUDA + AVX-VNNI) | 6GB VRAM 実測 **35.8〜38.9 tok/s** (`pinned`) / **26.3〜31.6 tok/s** (`mmap`) |

> ### 最短 1 クリック起動
> 1. ポータブル版を展開、または本リポジトリをクローン（クローン時は公式 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) の Windows CUDA 版 `llama-server.exe` + 全 `.dll` を `bin\` へ展開）
> 2. ルートの **`RUN_ME_WINDOWS.bat`** をダブルクリック
> 3. メニューから **Gemma 4 26B-A4B / Qwen4 35B-A3B / Inkling-2-Mini-Base** とコンテキスト長（`4096` / `8k` / `16k` / `32k` / `64k`）を選択（不足モデルは初回自動ダウンロード）

---

## 1. Gemma 4 26B-A4B クイックスタート（推奨）

`scripts/windows/launch_gemma4_26b_a4b.ps1` は起動時に `nvidia-smi` からリアルタイム空き VRAM を取得し、環境に合わせて自動最適化します：
- **6GB〜10GB VRAM**：`-np 1` + `--cache-ram 512` + `q8_0` KV + 動的 `--moe-cache-mib`（ブラウザ併用時でも共有メモリ退避を防止）
- **12GB+ VRAM**：自動で `-cmoe` を解除し、全層 GPU オフロードで実行

### 起動コマンド（PowerShell）

```powershell
# 1. 会話向け（IT + MTP、思考モード OFF で最速レスポンス / コンテキスト長指定可）
.\scripts\windows\launch_gemma4_26b_a4b.ps1 -Variant it -UseMtp -NoThinking -Context 16384

# 2. 会話向け（IT + MTP、思考モード ON）
.\scripts\windows\launch_gemma4_26b_a4b.ps1 -Variant it -UseMtp

# 3. Base モデル（生補完 /v1/completions、ポート 8082）
.\scripts\windows\launch_gemma4_26b_a4b.ps1 -Variant base -Port 8082 -Context 8192
```

- **コンテキスト長の変更**: `RUN_ME_WINDOWS.bat` の起動時に入力（`4096` / `8k` / `16k` / `32k` など、Enter で既定 `8192`）、または `-Context <トークン数>` で指定できます。Gemma 4 はハイブリッド SWA 構造のため長文でも KV の VRAM 増加が小さく、指定したコンテキスト長に応じて `--moe-cache-mib` も自動調整されます。

- **ブラウザでチャット**: 起動後 `http://127.0.0.1:8081` を開くだけで `llama-server` 内蔵 Web UI が使えます。
- **OpenAI 互換 API**: `http://127.0.0.1:8081/v1`（Open WebUI / Cline / Python `openai` SDK などからそのまま接続可能）。

### Base モデル `UD-IQ3_XXS`（10.63 GiB）のローカル量子化

Hugging Face 公式の Base GGUF（BF16 / Q8_0）から、Unsloth `UD-IQ3_XXS` と同一のテンソル混合精度レイアウト（`3.6145 BPW`）で Base 版 GGUF を生成できます：

```powershell
.\tools\quantize_gemma4_base_iq3xxs.ps1 -DownloadQ8
```

### API 利用例（Gemma 4 IT / チャット）

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8081/v1", api_key="local")
resp = client.chat.completions.create(
    model="gemma-4-26b-a4b-it",
    messages=[{"role": "user", "content": "ローカルLLMでMoEモデルが速い理由を簡潔に教えてください。"}],
    max_tokens=256,
    temperature=0.6,
)
print(resp.choices[0].message.content)
```

---

## 2. Qwen4 35B-A3B 系（事後学習済 / 派生モデル）クイックスタート

`scripts/windows/launch_qwen4_35b_a3b.ps1` は **Qwen4-35B-A3B（`qwen4exp`, 35B / アクティブ 3B, 30 GatedDeltaNet + 10 Sparse Attention 層, 内蔵 MTP `blk.40`）** 系のあらゆる事後学習済・ファインチューン・Abliterated GGUF に対応しています：

- **`--moe-cache-fit` + `--fit-target 450` による自動最適化**：6GB〜8GB VRAM ではエキスパートキャッシュ + CPU ハイブリッド、12GB〜24GB+ VRAM では自動で GPU 載せ比率を拡大（ブラウザ併用時の WDDM スピル防止）。
- **共有 n-gram Shard 2（10.73 GiB）の自動ハードリンク共有**：Qwen4 系量子化間で共通の `per_layer_token_embd`（`IQ4_NL` Shard 2）を 1 回だけ取得し、別量子化や Shard 1 のみ公開のコミュニティ派生モデルへ自動ハードリンク（モデル追加ごとの 10.73 GiB 重複保存を解消）。
- **省 VRAM 長文コンテキスト**：スパース注意が 10 層のみのため `q4_0` KV（既定）で `16k`〜`64k` コンテキストも軽量に動作。

### 起動コマンド（PowerShell）

```powershell
# 1. 推奨：ISTA-DASLab GSQ-RCO IQ3_XXS（BF16比 99.6%品質, 思考 OFF, 16K コンテキスト）
.\scripts\windows\launch_qwen4_35b_a3b.ps1 -Quant gsq-iq3_xxs -NoThinking -Context 16384

# 2. 6GB VRAM / 16GB RAM 軽量向け：GSQ-RCO IQ2_S（Shard 1 = 12.47 GiB）
.\scripts\windows\launch_qwen4_35b_a3b.ps1 -Quant gsq-iq2_s -NoThinking

# 3. 思考モード ON / 内蔵 MTP ドラフト有効化（12GB+ VRAM やコード生成向け）/ 画像入力対応
.\scripts\windows\launch_qwen4_35b_a3b.ps1 -Quant gsq-iq3_xxs -ReasoningEffort medium -UseMtp -UseVision

# 4. 任意の事後学習済・派生モデル（Hugging Face 指定 / ローカル GGUF 指定、Shard 2 自動リンク）
.\scripts\windows\launch_qwen4_35b_a3b.ps1 -Quant custom `
  -HfRepo SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF `
  -HfFile Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf -NoThinking

.\scripts\windows\launch_qwen4_35b_a3b.ps1 -Quant custom -ModelPath D:\models\my-qwen4-00001-of-00002.gguf
```

対応プリセット（`-Quant`）：`gsq-iq3_xxs`（既定）, `gsq-iq2_s`, `gsq-iq3_s`, `gsq-q4_k_s`, `ud-iq2_s`, `ud-iq2_m`, `ud-iq3_xxs`, `ud-iq4_xs`, `ud-q4_k_s`, `custom`

---

## 3. Inkling-2-Mini-Base 高速化（`mantissa-ik2-turbo`）

**`thinkingmachines/Inkling-2-Mini-Base`**（総パラメータ 26.4B / アクティブ 5.4B / 物理 24 層・中間 12 層を 3 周ループ = 48 訪問 / 128 エキスパート Top-8）向けに、ベースライン **12.07 tok/s → 38.89 tok/s（+222%）** の高速化を実装しています。

### 主な最適化

1. **All-Hit Fast-Path + `__shared__` コンバイナ (`patches/mantissa_ik2_turbo.patch`)**
   - Top-8 エキスパートがすべて VRAM キャッシュにヒットした場合に PCIe 往復とホスト同期をスキップ。
2. **オンザフライ Planar `Q4_1` Dense 量子化 (`IK2_DENSE=q4all`)**
   - Dense 層の VRAM 帯域を削減しつつ、空いた VRAM をエキスパートキャッシュへ再配分（6GB VRAM でスロット数 `867 → 1,022` へ拡張）。
3. **`IK2_HOST=mmap` 非同期ピン留めリング DMA ステージング (`IK2_MMAP_STAGE=1`)**
   - 16GB RAM 環境で `mmap` モード利用時でも、ホットなミスエキスパートを VRAM キャッシュへ非同期昇格可能に改善（`12.07 → 26.26〜31.55 tok/s`）。
4. **Ampere+ Tensor-Core 低ビット MMA + 全 17 フォーマット AVX2 / AVX-VNNI CPU レーン**
   - VRAM ミスしたエキスパートを CPU 側 AVX-VNNI で DDR5 上から直接計算し、GPU の VRAM ヒット計算と並列オーバーラップ。
5. **Cache-Aware Adaptive Top-K (`CA-TopK`) + Loop-Core キャッシュ保護**
   - VRAM ヒット済みエキスパートは常に保持し、低重みミスのみを選別スキップして `route_scale` 厳密再正規化（`balanced`: Top-1 一致率 **99.21%** / KLD **+0.00598** / ΔPPL **+0.0062**）。
6. **ベースモデル専用ネイティブ `/v1/completions` API**
   - チャットテンプレートを挟まない生補完（SSE ストリーミング / `echo` / `stop` / `logprobs` / 生トークン ID 配列対応）。

### 6GB VRAM + 16GB RAM 環境での実測サマリー（`AD-IQ2_S` 10.84 GiB）

| プロファイル / 設定 | ホスト配置 | 実測生成速度 (EN / JA) | 品質（vs Exact Top-8） |
| :--- | :--- | :---: | :--- |
| ベースライン（最適化前） | `mmap` | 12.07 tok/s | 基準 |
| `q8`（Dense 無量子化） | `pinned` | 31.27 tok/s | Top-1 99.21% |
| **`balanced`（推奨）** | `pinned` / `mmap` | **35.82** / **26.26 tok/s** | **Top-1 99.21%, KLD +0.0060** |
| **`turbo`（最高速）** | `pinned` / `mmap` | **38.89** (JA **38.17**) / **31.55 tok/s** | **Top-1 98.82%, KLD +0.0094** |

### Inkling-2 起動 & ベンチマークコマンド

```powershell
# 1. モデル重み (AD-IQ2_S 10.84 GiB) とトークナイザを取得
.\scripts\windows\download_models.ps1 -Variant balanced

# 2. OpenAI 互換 /v1/completions サーバーを起動（ポート 8080）
.\scripts\windows\launch_inkling_base.ps1 -Profile balanced -Mode server -Port 8080

# 3. 実機ベンチマークを実行して eval\pc_benchmark_results.json に出力
.\scripts\windows\benchmark_pc.ps1 -Profiles balanced,turbo -GenTokens 128
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
resp = client.completions.create(
    model="inkling-2-mini-base",
    prompt="量子コンピュータの量子もつれとは、",
    max_tokens=160,
    temperature=0.6,
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].text, end="", flush=True)
```

---

## 4. Windows 最適化チェックリスト（6GB〜8GB VRAM + 16GB RAM 向け）

1. **NVIDIA コントロールパネル → 3D 設定の管理**:
   - `CUDA - システムメモリ フォールバック ポリシー` を **「システムメモリのフォールバックを優先しない (Prefer No Sysmem Fallback)」** に設定（共有 GPU メモリへの暗黙退避による極端な速度低下を防止）。
2. **VRAM の確保**:
   - ハイブリッドグラフィックス（Optimus）構成のノート PC では、Windows のグラフィック設定でブラウザや Discord を省電力（内蔵 GPU）に割り当てると、dGPU の空き VRAM を広く確保できます。
3. **システム RAM の確保**:
   - 16GB RAM 環境で空き RAM が 8.5 GiB 未満になると、`mmap` 読み込みで SSD ページングが発生し初回ターンが遅くなることがあります。重いタブや未使用アプリを閉じると安定します。

### ソースからビルドする場合（任意）

- 前提: 最新 NVIDIA ドライバ、CUDA Toolkit 12.8+、Visual Studio Build Tools (C++)、CMake 3.24+、Ninja、Python 3.10+
- ビルド実行:
  ```powershell
  .\scripts\windows\setup_and_build.ps1
  ```
- 別世代の NVIDIA GPU 向けにビルドする場合は、`setup_and_build.ps1` または `.github/workflows/build-windows-cuda.yml` の CUDA アーキテクチャ指定（例: `75;86;89;120`）を対象 GPU に合わせてください。

---

## 5. ディレクトリ構成 & `llama-server.exe` の配置

ポータブル版以外の環境（`git clone` 導入や最新 GPU 世代向け）では、公式 [ggml-org/llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) の Windows CUDA 版（`b13733` 以降推奨）から `llama-server.exe` と同梱 `.dll` 一式を **`bin\`** フォルダへ展開してください（`PATH` 上の `llama-server.exe` も自動検出します）。

| パス | 内容 |
| :--- | :--- |
| `scripts/windows/launch_qwen4_35b_a3b.ps1` | Qwen4 35B-A3B 系（事後学習済 / 派生 FT 対応）`--moe-cache-fit` & Shard 2 自動共有ランチャー |
| `scripts/windows/launch_gemma4_26b_a4b.ps1` | Gemma 4 26B-A4B（IT + MTP / Base）向け空き VRAM 自動最適化ランチャー |
| `scripts/windows/launch_inkling_base.ps1` | Inkling-2-Mini-Base 向け `/v1/completions`・CLI ランチャー |
| `scripts/windows/one_click_run.ps1` | `RUN_ME_WINDOWS.bat` から呼ばれる対話式 1 クリックランチャー（Gemma 4 / Qwen4 / Inkling-2 対応・コンテキスト可変） |
| `scripts/windows/benchmark_pc.ps1` | 実機スループット・VRAM/RAM テレメトリ計測スクリプト |
| `scripts/windows/download_models.ps1` | Hugging Face 中断再開対応ダウンローダー |
| `scripts/windows/setup_and_build.ps1` | Windows CUDA + AVX-VNNI ローカルビルドスクリプト |
| `tools/quantize_gemma4_base_iq3xxs.ps1` | Gemma 4 26B-A4B Base を `UD-IQ3_XXS` (10.63 GiB) へ混合精度量子化するスクリプト |
| `tools/quantize_base_6gb_turbo.{ps1,sh}` | Inkling-2-Mini-Base カスタム 9.60 GiB 量子化スクリプト |
| `patches/mantissa_ik2_turbo.patch` | `Rccrd12/mantissa` への高速化・`/v1/completions` 統一パッチ |
| `patches/llama_cpp_inkling_turbo.patch` | `ggml-org/llama.cpp` への CA-TopK・ループ診断パッチ |
| `configs/profiles.json` | Gemma 4 / Inkling-2 各プロファイルの実測キャリブレーション設定 |
| `eval/` | 品質スイープ結果・キャッシュ解析・ベンチマーク用スクリプト |
| `tests/` | `test_base_completions_api.py`（HTTP `/v1/completions` + `IK2R` 自動テスト） |
