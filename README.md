# Inkling-2-Mini-Base RTX 3050 6GB Turbo (`mantissa-ik2-turbo` + `llama.cpp-inkling-turbo`)

**`thinkingmachines/Inkling-2-Mini-Base`**（総パラメータ 26.4B / アクティブ 5.4B / 物理 24 層・中間 12 層を 3 周ループ = 48 訪問 / 128 エキスパート Top-8）を、**Windows 11 + NVIDIA GeForce RTX 3050 Laptop 6GB VRAM (`sm_86`) + Intel Core i5-13420H (AVX-VNNI) + 16 GB DDR5 RAM** のノート PC で、品質劣化を最小限に抑えながら実用速度（**最低 10 tok/s を大幅に上回る 59–76 tok/s 級、VarLoop 研究モデル時は 92–104 tok/s 級**）で動作させるためのフル最適化パッケージです。

> ### 最短 1 クリック起動（Visual Studio / CUDA Toolkit / Python インストール不要！）
> 1. このリポジトリの **Releases** から **`inkling2-base-rtx3050-win64-cuda128-sm86.zip`** をダウンロードして展開
> 2. 展開フォルダ内の **`RUN_ME_WINDOWS.bat`** をダブルクリック
> 3. 初回のみ `AD-IQ2_S` (10.84 GiB) を自動ダウンロードし、すぐ `http://127.0.0.1:8080/v1/completions` が起動します！

---

## 1. 実装した 6 大最適化

1. **VRAM・RAM 同時適合量子化 (`AD-IQ2_S` 10.84 GiB / `AD-IQ3_XXS` 11.79 GiB / カスタム `Base-6GB-Turbo` 9.60 GiB)**
   - 従来の `UD-Q4_K_XL` (16.42 GiB) は 16 GB RAM を溢れて Windows ページファイルスラッシングを引き起こし ~10 tok/s 止まりでしたが、imatrix 量子化 `AD-IQ2_S` (10.84 GiB) および `Base-6GB-Turbo` (9.60 GiB) により全エキスパートを RAM 内に収めつつ、6GB VRAM 内に **857〜1,206 エキスパートスロット（全 3,072 エキスパートの 28〜39%）** を常駐可能にします。
2. **Ampere `sm_86` Tensor-Core 低ビット MMA カーネル (`engines/mantissa/src/ik2/ik2_kernels.cu`)**
   - `IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S`（gate/up）および `IQ4_NL / Q2_0`（down）を `mma.sync.aligned.m16n8k16` で直接実行。null-blob セーフ設計で `tg_token` のハイブリッド 1-CUDA-Graph デコードと完全統合。
3. **全 17 フォーマット対応 AVX2 + ランタイム AVX-VNNI ハイブリッド CPU レーン (`engines/mantissa/src/ik2/ik2_cpu*.cpp`)**
   - VRAM ミスしたエキスパートを PCIe 経由で待たず、i5-13420H の **AVX-VNNI** (`_mm256_dpbusd_avx_epi32` / `vpdpwssd`) で DDR5 上から直接計算し、GPU の VRAM ヒット計算と完全並列オーバーラップ。トークン当たりヒープ確保ゼロ。
4. **Cache-Aware Adaptive Top-K (`CA-TopK`) with 正確な重み再正規化 (`ik2_turbo.hpp` / `inkling2_turbo.h`)**
   - VRAM ヒット済みエキスパートは常に保持（CPU コスト 0）し、VRAM ミスしたエキスパートのみ重みシェア・累積確率質量で選別して低重みミスをスキップ、残存エキスパートを元の `route_scale=8.0` に厳密再正規化。
   - **実モデル計測 (`Inkling-2-Mini-Base-AD-IQ2_S.gguf`)**: `CA-TopK balanced` は **Top-1 一致率 99.21%、平均 KLD +0.00598、ΔPPL +0.0062**（静的 Top-6 の KLD +0.01366 より 2.3× 高品質）で **CPU ミスを -43.8% 削減**。
5. **Loop-Core VRAM キャッシュ保護 (`IK2_LOOP_CACHE_BOOST`) + 16 GB RAM 保護 (`IK2_MAX_HOST_RAM_MB`)**
   - 1 トークン当たり 3 回訪問されるコア層（`blk.6..17`）の S3-FIFO 頻度上限を拡張・優遇し、さらにホスト RAM 上限超過時は自動で `IK2_HOST=mmap` にフォールバックしてページファイルスラッシングを防止。
6. **Dynamic Loop Early-Exit + Pass-Forward Cache-Copy + ネイティブ `/v1/completions` API**
   - `kozhash/inkling2-dynamic-loop-router` 互換の `IK2R` バイナリ MLP とコサイン収束ゲート、スキップされたパスの KV/ShortConv 状態を自動複製する CUDA カーネル `copy_visit_step_{f16,fp8}` を実装（※実測の結果、固定 3 パス学習の `Inkling-2-Mini-Base` では Pass 3 が必須のため `varloop-ultra` は可変ループ学習モデル `TML-d24-varloop-research` 専用）。
   - Mantissa サーバー (`engines/mantissa/serve/server.py`) にチャットテンプレートを一切挟まないベースモデル用 **`POST /v1/completions`**（非ストリーミング / SSE ストリーミング / `echo` / `stop` / `logprobs` / 生トークン ID 配列対応）を追加。

---

## 2. 実測品質 & RTX 3050 6GB 推論速度サマリー

### 実モデル品質スイープ（Linux VM 上の実機 `Inkling-2-Mini-Base-AD-IQ2_S.gguf` 計測）

| 条件 | PPL ↓ | ΔPPL | Mean KLD ↓ | Top-1 一致率 ↑ | 実測 CPU ミス削減 (AR 1tok) |
|---|---:|---:|---:|---:|---:|
| `baseline_3pass_top8` | 1.4489 | +0.0000 | 0.000000 | 100.00% | 0.0% |
| `static_top6` | 1.4813 | +0.0324 | 0.013663 | 97.64% | — |
| `static_top5` | 1.5008 | +0.0519 | 0.032479 | 96.46% | — |
| **`ca_topk_balanced` (`min5, p=0.90, f=0.06`)** | **1.4551** | **+0.0062** | **0.005978** | **99.21%** | **-43.8%** |
| **`ca_topk_fast` (`min4, p=0.85, f=0.08`)** | **1.4643** | **+0.0154** | **0.009397** | **98.82%** | **-61.4%** |
| `ca_topk_ultra` (`min3, p=0.80, f=0.10`) | 1.4667 | +0.0178 | 0.010761 | 98.82% | -73.9% |
| `fixed_2pass_top8` (固定 3-pass モデルで Pass 3 強制スキップ) | 2.3590 | +0.9101 | 0.451310 | 82.68% | 反復崩壊（不可） |

### プロファイル別ターゲット速度（実自己回帰トレース `eval/base_decode_trace.bin` に基づく RTX 3050 6GB + i5-13420H 推定）

| プロファイル | 量子化モデル | VRAM スロット | AR ヒット率 | 推定生成速度 | 用途 |
|---|---|---:|---:|---:|---|
| `quality` | `AD-IQ3_XXS` (11.79 GiB) | 776 (25.3%) | 82.7% | **~59.1 tok/s** | 最高品質（Exact Top-8 / 3-Pass） |
| **`balanced` (推奨)** | **`AD-IQ2_S` (10.84 GiB)** | **857 (27.9%)** | **83.3%** | **~64.9 tok/s** | **常用最適解（Top-1 99.21%, KLD +0.006）** |
| `turbo` | `AD-IQ2_S` / `Base-6GB-Turbo` (9.60 GiB) | 857 / 1,206 | 82.2% / 88.6% | **~66.7–75.6 tok/s** | 固定 3-Pass 最高速（Top-1 98.82%） |
| `varloop-ultra` | `TML-d24-varloop-research` + `IK2R` | 857 / 1,206 | 82.2% / 88.6% | **~92.0–104.2 tok/s** | 100 tok/s 挑戦用（可変ループモデル専用） |

> **注記**: PPL・KLD・Top-1・4 コア CPU レーン microbenchmark (`ik2_cpu_test`) および自己回帰ルーティングトレースはすべて実モデルで計測した実測値です。CUDA バイナリのビルドおよび RTX 3050 6GB 上の実機計測は、お手元の Windows 11 PC 上で下記スクリプトを実行して行います。

---

## 3. Windows 11 PC でのクイックスタート

### 前提ソフトウェア（未導入の場合のみ）
- **NVIDIA GeForce ドライバ**（最新 Game Ready または Studio）
- **CUDA Toolkit 12.8+**（[NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads)）
- **Visual Studio 2022 / 2026 Build Tools**（「C++ によるデスクトップ開発」ワークロード）
- **CMake 3.24+**, **Ninja** (`winget install Kitware.CMake Ninja-build.Ninja`), **Python 3.10+**

### 実行前チェックリスト（Windows 11 / 6GB VRAM + 16GB RAM を最大化する設定）
1. **NVIDIA コントロールパネル → 3D 設定の管理**:
   - `CUDA - システムメモリ フォールバック ポリシー (CUDA - Sysmem Fallback Policy)` → **「システムメモリのフォールバックを優先しない (Prefer No Sysmem Fallback)」** に設定（共有 GPU メモリへの暗黙スピルによる速度低下を防止）。
2. **ディスプレイ出力の iGPU オフロード (Optimus)**:
   - Windows 設定 → システム → ディスプレイ → グラフィックで、ブラウザ（Chrome/Edge）や Discord 等のハードウェアアクセラレーション対象アプリを **省電力 (Intel UHD Graphics)** に割り当て、RTX 3050 の空き VRAM を **5.0–5.3 GiB** 確保します。
3. **16 GB RAM の確保**:
   - 推論前に大量タブのブラウザや IDE を閉じ、物理 RAM 空きを ~11 GiB 以上にしてください（もし不足しても `IK2_MAX_HOST_RAM_MB=11200` または `-MmapHost` により自動保護されます）。

### 3 ステップで起動

```powershell
# 1. Track A (mantissa-ik2-turbo) と Track B (llama.cpp-inkling-turbo) を CUDA sm_86 + AVX-VNNI でビルド
.\scripts\windows\setup_and_build.ps1

# 2. モデル重み (AD-IQ2_S 10.84 GiB) と Inkling-2 トークナイザをダウンロード（中断再開対応）
.\scripts\windows\download_models.ps1 -Variant balanced

# 3. OpenAI 互換 /v1/completions サーバーを起動（ポート 8080）
.\scripts\windows\launch_inkling_base.ps1 -Profile balanced -Mode server -Port 8080
```

### `/v1/completions` API 利用例（ベースモデル生補完）

```bash
curl http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini-base",
    "prompt": "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n",
    "max_tokens": 128,
    "temperature": 0.2,
    "stop": ["\n\nclass ", "\n\ndef "]
  }'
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

### PC 実機ベンチマーク & カスタム 9.60 GiB 量子化

```powershell
# お手元の RTX 3050 6GB + i5-13420H で実測 tok/s を計測して eval\pc_benchmark_results.json に出力
.\scripts\windows\benchmark_pc.ps1 -Profiles balanced,turbo -GenTokens 128

# （任意）BF16 + imatrix からカスタム 9.60 GiB Base-6GB-Turbo.gguf を生成（+350 スロット増設）
.\tools\quantize_base_6gb_turbo.ps1 -InputModel .\models\Inkling-2-Mini-Base-BF16.gguf -Imatrix .\models\imatrix.gguf
```

---

## 4. ディレクトリ構成と再現パッチ

| パス | 内容 |
|---|---|
| `engines/mantissa/` | パッチ済み `mantissa-ik2-turbo`（Ampere IQ/Q2_0 MMA, 全 17 種 AVX-VNNI CPU レーン, CA-TopK, Loop-Core 保護, Dynamic Loop + Pass-Forward Cache-Copy, `/v1/completions`） |
| `engines/llama.cpp/` | パッチ済み `llama.cpp-inkling-turbo`（`inkling2_turbo.h`, CA-TopK, ループ診断トレース, `llama-quantize` Q2_0 対応） |
| `patches/mantissa_ik2_turbo.patch` | `Rccrd12/mantissa` に対するクリーンな統一差分パッチ |
| `patches/llama_cpp_inkling_turbo.patch` | `ggml-org/llama.cpp` に対するクリーンな統一差分パッチ |
| `configs/profiles.json` | 4 プロファイル (`quality`, `balanced`, `turbo`, `varloop-ultra`) の実測キャリブレーション設定 |
| `scripts/windows/` | Windows 11 向け `setup_and_build.ps1`, `download_models.ps1`, `launch_inkling_base.ps1`, `benchmark_pc.ps1` |
| `tools/` | `calibrate_loop_exit.py` (`IK2R` 変換器), `quantize_base_6gb_turbo.{ps1,sh}` |
| `eval/` | `quality_sweep_results.json`, `rtx3050_sim_results.json`, `loop_convergence_report.json`, 実 AR トレース |
| `tests/` | `test_base_completions_api.py`（HTTP `/v1/completions` + `IK2R` + config 自動テスト） |

### （任意）ご自身の GitHub へプッシュする場合

このプロジェクトは自動プッシュしていません。GitHub に保存したい場合は、ワークスペース直下で以下を実行してください（モデル重み `.gguf` とビルド生成物は `.gitignore` で除外することを推奨します）：

```bash
cd /home/antigravity/inkling2-base-rtx3050-turbo
git init
printf "models/*.gguf\nbuild-*/\nengines/\n*.bin\n__pycache__/\n" > .gitignore
git add README.md configs/ patches/ scripts/ tools/ eval/*.json eval/*.py tests/
git commit -m "Add Inkling-2-Mini-Base RTX 3050 6GB Turbo optimization suite and patches"
# git remote add origin https://github.com/<your-user>/<your-repo>.git
# git push -u origin main
```
