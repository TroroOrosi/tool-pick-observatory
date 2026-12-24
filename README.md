# Tool Pick Observatory

**遅延ロード（Tool Search）とツール競合における AI ツール選択の公開実測＆回帰検査ツール**

> 公開ブラウザ観測所・ライブ実験台（登録不要・完全ローカル実行）：  
> **https://troroorosi.github.io/tool-pick-observatory/**

## なぜ作ったか（核心の問い）

MCP サーバーを多数つなぐとツール定義だけで数万トークンを消費するため、遅延ロード（Tool Search / Progressive Disclosure）が急速に普及しています。しかし、MCP サーバー作者や AI 開発者にとって死活問題が残っています。

> **遅延ロードは全載せの「誤選択」を減らすのか、それとも「検索で見つからない（未発見）」という別の失敗へすり替えるだけなのか？**  
> **そして、説明文を書き換えると本当に選ばれるようになり、他のタスクに回帰（副作用）は起きないのか？**

本リポジトリは、実在する公式 OSS サーバー [`github/github-mcp-server`](https://github.com/github/github-mcp-server)（commit `abadc771cd`, 2026-12-23, MIT License）の公式 `__toolsnaps__` から重複バリアントを除いた **158 ユニークツール**（入力スキーマ総量 193,271 文字・全スナップショット 482,911 文字）を使い、全載せ vs 遅延ロード（BM25 / 多言語埋め込み）× 日英 24 タスク（12 シナリオ対）× 2 モデル（計 **336 試行**）を実測し、全ログ（`data/trials.jsonl`）と 1 コマンド回帰検査 CLI（`toolpick.py`）を公開しています。

## 初期実測の要点（全 336 試行・実トークン `prompt_eval_count` 計測）

| 版 | モデル | 条件 | 言語 | 正選択 | 候補内誤選択 | 検索未発見 | 未発見時の黙誤選択 | 平均入力トークン | 平均応答(ms) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| baseline | `gemma4:e4b-it-qat` | `full_15` | 日英(24) | **24/24 (100.0%)** | 0 | 0 | 0 | 1,164 | 2,538 |
| baseline | `gemma4:e4b-it-qat` | `full_60` | 日英(24) | 23/24 (95.8%) | 0 | 0 | 0 | 3,932 | 4,619 |
| baseline | `gemma4:e4b-it-qat` | `bm25_top5_158` | 英語(12) / 日本語(12) | 11/12 (91.7%) / **1/12 (8.3%)** | 0 / 0 | 1 / **11** | 0 / 2 | 459 / 589 | 2,267 / 1,374 |
| baseline | `gemma4:e4b-it-qat` | `embed_top5_158` | 日英(24) | **24/24 (100.0%)** | 0 | 0 | 0 | 485 | 1,466 |
| baseline | `qwen2.5:latest` | `full_15` | 日英(24) | 23/24 (95.8%) | 1 | 0 | 0 | 1,032 | 3,544 |
| baseline | `qwen2.5:latest` | `full_60` | 日英(24) | **17/24 (70.8%)** | 6 | 0 | 0 | 3,479 | 8,539 |
| baseline | `qwen2.5:latest` | `bm25_top5_158` | 英語(12) / 日本語(12) | 11/12 (91.7%) / **1/12 (8.3%)** | 0 / 0 | 1 / **11** | 0 / **6** | 410 / 524 | 2,469 / 1,640 |
| baseline | `qwen2.5:latest` | `embed_top5_158` | 日英(24) | 22/24 (91.7%) | 2 | 0 | 0 | 436 | 1,550 |
| rewritten | `gemma4:e4b-it-qat` | `bm25_top5_158` | 英語(12) / 日本語(12) | **12/12 (100.0%)** / 5/12 (41.7%) | 0 / 0 | 0 / 7 | 0 / 2 | 473 / 600 | 1,361 / 1,299 |
| rewritten | `qwen2.5:latest` | `bm25_top5_158` | 英語(12) / 日本語(12) | **12/12 (100.0%)** / 5/12 (41.7%) | 0 / 0 | 0 / 7 | 0 / 5 | 424 / 548 | 1,565 / 1,634 |
| rewritten | `qwen2.5:latest` | `embed_top5_158` | 日英(24) | **24/24 (100.0%)** | 0 | 0 | 0 | 437 | 1,425 |

### 実測から見えた 4 つの構造的事実

1. **ツール肥大（15 → 60 ツール全載せ）による急落とツール名捏造**  
   `qwen2.5:latest` では 15 ツール全載せ 95.8% から 60 ツール全載せ **70.8%（-25.0pt）** へ急落し、`T04_en` では存在しないツール名 `actions_get_logs(...)` を捏造しました。
2. **語彙型（BM25）遅延ロードはトークンを約 87% 削るが、検索未発見が噴出する**  
   英語でも PR の通常会話欄にコメントする `add_issue_comment`（`T01_en`）が Top-5 から脱落。日本語プロンプトでは英語定義に対し **11/12（91.7%）が検索未発見** となりました。
3. **検索未発見時の「黙った誤選択（Silent Wrong Call on Miss）」にモデル間で 3 倍の差**  
   正解ツールが Top-5 に無いとき、`gemma4:e4b-it-qat` は 10/12 件で正直に `none` を返しましたが、`qwen2.5:latest` は **6/12 件（50%）で無関係なツールを黙って誤選択** しました（例：シークレット漏洩の一覧取得 `T06_ja` で書き込み系の `update_secret_scanning_alert` を選択）。
4. **説明文リライトの効果と回帰（副作用）**  
   未発見・誤選択が出た 4 ツール（`add_issue_comment`, `hide_issue_comment`, `get_job_logs`, `get_file_blame`）の説明文に用途・境界・日本語要約を足すと、BM25 英語は **12/12（100%）**、BM25 日本語は対象 4 件すべて回復、さらに `qwen2.5` + `embed_top5_158` でも曖昧だった `add_issue_comment` 2 件が直り **24/24（100%）** に到達しました。一方、`qwen2.5` の `full_15` では `T01_ja` が直った代わりに `T03_en` で 1 件の揺れが生じており、説明文変更時の回帰検査の必要性も実測で示されました。

## 1 コマンドでの再現・自作 MCP の回帰検査（依存ゼロ・Python 標準ライブラリのみ）

```bash
git clone https://github.com/TroroOrosi/tool-pick-observatory.git
cd tool-pick-observatory

# 単体テスト
python -m unittest discover -s . -p "test_*.py" -v

# スキーマ肥大と説明文衝突ペアの検査（自作 tools/list JSON を渡すことも可能）
python -I toolpick.py inspect
python -I toolpick.py inspect path/to/your_tools_list.json

# Tool Search の検索未発見率をミリ秒で回帰検査（CI用しきい値つき）
python -I toolpick.py search-audit --mode bm25 --top-k 5 --fail-under 0.8

# ローカル Ollama を使った全条件ベンチマークの再実行（要: ollama pull bge-m3 gemma4:e4b-it-qat qwen2.5）
python -I toolpick.py bench --models gemma4:e4b-it-qat,qwen2.5:latest --rewrites data/rewrites.json

# 実測ログからブラウザ観測所 HTML を再生成
python -I toolpick.py build
```

公式スナップショットの再取得（固定コミット `abadc771`）：
```bash
python -I scripts/fetch_github_mcp.py
```

## 限界と今後の拡張

- 本初期版はローカル軽量モデル 2 種（`gemma4:e4b-it-qat`, `qwen2.5:latest`）と透明な BM25 / `bge-m3` 検索器による 24 タスク（日英 12 対）の予備実測です。商用クライアント組み込みの Tool Search（Claude Code 等）やフロンティアモデルそのものの数値ではありません。
- 次の拡張予定：①より大型のローカルモデル・商用モデルでの追試、②Playwright MCP / Notion MCP 等を同居させたマルチサーバー競合データセット追加、③説明文改善案の公開サーバー向け再現レポート精査。

## ライセンスと帰属

- コード・テスト・タスク定義・観測所 HTML：MIT License (Copyright (c) 2026 FORMEIA)
- `data/github_mcp_158.json`：`github/github-mcp-server`（commit `abadc771cdadacb4de16dc59dd8faf748ee82ab6`）の公式 `__toolsnaps__` に基づく正規化データ（MIT License, Copyright (c) 2025 GitHub）
