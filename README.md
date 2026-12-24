# Tool Pick Observatory

**遅延ロード（Tool Search）とツール競合における AI ツール選択の公開実測＆回帰検査ツール**

> 公開ブラウザ観測所・ライブ実験台（登録不要・完全ローカル実行）：  
> **https://troroorosi.github.io/tool-pick-observatory/**

**In English:** When tools are loaded on demand, a tool the search does not return can never be picked. This repo measures that on the 158 tools of the official GitHub MCP server and gives you a dependency-free check for your own server: `python -I toolpick.py compare --before old.json --after new.json --tasks requests.tsv` prints the search rank of the right tool for each request before and after a description change, and exits with code 2 if any request got lost. On 192 requests whose authors never saw our rewrites, polishing four English descriptions barely changed BM25 top-5 recall for English requests (18/24 to 19/24). Adding one Japanese sentence raised it for Japanese requests from 6/24 to 20/24. The full rewrite also pushed 6 requests out of the top 5. In the same 192-request set, bge-m3 top-5 recall moved from 130/192 to 129/192, with 5 requests lost and 4 gained.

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

`rewritten` の 3 行は、採点に使う依頼文を見て書いた説明文の結果です。効果の大きさとしては読まないでください（下の 4）。

### 実測から見えた 4 つの構造的事実

1. **ツール肥大（15 → 60 ツール全載せ）による急落とツール名捏造**  
   `qwen2.5:latest` では 15 ツール全載せ 95.8% から 60 ツール全載せ **70.8%（-25.0pt）** へ急落し、`T04_en` では存在しないツール名 `actions_get_logs(...)` を捏造しました。
2. **語彙型（BM25）遅延ロードはトークンを約 87% 削るが、検索未発見が噴出する**  
   英語でも PR の通常会話欄にコメントする `add_issue_comment`（`T01_en`）が Top-5 から脱落。日本語プロンプトでは英語定義に対し **11/12（91.7%）が検索未発見** となりました。
3. **検索未発見時の「黙った誤選択（Silent Wrong Call on Miss）」にモデル間で 3 倍の差**  
   正解ツールが Top-5 に無いとき、`gemma4:e4b-it-qat` は 10/12 件で正直に `none` を返しましたが、`qwen2.5:latest` は **6/12 件（50%）で無関係なツールを黙って誤選択** しました（例：シークレット漏洩の一覧取得 `T06_ja` で書き込み系の `update_secret_scanning_alert` を選択）。ただし、この 6 件のうち 3 件は、依頼文と共通する語が無い 0 点のツールを選んだものです。実測時の BM25 は候補 5 件に満たない分を 0 点のツールで埋めていました。0 点を返さない検索では起きない分が含まれます（いまの CLI は 0 点のツールを返しません）。
4. **説明文を直した効果は、初めて見る依頼文では小さかった（訂正あり）**
   公開当初、4 ツールの説明文を直すと BM25 英語が 12/12 になったと書きました。この数字は効果の証拠になりません。リライト文は採点に使う 24 問を見て書かれ、同じ言い回しを含んでいたからです。リライト文を知らない書き手の依頼文 192 件で測り直した結果が次の節です。

## 初めて見る依頼文での測り直し（BM25、5 位以内に入った件数）

| 依頼 | 言語 | 公式の説明文 | 英語だけ書き直し | 英語＋日本語 1 文 |
|---|---|---:|---:|---:|
| 説明文を変えた 4 ツールへの依頼 | 英語 | 18/24 | 19/24 | 18/24 |
| 説明文を変えた 4 ツールへの依頼 | 日本語 | 6/24 | 8/24 | **20/24** |
| 変えていない近くの 12 ツールへの依頼 | 英語 | 55/72 | 53/72 | 53/72 |
| 変えていない近くの 12 ツールへの依頼 | 日本語 | 13/72 | 13/72 | 12/72 |

- **効いたのは日本語の 1 文です。** 英語の説明文を丁寧に書き直しても、初見の英語の依頼ではほぼ変わりませんでした。
- **直した事で見つからなくなった依頼が 6 件あります。** 3 件は隣のツール、3 件は直したツール自身への依頼です。たとえば `get_file_blame` は「who last changed lines 40 through 90 of …」で 1 位から 11 位に落ちました。公式の文に別の意味で入っていた `through` が偶然一致していて、書き直しでその語が消えたためです。
- 依頼文は Gemini と Grok が、16 ツールの公式の説明文だけを読んで書きました。正解は別の AI（Codex と Gemini）にも付けさせ、192 件すべて一致しました。照合役は答えのファイルがある場所で動いたため、一致率は独立した測定ではなく点検として読んでください。最後に Claude が全件を読み、誤りは見つかりませんでした。
- 採点は依頼文ごとに指定した基準ツールの名前で行います。たとえば H020 のリアクションには、基準の `add_issue_comment` に加えて `add_issue_comment_reaction` も使えます。指定した基準ツールが圏外なら、代替ツールの順位にかかわらず未発見と数えます。

同じ 192 件を多言語埋め込み検索（bge-m3、Top 5）で測ると、公式の説明文で **130/192**、英語＋日本語リライト後で **129/192** でした。英語は 68/96 → 68/96、日本語は 62/96 → 61/96。新たに順位圏内に入った依頼が 4 件、落ちた依頼が 5 件あり、BM25 と埋め込み検索で落ちた依頼は重複しませんでした。各依頼の順位・候補・モデルのダイジェストは [data/embed_heldout.json](data/embed_heldout.json) にあります。ここで測ったのは基準ツールの検索順位です。

```bash
python -I toolpick.py compare --tasks data/tasks_heldout.json --rewrites data/rewrites.json
python -I toolpick.py compare --tasks data/tasks_heldout.json --rewrites data/rewrites_en.json
python -I toolpick.py compare --mode embed --tasks data/tasks_heldout.json --rewrites data/rewrites.json
```

### 元の24問で観測した誤選択の追試

元の T03_en は、既存の PR レビューコメントへの返信とリアクションを1回のツール選択で求めます。qwen2.5 の15ツール条件で同じ依頼と候補順を使って3回ずつ追試すると、公式の説明文では全3回で返信とリアクションの両方を扱える `add_reply_to_pull_request_comment`、リライト条件では全3回でリアクション専用の `add_pull_request_review_comment_reaction` を選びました。この候補集合の中で説明文が変わったのは、通常の PR 会話欄向けの `add_issue_comment` だけでした。[追試の6件](data/t03_followup.jsonl)

### qwen3.5:9b での追加実測

元の24問を公式説明文で測った追加48試行です。依頼ごとに正解を含む15ツールの集合では **22/24** 正解（入力平均1,048トークン）、158ツールから bge-m3 の上位5件を渡すと **23/24**（平均444トークン、正解候補の未発見0件）。英語の通常PRコメント依頼 T01_en は両方でレビュー系ツールに誤選択しました。ツール名の選択だけを評価し、GitHub への書き込みなどは実行していません。[全48試行](data/trials_qwen35.jsonl)・[集計とモデルのバージョン](data/results_qwen35.json)

## 1 コマンドでの再現・自作 MCP の回帰検査（依存ゼロ・Python 標準ライブラリのみ）

```bash
git clone https://github.com/TroroOrosi/tool-pick-observatory.git
cd tool-pick-observatory

# 単体テスト
python -m unittest discover -s . -p "test_*.py" -v

# スキーマ肥大と説明文衝突ペアの検査（自作 tools/list JSON を渡すことも可能）
python -I toolpick.py inspect
python -I toolpick.py inspect path/to/your_tools_list.json

# 自分のツールの説明文を変える前と後を比べる。見つからなくなった依頼があれば終了コード 2
# tools/list の JSON-RPC 応答（result.tools）をそのまま指定可能
# requests.tsv は 1 行に「ツール名<TAB>依頼文」
python -I toolpick.py compare --before old.json --after new.json --tasks requests.tsv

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
