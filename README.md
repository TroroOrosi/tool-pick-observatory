# Tool Pick Observatory

**AIが検索語を書く実製品条件での遅延ロード（Tool Search）とツール競合の公開実測＆回帰検査ツール**

> 公開ブラウザ観測所・ライブ実験台（登録不要・完全ローカル実行）：  
> **https://troroorosi.github.io/tool-pick-observatory/**

**In English:** Earlier tool-retrieval benchmarks (and our own first release) fed raw user prompts straight into BM25. Real products (Anthropic `tool_search_tool_bm25`, Claude Code `ToolSearch`, OpenAI `tool_search`) let the AI write the search query. Re-measuring all 158 official GitHub MCP tools (`__toolsnaps__`, indexing tool names, descriptions, and parameter descriptions) with AI-written queries flips the headline findings: on 192 unseen English/Japanese requests, raw-prompt BM25 top-5 recall was 91/192 (16/96 Japanese), whereas Claude Opus 5.6 wrote pure English queries for 96/96 Japanese requests and reached **183/192** (89/96 Japanese) with official descriptions untouched. Adding a Japanese sentence to four English descriptions—which appeared to boost raw-prompt Japanese recall from 6/24 to 21/24—actually **hurt** Opus 5.6 (184→182/192, losing `H036` and `H142` via BM25 length penalty) and hurt `bge-m3` under GPT-6.2-sol (189→187/192, 4 lost). For lightweight local models (`gemma4:e4b-it-qat`, `qwen2.5:latest`), adding a single `"in English"` line to the tool-search prompt raised Japanese recall from 7/12 to 10/12 and 8/12 without editing any tool description. What **still fails** in real-product conditions is naming-vs-use mismatch (`add_issue_comment` for PR comments, `get_file_contents` for directory listing), crowded overlapping tools (`issue_write` pushed to rank 8 even when its exact name is queried), and description edits that push queries out of top-5.

## 測り直しによる訂正と核心の問い

初期版では利用者の依頼文（日本語を含む生文）をそのまま BM25 検索器に入れており、「BM25遅延ロードは日本語で 91.7% 未発見」「説明文に日本語を 1 文足すと初見の日本語で 6/24 → 20/24 に効く」と報告していました。
しかし実際の製品（Anthropic `tool_search_tool_bm25_20251119`・Claude Code `ToolSearch`・OpenAI Responses API `tool_search`）では、**AI自身が検索語（英語キーワードや自然言語クエリ）を書き、見つからなければ再検索し、クライアントによっては遅延ツール名一覧から直接指定します**。

本版では、公式 [`github/github-mcp-server`](https://github.com/github/github-mcp-server)（commit `abadc771cd`, 2026-12-23, MIT License）の `__toolsnaps__` 158 ユニークツールに対し、**引数説明文（855件）まで含めツール名の二重カウントを除いた製品準拠 BM25 索引**と `bge-m3` で、AI が検索語を書く実製品条件を測り直しました。

## 1. 初見192問（英語96・日本語96）：生文検索 vs AI検索語（Top-5）

書き手がリライト文を一切見ていない初見192問（[data/tasks_heldout.json](data/tasks_heldout.json)）での比較（全クエリ・順位ログは [data/agent_heldout_192.json](data/agent_heldout_192.json)）：

| 検索語の生成元 | 日本語→純英語 | 正式名直書き | 改変4ツール・英 (公式→英→英+日) | 改変4ツール・日 (公式→英→英+日) | 隣接12ツール・日 (公式BM25) | BM25 合計 (公式→英→英+日) | `bge-m3` 合計 (公式→英→英+日) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧・利用者の生文そのまま | 0/96 | 0/192 | 18→19→19/24 | **6→7→21/24** | 10/72 | 91→92→105/192（喪失4） | 127→128→131/192（喪失1） |
| **実製品・Claude Opus 5.6** | **96/96** | **0/192** | 24→24→**23**/24 | 22→23→**22**/24 | **67/72** | **183→184→182/192（喪失2）** | **182→181→181/192（喪失1）** |
| **実製品・GPT-6.2-sol** | 73/96（23日英） | 90/192 | 20→22→22/24 | 21→22→23/24 | **72/72** | **184→187→188/192（喪失0）** | **189→188→187/192（喪失4）** |

- **日本語1文追記の逆効果（BM25 文書長ペナルティによる自爆回帰）**：Opus 5.6 は日本語依頼96件すべてを純英語クエリで検索し、公式原文のまま **183/192（95.3%）** を発見しました。説明文に日本語1文を足すと `add_issue_comment` の索引トークン長が 96 → 133 に膨らみ、BM25 の文書長ペナルティで英語クエリ2件（`H036`: `create issue comment`、`H142`: `add pull request comment not review comment`）が **5位→6位へ脱落** しました。`bge-m3` 埋め込み検索でも Opus 5.6 は 182→181、GPT-6.2-sol は 189→187（4件脱落）と後退しました。
- **別解許容での感度確認**：同等ツール（`add_comment_to_pending_review`、`add_issue_comment_reaction`、`create_issue` 等）を正解に含めても、Opus 5.6 は 185→186→184/192、GPT-6.2-sol は 185→188→189/192 で結論は変わりません。

## 2. 元の24問（日英12対）：軽量モデル・英語ヒント1行・再検索・名前一覧

全ログは [data/agent_queries_24.json](data/agent_queries_24.json) にあります。

| モデル / 条件（公式原文・製品準拠BM25 Top-5） | 英語 (12) | 日本語 (12) | 合計 (24) | 観測された挙動 |
|---|---:|---:|---:|---|
| 旧・利用者の生文そのまま | 11/12 | **1/12 (8.3%)** | 12/24 | 日本語と英語の文字種差で 11/12 が未発見に見えた旧基準 |
| `gemma4:e4b-it-qat`（中立プロンプト） | 11/12 | 7/12 | **18/24** | 日本語12問中5問で日本語クエリを出し、4件が0点脱落 |
| **`gemma4:e4b-it-qat`（+英語検索ヒント1行）** | 11/12 | **10/12 (83.3%)** | **21/24** | 説明文改変ゼロで純英語12/12化。残る未発見は `T01_ja`(12位) と `T06_ja`(128位) |
| `qwen2.5:latest`（中立プロンプト） | 10/12 | 7/12 | **17/24** | 日本語12問中4問で日本語クエリを出し、3件が0点脱落 |
| **`qwen2.5:latest`（+英語検索ヒント1行）** | 10/12 | **8/12 (66.7%)** | **18/24** | 純英語12/12化。残る未発見は命名・専門語ズレ4件 |
| **Claude Opus 5.6**（1回検索 → 再検索 / 名前一覧） | 11/12 → **12/12** | **12/12** | **23/24 → 24/24** | 唯一落ちた `T01_en`(7位) を再検索で2位挽回。名前一覧提示も 24/24 |
| **GPT-6.2-sol**（1回検索 / 名前一覧） | **12/12** | **12/12** | **24/24** | 日英併記＋事前知識で1発 24/24。名前一覧提示も 24/24 |

## 3. 実製品条件でも本当に残る 3 つの構造的失敗

1. **命名と用途のズレ（Naming-Use Gap）**：PR 通常会話欄コメントを担う `add_issue_comment`（名前に `issue` のみ）は、Opus 5.6（`T01_en` 7位・`H022` 7位・`H125` 10位）でも `gemma4:e4b`・`qwen2.5`（12位）でも1回目 BM25 で Top-5 から落ちました。ディレクトリ一覧を兼ねる `get_file_contents` は Opus 5.6 の `list files in repository folder`（`H155`）で **110位** に落ちました。
2. **新旧重複・細分化ツールによる押し出し**：158 ツール集合に `issue_write` と `update_issue_labels` / `update_issue_state` 等が同居するため、Opus 5.6 の `close issue and add label`（`H037`, `H108`）は **22位** に沈み、GPT-6.2-sol が正式ツール名 `issue_write` そのものをクエリに入れた `H116` でも **8位** に押し出されました。
3. **再検索はモデルの事前知識に依存する**：1回目 BM25 で落ちた全 18 件（Opus 10件・GPT 8件）に紛らわしい Top-5 候補を見せて判断させたところ、**黙った誤選択は 0/18 件**、**17/18 件** を再検索で Top-5 へ挽回しました（残る `H155` は妥当な代替 `get_repository_tree` を選択）。しかし挽回した全 17 件の 2 回目クエリには `add_issue_comment` や `issue_write` の正式ツール名が現れており、**モデルの事前学習に無い自作・社内 MCP サーバーでは同じ再検索挽回は期待できません**。

### MCP作者・クライアント開発者が変えるべきこと
- **MCP サーバー作者**：英語説明文に日本語を足すのではなく、①用途と名前がズレたツール名の見直し、②重複・細分化ツールの整理、③AIが自然に書く英語検索語を固定再生した回帰テスト（下の `compare --queries` / `--query-model`）を CI に入れる。
- **MCP クライアント／ハーネス開発者**：BM25 を使う場合は検索ツールの説明に「英語で検索語を書く」旨を1行明記し、未発見時の再検索と（ツール数が数百以下なら）遅延ツール名一覧の提示を設計の軸にする。

## 4. 1コマンドでの再現・自作 MCP の回帰検査（依存ゼロ・Python標準ライブラリのみ）

```bash
git clone https://github.com/TroroOrosi/tool-pick-observatory.git
cd tool-pick-observatory

# 単体テスト
python -m unittest discover -s . -p "test_*.py" -v

# 保存済みの Opus 5.6 検索語（初見192問）を再生して、日本語追記による自爆脱落（H036, H142）を再現（終了コード 2）
python -I toolpick.py compare --tasks data/tasks_heldout.json --queries data/agent_heldout_192.json --queries-model opus-5.6 --rewrites data/rewrites.json

# ローカル Ollama モデルに検索語を書かせて自作 tools/list（JSON-RPC result.tools 可）の変更前後を回帰検査
python -I toolpick.py compare --before old.json --after new.json --tasks requests.tsv --query-model gemma4:e4b-it-qat --english-hint

# 固定の検索語 TSV（ツール名<TAB>AI検索語）でモデル無し・ミリ秒のCI回帰検査（1件でも圏外落ちで終了コード 2）
python -I toolpick.py compare --before old.json --after new.json --tasks queries.tsv

# スキーマ肥大・説明文衝突の検査 / ブラウザ観測所 HTML の再生成
python -I toolpick.py inspect
python -I toolpick.py build
```

## 5. 旧・対照データ（生文検索336試行＋qwen3.5:9b 48試行）

初期版の全336試行（[data/trials.jsonl](data/trials.jsonl)・[data/results.json](data/results.json)）、qwen3.5:9b 48試行（[data/trials_qwen35.jsonl](data/trials_qwen35.jsonl)）、T03_en 追試6件（[data/t03_followup.jsonl](data/t03_followup.jsonl)）は、全載せ（15→60ツール肥大で `qwen2.5` が 95.8%→70.8% に急落・ツール名捏造）および受動生文検索との対照ログとしてそのまま保持しています。

## 6. 先行研究と限界

- **近い先行研究**：MCP-Zero（arXiv:2506.01056）、Tool Retrieval Bridge（2604.07816）、Completeness and Cost of Retrieval Structures（2610.41905）、Tool Recommendation for Multi-Step Agents（2610.23707）、Active Tool Discovery（2612.22756）。能動検索・クエリ書き換え・多段完備性は先行研究がある一方、日英依頼でのAI検索語生成差と説明文改変（BM25文書長ペナルティによる自爆回帰）は未検証でした。
- **限界**：① 158 ツールは公式 `__toolsnaps__` 全集合（`_ff_` 機能フラグ付き7件と新旧重複を含む）であり、既定設定の実サーバー単体 `tools/list` とは異なります。② BM25 実装は Anthropic 内部の非公開検索器ではなく標準 Okapi BM25（k1=1.5, b=0.75）です。③ フロンティア2系統の検索語は 24〜48 問ごとのバッチ実行で取得しました（ローカル2モデルは1問1API呼び出しで独立実行）。④ GitHub MCP は公開有名サーバーのため、再検索時にモデルが公式ツール名を記憶している影響が含まれます。

## ライセンスと帰属

- コード・テスト・タスク定義・観測所 HTML：MIT License (Copyright (c) 2026 FORMEIA)
- `data/github_mcp_158.json`：`github/github-mcp-server`（commit `abadc771cdadacb4de16dc59dd8faf748ee82ab6`）の公式 `__toolsnaps__` に基づく正規化データ（MIT License, Copyright (c) 2025 GitHub）
