# Tool Pick Observatory

PR の会話欄にコメントを残したい。ツールの説明文に日本語を1文足しても、AI は同じツールを見つけられるでしょうか。

Claude Opus 5.6 が書いた検索語 `comment on pull request timeline`（H125）を固定しました。GitHub MCP Server v2.4.2 の既定設定では、英語改稿に日本語を加えると `add_issue_comment` が **2位から3位** に移りました。設定を一つ変えて Issue の操作を細分化すると、同じ変更で **2位から6位** に落ち、最初の5候補から消えました。

[ブラウザで比較する](https://troroorosi.github.io/tool-pick-observatory/#own) ｜ [オフライン版](docs/index.html) を保存して開き、既定 48、issues_granular 64、合成 158 の各ボタンで同じ3検索語を試せます。入力はページ内で処理します。

**Scope.** We replay recorded AI queries against two real GitHub MCP tool lists and one synthetic union. Ranks are from a local BM25 implementation. They measure candidate retrieval only. We did not measure a hosted search backend, final tool use, or task completion.

## 実サーバーの一覧で何が変わるか

各セルは公式原文 → 英語改稿 → 英語改稿＋日本語。モデル欄は指定ツールが上位5件に入った依頼の数です。正解ツールが存在する依頼に限るため、分母は設定ごとに異なります。設定間で合計の大小を比較しないでください。

| ツール一覧 | 対象 / 192 | Opus 5.6 | GPT-6.2-sol | H125 の順位（Opus） |
|---|---:|---:|---:|---:|
| [既定 48](data/github_2.4.2_default.json) | 96 | 93 → 93 → 93 | 94 → 95 → 95 | 3 → 2 → 3 |
| [issues_granular 64](data/github_2.4.2_granular.json) | 108 | 106 → 106 → 105 | 103 → 105 → 105 | 5 → 2 → 6 |
| [合成 158](data/github_mcp_158.json) | 192 | 183 → 184 → 182 | 184 → 187 → 188 | 10 → 5 → 10 |

**訂正**　初版は利用者の文をそのまま検索し、日本語追記の効果を過大に見積もりました。次の版は、合成158件で公式原文と日英併記を比べたときの脱落を、英語改稿に日本語を足したときの脱落として紹介しました。Opus の順位を段階別に示します。

| 検索語 | 原文 | 英語改稿 | 日本語追記 | 圏外に落ちた段階 |
|---|---:|---:|---:|---|
| H036 · create issue comment | 5 | 6 | 6 | 英語改稿 |
| H125 · comment on pull request timeline | 10 | 5 | 10 | 日本語追記 |
| H142 · add pull request comment not review comment | 5 | 5 | 6 | 日本語追記 |

[英語改稿](data/rewrites_en.json) と [日英併記](data/rewrites.json) は同じ4ツールに対する変更案です。一覧にあるものにのみ適用します。検索語は158件を想定して生成したものを各条件に再利用しています。設定に応じた検索語の変化は測っていません。

## 1. 合成158件での初見192問（英語96・日本語96）：生文検索 vs AI検索語（Top-5）

書き手がリライト文を一切見ていない初見192問（[data/tasks_heldout.json](data/tasks_heldout.json)）での比較（全クエリ・順位ログは [data/agent_heldout_192.json](data/agent_heldout_192.json)）：

| 検索語の生成元 | 日本語→純英語 | 正式名直書き | 改変4ツール・英 (公式→英→英+日) | 改変4ツール・日 (公式→英→英+日) | 隣接12ツール・日 (公式BM25) | BM25 合計 (公式→英→英+日) | `bge-m3` 合計 (公式→英→英+日) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧・利用者の生文そのまま | 0/96 | 0/192 | 18→19→19/24 | **6→7→21/24** | 10/72 | 91→92→105/192（喪失4） | 127→128→131/192（喪失1） |
| **保存検索語・Claude Opus 5.6** | **96/96** | **0/192** | 24→24→**23**/24 | 22→23→**22**/24 | **67/72** | **183→184→182/192（喪失2）** | **182→181→181/192（喪失1）** |
| **保存検索語・GPT-6.2-sol** | 73/96（23日英） | 90/192 | 20→22→22/24 | 21→22→23/24 | **72/72** | **184→187→188/192（喪失0）** | **189→188→187/192（喪失4）** |

「喪失」は公式原文から日英併記への比較です。英語改稿を起点にした日本語追記の差は BM25 で Opus −2件、GPT ＋1件。bge-m3 では Opus ±0件、GPT −1件です。小さな差から日本語追記の一般的な優劣は決められません。

## 2. 元の24問（日英12対）：軽量モデル・英語ヒント1行・再検索・名前一覧

全ログは [data/agent_queries_24.json](data/agent_queries_24.json) にあります。

| モデル / 条件（公式原文・合成158件のローカルBM25 Top-5） | 英語 (12) | 日本語 (12) | 合計 (24) | 観測された挙動 |
|---|---:|---:|---:|---|
| 旧・利用者の生文そのまま | 11/12 | **1/12 (8.3%)** | 12/24 | 日本語と英語の文字種差で 11/12 が未発見に見えた旧基準 |
| `gemma4:e4b-it-qat`（中立プロンプト） | 11/12 | 7/12 | **18/24** | 日本語12問中5問で日本語クエリを出し、4件が0点脱落 |
| **`gemma4:e4b-it-qat`（+英語検索ヒント1行）** | 11/12 | **10/12 (83.3%)** | **21/24** | 説明文改変ゼロで純英語12/12化。残る未発見は `T01_ja`(12位) と `T06_ja`(128位) |
| `qwen2.5:latest`（中立プロンプト） | 10/12 | 7/12 | **17/24** | 日本語12問中4問で日本語クエリを出し、3件が0点脱落 |
| **`qwen2.5:latest`（+英語検索ヒント1行）** | 10/12 | **8/12 (66.7%)** | **18/24** | 純英語12/12化。残る未発見は命名・専門語ズレ4件 |
| **Claude Opus 5.6**（1回検索 → 再検索 / 名前一覧） | 11/12 → **12/12** | **12/12** | **23/24 → 24/24** | 唯一落ちた `T01_en`(7位) を再検索で2位挽回。名前一覧提示も 24/24 |
| **GPT-6.2-sol**（1回検索 / 名前一覧） | **12/12** | **12/12** | **24/24** | 初回検索で 24/24。名前一覧提示も 24/24 |

英語ヒントの追加試行は日本語12問のみです。合計には中立条件の英語12問を再利用しています。

## 3. 自分の設定で確認すること

- **ツールの有無**　GPT の H116 は `issue_write` を検索語に含めても合成一覧で8位、既定で4位です。細分化設定ではその名前自体がありません。[公式の切替規則](https://github.com/github/github-mcp-server/blob/abadc771cdadacb4de16dc59dd8faf748ee82ab6/pkg/github/feature_flags.go#L131-L132) を無視して一覧を結合すると、実際には排他的なツールも競合します。
- **検索語と用途**　Opus の H155（`list files in repository folder`）で `get_file_contents` は合成一覧で110位、既定で32位。実際のクライアントが名前一覧を見せるか、別解を許すかも確認してください。
- **再検索の限界**　24問と192問の初回未発見計18件のうち、17件で再検索後に正解ツールが候補に戻りました。17件すべての再検索語に正式名がありました。名前の出所や非公開サーバーでの再現性は不明です。発見後にツールを実行した成績は含みません。

## 4. 比較の再現

Python 標準ライブラリのみで保存検索語を再生できます。リポジトリ直下で実行してください。

```bash
# 合成158件。日本語を加える前後の差は184→182、H125とH142が脱落して終了コード2
python -I toolpick.py compare --tasks data/tasks_heldout.json --queries data/agent_heldout_192.json --queries-model opus-5.6 --baseline-rewrites data/rewrites_en.json --rewrites data/rewrites.json

# 既定48件。93/96→93/96、終了コード0
python -I toolpick.py compare --before data/github_2.4.2_default.json --present-only --tasks data/tasks_heldout.json --queries data/agent_heldout_192.json --queries-model opus-5.6 --baseline-rewrites data/rewrites_en.json --rewrites data/rewrites.json

# 細分化64件。106/108→105/108、H125が脱落して終了コード2
python -I toolpick.py compare --before data/github_2.4.2_granular.json --present-only --tasks data/tasks_heldout.json --queries data/agent_heldout_192.json --queries-model opus-5.6 --baseline-rewrites data/rewrites_en.json --rewrites data/rewrites.json
```

`--baseline-rewrites` を外すと公式原文が起点です。両側の説明文は元の一覧に別々に適用します。`--present-only` は変更前に正解ツールのない依頼だけを件数付きで除外します。通常のCIでは省いてください。変更後に正解ツールが消えると入力エラーになります。既定では上位5件から1件でも落ちると終了コード2です。

```bash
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

## 6. データの出所と限界

- [公式配布版 v2.4.2](https://github.com/github/github-mcp-server/releases/tag/v2.4.2)（8cdb812、Windows x86_64）を `stdio` と `stdio --features issues_granular` で起動。ダミー認証値で初期化し、`tools/list` の name、title、description、inputSchema を保存しました。GitHub の操作は行っていません。合成一覧の元のコミットとは別版です。
- 158件は機能フラグをまたぐ公式スナップショットの和集合です。検索はローカルの Okapi BM25（k1=1.5、b=0.75、英単語と日本語文字バイグラム）で、名前、タイトル、説明、直下の引数名と説明、enum値を使用します。Opus と GPT の検索語は24〜48問単位で生成しました。モデルにツール名を見せる条件も別に模擬しました。[Claude Code のツール検索](https://code.claude.com/docs/en/mcp#scale-with-mcp-tool-search) のように名前が先に見えるクライアントでは結果が変わり得ます。
- 関連研究は [MCP-Zero](https://arxiv.org/abs/2506.01056)、[Tool Retrieval Bridge](https://arxiv.org/abs/2604.07816)、[Active Tool Discovery](https://arxiv.org/abs/2612.22756) を参照してください。

## ライセンスと帰属

- コード・テスト・タスク定義・観測所 HTML：MIT License (Copyright (c) 2026 FORMEIA)
- `data/github_mcp_158.json`：`github/github-mcp-server`（commit `abadc771cdadacb4de16dc59dd8faf748ee82ab6`）の公式 `__toolsnaps__` に基づく正規化データ（MIT License, Copyright (c) 2025 GitHub）
- `data/github_2.4.2_*.json` は同サーバーの実リストから検索対象項目を抽出したものです。[GitHub MIT License](data/GITHUB-LICENSE.txt)
