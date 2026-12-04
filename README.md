---
type: 利用ガイド
---

# LoRA Factory

LoRA Factory は、Windows 11 向けのGUIツールです。  
手元の画像から、イラスト用途のLoRAを作成する流れを一元化します。
`Quick start`でプリセットのベースモデルを選び、画像を入れるだけで学習が自動で始まります。

| 系統 | 対象のベースモデル | Quick startのプリセット |
| --- | --- | --- |
| Illustrious（SDXL） | Illustrious-XL、NoobAI-XL（ε / v-prediction）、WAIなどの派生 | Illustrious-XL v0.1（既定）、v2.0、NoobAI-XL ε 1.1、NoobAI-XL v-pred 1.0 |
| SDXL | Animagine XL、SDXL 1.0など | Animagine XL 4.0、SDXL 1.0 base |
| Anima | Anima（CircleStone Labs） | Anima Base v1.0 |

系統はcheckpointのtensor構成から自動判定し、固定版sd-scripts（v0.11.1）の対応する学習スクリプトで学習します。
SD 1.x/2.x、SD3、FLUX.1、Chroma、Lumina Image 2.0は対象外で、選ぶと理由を表示して止まります。

AIによる確認（タグの整理、学習計画、最終候補の確認）の接続先は、CLI経由（Codex、Claude Code、
Antigravity `agy`。そのPCにinstallされているものだけ選べます）、API経由（OpenAI、Anthropic、
Google Gemini、OpenRouter、任意のOpenAI互換API）、ローカル（Ollama、LM Studio）、「なし」から選べます。
選んだ接続先で使えるModelとEffortは自動で取得して一覧から選べます。AIの提案は常にローカルの規則で
検証され、AIが使えなくても学習は続きます。

- 画像取り込み
- 検査・前処理
- WD14 タグ付け
- 学習実行
- LoRA の比較・採点・輸出

---

## 使い方（クローンからLoRA完成まで）

LoRA Factoryはビルド済みの実行ファイルを配布していません。リポジトリをクローンし、
同梱の`LoRA-Factory.cmd`でソースコードから起動します。
初回起動時に、固定版の`uv`（SHA-256を検証）、Python 3.12、依存パッケージをクローンしたフォルダー内へ
自動で導入します。PyTorch、sd-scripts、WD14、CLIPはその後の初回Setupでフォルダー内の
管理ランタイムへ導入します（初回のみインターネット接続と約15 GiBの空き容量が必要）。
設定、モデルキャッシュ、学習環境、生成物はすべてクローンしたフォルダー内に保存されるため、
フォルダーを丸ごとコピーすれば別の場所や別のPCでも同じ手順で利用できます。

### 1) 事前に用意するもの

- Windows 11 (x64)
- Git（クローンに使います。GitHubの`Code` → `Download ZIP`で取得する場合は不要）
- 学習に使えるNVIDIA GPUと最新のNVIDIAドライバー
- 画像を保存するドライブの空き容量
- Python環境と依存パッケージ用に約2 GiB、Managed Training Runtime用に約15 GiB以上の空き容量
- ベースモデル: Quick startのプリセットなら自動でダウンロードします（SDXL系は約7 GB、Animaは付属ファイル込みで約5.6 GB）。手持ちの`.safetensors`を使う場合は上表の系統のもの（AnimaはQwen3 text encoderとQwen-Image VAEも必要）
- 学習対象の画像（Characterは8枚以上、Styleは16枚以上を推奨）
- 初回起動とSetupで固定版ツール・Python・ランタイムを取得するためのインターネット接続
- ベースモデル・画像・生成物を利用する権利と各モデルのライセンス確認

Python、uv、Codex CLIの事前インストールは不要です。AIの接続先にAPIを使う場合だけ、そのサービスのAPIキーを用意します。

### 2) クローンする

書き込みできる任意のフォルダーで実行します。パスに空白や日本語を含んでいても構いません。

```powershell
git clone https://github.com/mofu1224/LoRA-Factory.git
```

### 3) 起動する

クローンしたフォルダーの`LoRA-Factory.cmd`をダブルクリックします。

初回だけ黒い画面で次の準備が進み、終わるとGUIが開いて黒い画面は閉じます（回線により数分）。

1. 固定版の`uv`を公式リリースから`tools\uv\`へ取得し、サイズとSHA-256を検証します。
2. `uv`がPython 3.12を`python\`へ、`uv.lock`どおりの依存パッケージを`.venv\`へ導入します。

2回目以降は確認だけで、すぐにGUIが開きます。起動に失敗した場合は、黒い画面に理由を表示して
キー入力を待ちます。PATH上のPythonや`uv`は使わず、ユーザーフォルダーにも何も導入しません。

| 実行方法 | 動作 |
| --- | --- |
| `LoRA-Factory.cmd`（ダブルクリック） | 必要なら準備してからGUIを起動 |
| `LoRA-Factory.cmd --setup` | 準備だけ行う |
| `LoRA-Factory.cmd --gui` | GUIを起動（失敗しても入力を待たない） |
| `LoRA-Factory.cmd --console` | GUIをこの画面で起動し、エラーを表示したままにする |
| `LoRA-Factory.cmd doctor` など | コマンドライン版`lora-factory`を実行し、終了コードを返す |

### 4) 更新する

```powershell
git pull
```

次に`LoRA-Factory.cmd`を起動したとき、変わった依存パッケージだけが自動で入れ替わります。
設定・モデル・学習環境・プロジェクトはGitの管理外なので、更新しても残ります。

アプリはSetupの`Repair`で、固定版の`git`も公式リリースから`tools\`へ取得してSHA-256を検証します。
PATH上の`git`は必要ありません。

#### AIの接続先を選ぶ（任意）

`Settings`の「AI assistant」で接続先を選び、`Save AI settings`で保存します。既定はCodex CLIです。
接続先を選ぶと、使えるModelとEffort（推論の強さ）を自動で取得して一覧に出します（`Refresh list`で再取得、一覧にないIDは直接入力も可）。

| 経路 | 接続先 | 必要なもの |
| --- | --- | --- |
| CLI | Codex / Claude Code / Antigravity（`agy`） | そのCLIのインストールとサインイン。インストールされていないCLIは選べません |
| API | OpenAI / Anthropic / Google Gemini / OpenRouter | APIキー（Anthropicのモデルは既定で`claude-sonnet-5-5`） |
| Local | Ollama / LM Studio | このPCで動くサーバーと、画像入力に対応したモデル。画像はPCの外へ出ません |
| API | その他のOpenAI互換API | API base URL、必要ならAPIキー |
| なし | なし | 不要。ローカルの規則だけでタグとTrigger Wordを決めます |

CLI経由では、1回ごとの作業フォルダーにサニタイズ済みのデータと縮小画像の複製だけを置き、読み取り専用
（Codexは`--sandbox read-only`、Claude Codeは`Read`のみ＋`--restricted`、Antigravityは`--mode plan`と`--sandbox`）
・セッション非保存で実行し、終わったらフォルダーを削除します。モデルとEffortの一覧取得は利用枠を消費しません。

APIキーは環境変数（例: `OPENAI_API_KEY`）から読むか、`Save key`でWindowsのデータ保護API（DPAPI）で
暗号化して`data\secrets\`へ保存します。平文では保存せず、別のWindowsユーザーやPCへフォルダーを
コピーしても復号できません。`Test connection`で小さな確認リクエストを1回送れます。
暗号化されていない`http://`はこのPC内のサーバー（localhost）にだけ使えます。

Runtime Codexを使う場合だけ、任意で[Codex CLI公式ドキュメント](https://learn.chatgpt.com/docs/codex/cli)に従ってCodex CLIをインストールし、PowerShellで`codex`を実行して`Sign in with ChatGPT`を選びます。Codexは必須ではなく、未導入でも他の機能は動作します。

Codex CLIは任意のフォールバックを許可できますが、Codexによるレビューや自動化を使う場合はChatGPTアカウントでログインしてください。認証情報やAPIキーをプロジェクトへコピーする必要はありません。

Runtime Codexは初期状態のCodex CLIとCodexRouter設定を自動判定します。stdout/stderrのpipe詰まりを避け、起動・無通信・総時間を個別に監視し、再試行を1つの総時間予算へ制限します。Routerまたは未知設定で起動に失敗した場合だけ、ユーザー設定を読み込まないisolated profileへ切り替えます。詳しい契約は[Codex CLI実行環境非依存タイムアウト設計](docs/codex-runtime-design.md)を参照してください。

Runtime CodexによるDatasetのCaption / Tag refinementでは、採用された全画像について、metadataを除いた最大辺2048 pxの縮小コピーを最大8枚ずつOpenAIへ送ります。Rawや元画像、元ファイル名、プロジェクトpathは送信しません。各呼び出し後に一時JPEGを削除します。Codexは画像から確認できる不足tagをpin済みWD14語彙から追加でき、無効な追加tagは個別に拒否されます。既定の`AUTO`では各batchを上限付きで再試行し、timeout・未インストール・不正な構造化応答は、検証済みの元caption/tagを保つ決定論的fallbackへ切り替えます。安全な提案は自動採用し、それ以外は元captionへ戻して承認待ちを発生させません。Trigger Wordは入力値を保持し、空欄で候補が得られない場合も安定したローカルトークンを自動生成します。明示的な`REVIEW`、意味tagを満たせない入力、画像を安全に準備できない入力だけは`AWAITING_REVIEW`または復旧可能な停止として学習前に止まります。Dataset以外のCodex reviewは既存のフォールバック方針を維持します。画像入力のCLI引数は[Codex CLI reference](https://developers.openai.com/codex/cli/reference/)の`--image`を参照してください。

### 5) 初回起動とSetup

1. `LoRA-Factory.cmd`を起動します。
2. Setup画面で各チェックの詳細を確認します。
3. 初回は「Managed Training Runtime」の`Repair`を押します。
4. ダウンロードとインストールが完了するまで待ちます。PyTorch、ONNX Runtime、固定版sd-scripts、WD14モデル、CLIP画像embeddingモデルが管理ランタイムへ導入されます。
5. NVIDIA GPUの検出とdeep probeが完了し、Runtimeが`READY`になることを確認します。

Setupでは、フォルダー内のPython 3.12、`tools\`へ導入したuvとGit、任意のCodex CLIと認証、NVIDIAドライバー/NVML/GPU、Managed Training Runtime、PyTorch、ONNX CUDA、sd-scriptsを確認します。学習中に使用するGPUは、後でGPU UUIDを選択して明示的に許可します。

### 6) Quick startで学習する（おすすめ）

Setupが`READY`になると`Quick start`画面が開きます。

1. `Base model`でプリセットを選びます。既定のIllustrious-XL v0.1で作ったLoRAは、多くのIllustrious派生モデルで使えます。各プリセットの系統・prediction・ライセンス・ダウンロード量が表示されます。
2. `What to learn`で`Character`（人物・キャラクター）か`Style`（絵柄）を選びます。
3. 画像ファイルかフォルダーを枠へドラッグ＆ドロップします（`Add folder…`/`Add images…`でも可）。フォルダーはサブフォルダーの画像も含めて取り込みます。

画像が規定枚数（Character 8枚、Style 16枚）以上あると、5秒のカウントダウン後に自動で学習が始まります。
`Cancel`で止めて設定を変えられます。自動開始は`Start automatically after images are added`で切り替えます。

開始後は、未取得のベースモデルを固定版（コミットとSHA-256を固定）でアプリフォルダー内の`models\`へ
ダウンロードし、画像フォルダー名からプロジェクト名を付け、タグ付け・学習計画・学習・評価まで自動で進めます。
ダウンロードは中断しても続きから再開し、ハッシュが一致しないファイルは使いません。
LoRA名・Trigger Word・GPUは任意で指定でき、空欄なら自動で決まります。使ったプリセットとGPUは次回の既定になります。
Hugging Faceのアクセス制限付きモデルを使う場合は、環境変数`HF_TOKEN`を設定してください。

各モデルのライセンスはモデルカードで確認してください。Anima Base v1.0は非商用ライセンスです。

### 7) 詳細設定でプロジェクトを作成する

細かく設定したい場合は`+ New project`（または`Quick start`の`Detailed project settings…`）を開き、次の項目を設定します。

1. `LoRA Name`: 完成する`.safetensors`の名前を入力して`Add Project`を押します。
2. `Preset`: 人物の同一性は`Character`、絵柄は`Style`を選びます。
3. `Trigger Word`: 任意です。入力した固有トークンはそのまま使用し、空欄でもAUTOではAIの候補または安定したローカルトークンを自動設定します。
4. `Base Model`: ベースモデルの`.safetensors`を指定します。「Detected」欄に判定した系統・prediction（ε / v-prediction / flow）・注意事項が表示されます。付属ファイルが必要な系統では、その入力欄だけが表示されます。
5. `Images / Folders`: 学習画像を複数選択するか、画像フォルダーを指定します。
6. `GPU Pool`: 使用を許可するGPU UUIDだけを選択します。選択していないGPUは使用されません。
7. `Output`: 完成したLoRAを保存する親フォルダーを指定します。

元画像は変更されません。アプリはハッシュを確認してプロジェクト内のRaw Storeへコピーし、加工は作業用コピーに対して行います。入力画像とベースモデルは、利用許諾を確認したものだけを使用してください。

### 8) Datasetを確認して学習を開始する

1. Dataset Reviewでサムネイル、元ファイル名、解像度、判定理由、タグ、最終caption、採用状態を確認します。
2. 低解像度、極端な縦横比、空画像、重複、透かし候補などを確認し、不要な画像を除外します。
3. Characterは8枚以上、Styleは16枚以上の採用画像を用意します。少ない場合は警告や停止になることがあります。
4. `Create LoRA`を押して設定を保存し、検査・前処理・タグ付け・caption生成・学習を開始します。AUTOの保留runは次回GUI起動時にも安全に再開します。

学習中はstage、epoch/step、loss、使用GPU、checkpoint、sample progressを確認できます。停止したい場合は`Cancel`を使ってください。完成済みartifactとresume stateを残して安全に停止し、`Recent Projects`から再開できます。学習中はアプリを終了せず、ディスクの空き容量も確保してください。

### 9) 完成したLoRAを確認する

Completion画面で推奨weight、preview、comparison、alternatives、出力先を確認します。完成フォルダーには通常、次のファイルが含まれます。

```text
<LoRAName>.safetensors
alternatives/
preview.png
comparison.png
README.txt
training_info.json
evaluation.json
resolved_config.yaml
reproducibility_manifest.json
```

SettingsでAUTOMATIC1111、Forge、ComfyUIのrootまたはLoRAフォルダーを登録すると、完成したLoRAをコピーできます。同名ファイルは上書きせず、コピー後にハッシュを確認します。

### 10) よくある問題

- `LoRA-Factory.cmd`の初回準備が失敗する: インターネット接続と空き容量を確認して、もう一度起動します。取得済みの分は再利用されます。社内プロキシなどでGitHubやPyPIへ接続できない環境では準備できません。
- GUIが開かずにすぐ終わる: コマンドプロンプトで`LoRA-Factory.cmd --console`を実行すると、エラーの内容がそのまま表示されます。

- Setupの`uv`または`Git`が赤い: Setupの`Repair`を実行し、初回の固定版ツール取得に必要なインターネット接続を確認します。取得後はアプリフォルダー内の`tools\`から使用され、PATH上のインストールは不要です。
- Codexが赤い: 任意機能です。利用する場合は`codex login status`を実行し、未ログインなら`codex`から`Sign in with ChatGPT`を実行します。AUTOではDatasetのtimeout・不正応答を元tagへ戻して自動継続します。明示的REVIEWまたは意味tagを満たせない入力はDataset Reviewで確認してください。Dataset以外のCodex reviewは、フォールバック許可時に決定論的reviewへ移行できます。
- Managed Training Runtimeが`NOT READY`: Setupの`Repair`を再実行し、約15 GiB以上の空き容量とインターネット接続を確認します。
- アプリフォルダーを移動・改名した: `LoRA-Factory.cmd`がアプリの`.venv\`を自動で作り直します。そのうえで、管理ランタイムの絶対パスが変わるため、Setupで`Managed Training Runtime`の`Repair`を実行します。ダウンロード済みのsd-scriptsとモデルは再利用され、Python環境だけが現在の場所に合わせて再構築されます。
- GPUが見つからない: NVIDIAドライバーを更新し、`nvidia-smi`が成功することを確認してからアプリを再起動します。
- `Application Services`やDLLエラー: まずWindowsを再起動します。解消しない場合は、`.venv\`フォルダーを削除してから`LoRA-Factory.cmd`を起動し、依存パッケージを入れ直します。
- ベースモデルが拒否される: 「Detected」欄または`lora-factory inspect-model`で系統を確認します。対象はSDXL（Illustrious系を含む）とAnimaだけで、SD 1.x/2.x・SD3・FLUX.1・Chroma・Lumina・未知の構成は対象外です。付属ファイルの不足とモデルのライセンスも確認してください。
- プリセットのダウンロードが失敗する: インターネット接続と`models\`のあるドライブの空き容量を確認し、もう一度開始すると続きから再開します。ハッシュ不一致のファイルは自動で削除され、次回最初から取得し直します。
- AIの接続先が赤い: Settingsの「AI assistant」でモデルIDとAPIキー（または環境変数）を確認し、`Test connection`を押します。使えない間もローカルの規則で学習は続きます。
- VRAMが足りない: Animaは空きVRAMに応じてtransformer blockのCPU退避（block swap）を自動で使います。それでも足りない場合は開始前に必要量を表示して停止します。
- ディスク不足: Managed Training Runtimeとプロジェクト出力先を別ドライブへ移すか、十分な空き容量を確保します。

詳しい画面仕様、Datasetルール、cancel/resume、診断方法は[日本語ユーザーガイド](./docs/user-guide-ja.md)を参照してください。

### 11) 開発者

テストやlintの道具も入れる場合は、PATH上の`uv`で開発用の依存を含めて同期します。

```powershell
.\scripts\bootstrap.ps1
uv run --frozen lora-factory-gui
```

詳しくは[開発者ガイド](./docs/developer-guide.md)を参照してください。

---

## 設計の前提

- `dataset/raw/` は原則変更しない（破壊しない）
- 画像は検証付きコピーで管理し、派生データとして保存
- AIによるDataset refinementでは、採用画像のmetadataを除いた縮小コピーだけを選んだ接続先へ送る（Ollama・LM StudioではPCの外へ出ない）
- APIキーは設定ファイルやプロジェクトへ平文で保存しない
- 監査ログや診断情報は最小化し、外部に秘匿情報が残らないよう制御

---

## ポータブル構成

クローンしたフォルダーがそのままアプリフォルダーです。初回起動後に生成されるものは、いずれも
このフォルダー直下に作られ（Gitの管理外）、PC本体のユーザー領域（`%LOCALAPPDATA%`など）は使いません。

```text
LoRA-Factory/           クローンしたフォルダー
├─ LoRA-Factory.cmd     起動用スクリプト（ダブルクリック）
├─ src/ ほか            ソースコード（Gitで管理）
├─ .venv/               アプリのPython環境（初回起動時）
├─ python/              uvが管理するPython 3.12本体（初回起動時）
├─ tools/               固定版 uv（初回起動時）/ git（Setup）
├─ data/                settings.json、codex-scratch、secrets（暗号化APIキー）
├─ models/              Quick startでダウンロードしたベースモデル
├─ runtime/             Managed Training Runtime（PyTorch/sd-scripts/WD14/CLIP、初回Setup）
├─ cache/               uv/Hugging Face/PyTorch のキャッシュ
└─ Project/             作成したLoRAプロジェクト
```

フォルダーを丸ごとコピーすれば、別の場所や別のPCでも設定と学習環境を保ったまま利用できます。
同じ絶対パス以外へ移動した場合は、`LoRA-Factory.cmd`が`.venv\`を、Setupの`Repair`が学習用の
Python環境を、それぞれ現在の場所に合わせて再構築します（ダウンロード済みのsd-scriptsとモデルは再利用）。

初回に通信が必要なのは次の4つです。いずれも検証済みの固定版を取得します。

1. 初回起動時の`uv`（`tools\uv\`へ、SHA-256検証つき）、Python 3.12と`uv.lock`どおりの依存パッケージ
2. 初回Setupの`git`（`tools\`へ、SHA-256検証つき）
3. 初回SetupのManaged Training Runtime（約15 GiBを`runtime\`へ）
4. Quick startで初めて選んだベースモデルのプリセット（`models\`へ、SHA-256検証つき）

これとは別に、AIの接続先にクラウドのAPIを選んだ場合は、学習のたびにそのAPIへ通信します。

固定版のバージョンとハッシュは`src/lora_factory/runtime/toolchain.py`（`scripts/launch.ps1`も同じ値）と
`backend-manifest.json`で管理しています。

---

## 主なチェックコマンド

```powershell
.\LoRA-Factory.cmd doctor
.\LoRA-Factory.cmd fake-e2e
.\LoRA-Factory.cmd inspect-model "D:\Models\base.safetensors"
```

---

## 参考情報

- [docs/user-guide-ja.md](./docs/user-guide-ja.md)
- [docs/developer-guide.md](./docs/developer-guide.md)
- [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)

## ライセンス

本体は [MIT License](./LICENSE) です。

PySide6/Qt、CPython、各Pythonパッケージ、CUDA、モデル、ユーザーが選択するベースモデルは
それぞれの条件に従います。これらは本リポジトリに含めず、利用者のPCへ各配布元から取得します。
