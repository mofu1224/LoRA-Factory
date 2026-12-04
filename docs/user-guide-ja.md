# LoRA Factory 日本語ユーザーガイド

## 1. 起動

リポジトリをcloneし、フォルダー直下の`LoRA-Factory.cmd`をダブルクリックします。ビルド済みの実行ファイルは配布していません。初回だけ、pin留めした固定版の`uv`をフォルダー内`tools\uv\`へ取得してSHA-256を検証し、`uv`がPython 3.12を`python\`へ、`uv.lock`どおりの依存パッケージを`.venv\`へ導入してからGUIを開きます。2回目以降は確認だけですぐに開き、`git pull`後は変わった依存だけを入れ替えます。PATH上のPythonや`uv`は不要です。Setupの`Repair`では固定版の`git`も`tools\`へ取得します。設定、モデルキャッシュ、学習環境、生成物はすべてクローンしたフォルダー内に保存されます。

AIによる確認は任意機能です。接続先はSettingsの「AI assistant」で、CLI経由（Codex〈既定〉、Claude Code、Antigravity `agy`。そのPCにinstallされているものだけ）、API経由（OpenAI、Anthropic、Google Gemini、OpenRouter、任意のOpenAI互換API）、ローカル（Ollama、LM Studio）、なしから選び、ModelとEffortも一覧から選べます（[10. AIの接続先](#10-aiの接続先)）。Codex CLIを使う場合だけ[Codex CLI公式ドキュメント](https://learn.chatgpt.com/docs/codex/cli)に従ってCLIをinstallし、PowerShellで`codex`を実行して`Sign in with ChatGPT`を選びます。未設定でも他の機能は動作します。

黒いconsole windowは準備が終わると閉じ、GUIの起動中は常駐しません。起動に失敗した場合は理由を表示してキー入力を待ちます。errorの詳細を確認したい場合は、コマンドプロンプトで`LoRA-Factory.cmd --console`を実行します。準備だけ行う場合は`LoRA-Factory.cmd --setup`、コマンドライン版は`LoRA-Factory.cmd doctor`のように引数を付けて実行します（引数付きでは入力を待たずに終了コードを返します）。

画面上部に作業の順番（Setup → Quick start → Project → Dataset → Training → Result）とSettings、テーマ切替ボタンが並びます。Setupが`READY`なら、起動時は`Quick start`画面が開きます（再開できるprojectがある場合はProject画面）。テーマ切替はクリックまたはEnter／Spaceで操作でき、選んだライト／ダークは`data\settings.json`に保存されて次回起動時も使われます。保存に失敗した場合は元のテーマへ戻して通知します。左側のProjects欄では、All／Running／Done／Resumeで一覧を絞り込めます。起動直後のSetup確認とGPU検出はbackgroundで行うため、ウィンドウはすぐに表示されます。

## 2. Setup

Setup画面でPython 3.12、アプリが`tools\`へ導入するuvとGit、任意のCodex CLIの認証、NVIDIA driver/NVML/GPU、managed training runtime、PyTorch、ONNX CUDA、sd-scripts、任意の出力先を確認します。Real Backendを初めて使う場合は「Managed Training Runtime」の`Repair`を押してください。runtimeのinstallと選択可能GPU上のdeep probeはbackgroundで実行され、GUIは固まりません。runtimeにはPyTorch、ONNX Runtime、pin済みsd-scripts、WD14 modelが入り、15 GiB以上の空き容量を見込んでください。managed runtimeはアプリフォルダー内`runtime\`に導入されます。

Runtime Codexは、認証済みCodex CLIの既定モデルを使用します。特定モデルを固定しないため、アカウントで利用可能なCodex CLI設定に追従します。

初期CLIとCodexRouterは自動判定されます。呼び出しごとに起動・無通信・総時間を制限し、Routerの起動失敗時だけisolated profileへ切り替えます。設定済みMCPとoptional toolは無効化され、画像付き呼び出しでも同じ安全境界を維持します。設計の詳細は[Codex CLI実行環境非依存タイムアウト設計](codex-runtime-design.md)を参照してください。

Setupが未完了でもFake Backendによる動作確認はできます。Fakeは学習用途の代替modelではなく、workflowの再現試験用です。managed runtimeにはCLIP画像embedding modelも含まれ、WD14と合わせて大きなbatchでGPUメモリが足りない場合は自動的にbatchを半減して再試行します。

## 3. Quick start

ベースモデルのプリセットを選んで画像を入れるだけで、学習まで自動で進めます。

| 区分 | プリセット | 系統 / prediction | ライセンス |
| --- | --- | --- | --- |
| Illustrious（SDXL） | Illustrious-XL v0.1（既定・推奨） | SDXL / ε | Fair AI Public License 1.0-SD |
| Illustrious（SDXL） | Illustrious-XL v2.0 | SDXL / ε | CreativeML Open RAIL-M |
| Illustrious（SDXL） | NoobAI-XL ε 1.1 | SDXL / ε | Fair AI Public License 1.0-SD |
| Illustrious（SDXL） | NoobAI-XL v-pred 1.0 | SDXL / v-prediction | Fair AI Public License 1.0-SD |
| SDXL | Animagine XL 4.0 | SDXL / ε | CreativeML Open RAIL++-M |
| SDXL | SDXL 1.0 base | SDXL / ε | CreativeML Open RAIL++-M |
| Anima | Anima Base v1.0（Qwen3 encoderとQwen-Image VAEも取得） | Anima / flow | CircleStone Labs Non-Commercial License |

既定をIllustrious-XL v0.1にしているのは、このbaseで学習したLoRAがWAIやNoobAIなど多くのIllustrious派生modelで使えるためです。Animaはmodel cardがLoRA学習にBase版を推奨しているため、Base v1.0を使います。

1. `Base model`でプリセットを選びます。系統・prediction・未取得分のダウンロード量・ライセンス・model cardへのlinkが表示されます。
2. `What to learn`で`Character`か`Style`を選びます。
3. 画像fileまたはfolderを枠へdrag & dropします（`Add folder…`／`Add images…`でも可）。folderはサブフォルダー（`10_name`形式など）の画像も含めて取り込みます。

画像がCharacterで8枚、Styleで16枚以上あると、5秒のcountdown後に自動で開始します。`Cancel`で止めて設定を変えられ、`Start automatically after images are added`を外すと`Start training`を押したときだけ開始します。枚数が足りない場合は開始せず、必要枚数を表示します。

開始すると次を自動で行います。

- 未取得のプリセットを、Hugging Faceのcommit・file size・SHA-256を固定した状態でアプリフォルダー内`models\`へdownloadします。中断しても`.part`から続きを取得し、hashが合わないfileは削除して使いません。開始前に空き容量も確認します。
- 画像folder名からproject名を決めます（同名があれば`_2`などを付け、Windowsで使えない名前なら`LoRA`にします）。学習が完了すると画像の一覧は空に戻り、次にdropした画像は新しいLoRAになります。出力先はそのprojectの`output-model`です。
- Trigger Word・caption・学習計画・評価・最終候補の選択を自動で行います（`AUTO`のrefinement）。

LoRA名、Trigger Word、GPU、Quality modeは任意で指定できます。GPUは前回Quick startで使ったものが既定になり、初回は空きVRAMが最も多いGPUです。アクセス制限付きのmodelを取得する場合は環境変数`HF_TOKEN`を設定します。

## 4. New Project（詳細設定）

`+ New project`またはQuick startの`Detailed project settings…`でProject Editorを開き、以下を指定します。

1. LoRA Name: 最終safetensorsの名前。Windowsで使えない記号は入力できません。名前を入力して`Add Project`を押すと、`Project\<名前>\`へ`input-Image`、`output-model`、`base-model`を含む必要なdirectory、`project.yaml`、dataset manifest、SQLiteを作成します。この時点では学習は始まりません。
2. Preset: 人物・characterの同一性を学ぶ場合はCharacter、絵柄を学ぶ場合はStyle。
3. Caption / Tag refinement: 安全なCodex提案を自動適用する`AUTO`か、学習前に全画像の差分を確認する`REVIEW`かを選びます。Runtime Codex refinementを実行すると、採用された全画像のmetadataを除いた最大辺2048 pxの縮小コピーが、最大8枚ずつ選んだAIの接続先へ送られます（Codex CLIならOpenAI。Ollama・LM StudioではPCの外へ出ません）。Rawや元画像、元ファイル名、プロジェクトpathは送られず、一時JPEGは各呼び出し後に削除されます。AUTOでは各batchを上限付きで再試行し、timeout・未インストール・不正な構造化応答を検証済みの元caption/tagへ戻して自動継続します。安全な提案だけを採用し、他は元captionへ戻します。明示的REVIEW、意味tagを満たせない入力、画像を安全に準備できない入力だけがTraining前に確認待ちまたは復旧可能な停止になります。Dataset以外のCodex reviewは既存のフォールバック方針を維持します。画像入力の`--image`は[Codex CLI reference](https://developers.openai.com/codex/cli/reference/)を参照してください。
4. Trigger Word: 任意です。入力した値はユーザー指定として保持し、空欄ならRuntime Codexの検証済み候補を先頭から採用します。候補が得られないAUTOでは安定したローカルトークンを自動生成するため、手入力待ちになりません。`1girl`など一般的なDanbooru tagと衝突する値は使用できません。確定値は全captionの先頭、sampling、metadata、成果物へ同じ値で反映されます。
5. Base Model: 学習の土台にする`.safetensors`。headerだけを読み、tensor構成からモデル系統を自動判定します（hash計算は学習直前のpreflightで1回だけ行い、同じfileは再計算しません）。対応する系統と主なモデルは次のとおりです。
   - SDXL: Illustrious-XLとその派生（NoobAI-XL ε・v-prediction、WAIなど）、Animagine XL、SDXL 1.0
   - Anima: Anima Base / Aesthetic / Turbo（LoRA学習にはBaseを推奨）

   SD 1.x/2.x、SD3、FLUX.1、Chroma、Lumina Image 2.0は対象外です。選ぶと「Detected」欄に系統名と対象外である理由を表示し、学習を始めません。NoobAI-XL v-predなどのv-prediction modelは、`v_pred` tensorやmetadataから判定し、`--v_parameterization --zero_terminal_snr`で学習します。判定できない場合は「Prediction」で明示できます。AnimaはQwen3 text encoderとQwen-Image VAEを別fileで指定します。必要な付属fileが欠けているとCreate LoRAの前に表示されます。「Model family」は通常Autoのままにします。手動指定はtensor構成と一致する場合だけ受け付けます。
6. Images / Folders: fileを複数選択するかfolderを選択。日本語、空白、Unicodeの名前を扱えます。
7. GPU Pool: 使用を許可するGPU UUIDだけをcheck。選択していないGPUは使いません。
8. Output: 完成folderの親directory。

`Project`はクローンしたフォルダー直下にあります。`Add Project`は同名projectに対して安全に再実行でき、既存fileを上書きしません。残りの項目を入力して`Create LoRA`を押すと、そのprojectへ設定を保存して学習を開始します。

元画像は変更されません。LoRA Factoryはhashを確認してproject内のimmutable Raw Storeへcopyし、その後の加工はworking copyにだけ行います。

## 5. CharacterとStyle

Characterは`trigger + stable class token + 画像ごとの可変tag`を基本にします。服装、表情、pose、背景などを全画像共通のidentity属性として固定しません。`1girl`等のclass tokenは無条件削除しません。

Styleは人物名・作品名・style名そのものをcaptionから除き、subject、構図、背景、lighting等のsemantic contentを残します。同じcharacterや同じ構図に偏りすぎる場合はquality gateが警告または停止します。

defaultではcrop、upscale、flip、color augmentation、random cropはoffです。aspect ratio bucketはon、bucket upscaleはoffです。

## 6. Dataset Review

Review画面ではthumbnail、元file名、解像度、判定理由、raw tags、final caption、採用状態を確認します。低解像度、極端なaspect、blank、重複、watermark候補等には理由が表示されます。

1枚に複数の意味がある場合は、`Accepted, Warning, Duplicate, Validation`のようにカテゴリを重ねて表示します。カテゴリfilterも重複して数えるため、WarningやDuplicateをValidationへ割り当てた場合でも見落としません。Validation割当はseed固定のTraining Plannerと同じsplitをDataset Review時点で計算し、後段で一致を再検証します。

明示的REVIEW、またはAUTOで元captionへ戻しても意味tagを満たせないrunは、Training前に正常な`AWAITING_REVIEW`となります。元tag、検証済みの追加・削除tag、提案tag、triggerなしcaption下書き、提案caption、理由、confidenceを全採用画像について確認し、画像ごとに採用・却下・編集するか、一括採用します。未知tag、禁止tag、重複、上限超過、Trigger Word・class token・semantic coverageを満たさないcaptionは保存前に行単位で表示され、修正するまでContinueできません。「Approve and continue training」は検証済みの判断だけをatomic保存し、同じrunを再開します。アプリを閉じても確認状態は失われません。上流データが変わった場合は古い承認を拒否します。

Trigger Wordを入力した場合は常にその値を使います。空欄＋AUTOでは検証済みCodex候補の先頭を採用し、候補がない場合も決定論的ローカルトークンで停止せず進みます。REVIEWでは全画像差分の承認を待ち、Codexが選んだTrigger Wordも編集できます。AUTOの保留runはGUI再起動時に同じrunを自動再開します。

各行には、最終training resolutionと「upscaleしない」規則から求めた具体的なbucketも表示します。短辺が64 px未満へ丸められる極端なaspect比は`Unavailable (<64 px)`となり、例外でrun全体を止めません。

Include/Excludeとcaption修正は次のrun snapshotへ保存されます。自動Rejectを手動Includeした画像は、元の判定理由を失わず`Accepted + Warning`として再評価され、tagging、caption、quality gate、Dataset TOMLの採用枚数を同じ値に保ちます。ただしdecode不能・animated imageなど、安全にworking imageを作れない入力はIncludeしてもtrainingへ戻せません。

Characterは最低8枚、Styleは最低16枚のaccepted画像が必要です。少数datasetは警告付きで進められる場合があります。validation splitは十分な枚数があるときだけ有効になります。

## 7. Training、cancel、resume

Start後はstage、epoch/step、loss、GPU、checkpoint、sample progressを表示します。学習用画像はworking copyへのhard linkで用意し（作れないdriveではcopy）、latentとtext encoder出力はdiskへcacheするため、RAM使用量を抑えつつ再開時も再計算を省きます。SDXLの比較画像はcheckpointごとに1回だけbase modelを読み込み、weight・seed・promptの全組み合わせをまとめて生成します。Cancelは現在の処理へ安全に通知し、完成済みartifactとresume stateを残します。Recent Projectsから中断projectを選びResumeできます。

外部processを強制終了した場合も、次回起動時にRUNNING stateをrecoverableとして扱います。optimizer stateがないweight-only restartは同じresumeではなく別attemptです。disk不足で停止した場合は空き容量を確保してから同じprojectをResumeすると、保存済みstateとattempt履歴を保持したまま再開します。

## 8. Completion

Completion画面には推奨model、weight、preview、comparison、alternatives、出力pathが表示されます。最終folderには次が含まれます。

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

SettingsへA1111、Forge、ComfyUIのrootまたはLoRA folderを登録するとCopyできます。同名fileは上書きせずversioned nameを使い、copy後hashを確認します。

## 9. 困ったとき

- Setupが赤い: `LoRA-Factory.cmd --console`で起動し、表示された具体的なcheckを確認します。
- `LoRA-Factory.cmd`の初回準備が失敗する: インターネット接続と空き容量を確認して、もう一度起動します。取得済みの分は再利用されます。
- modelが拒否される: Project Editorの「Detected」欄で判定結果を確認します。対象はSDXL（Illustrious系を含む）とAnimaだけで、他の系統と未知の構成は対象外です。CLIでは`LoRA-Factory.cmd inspect-model <path>`で系統・prediction・警告を診断できます。
- VRAMが足りない: Animaでは空きVRAMに応じてtransformer blockのCPU退避（`--blocks_to_swap`）を自動で使います。空き約6 GiB未満だと開始前に停止します。
- プリセットのダウンロードが止まった・失敗した: 通信が途中で切れた場合も`.part`を残すため、もう一度開始すると続きから取得します。hashが合わない場合はfileを削除して最初から取得し直します。空き容量不足は開始前に必要量を表示します。HTTP 401/403はアクセス制限付きmodelなので`HF_TOKEN`を設定します。
- AIの接続先がHTTP 429（利用制限）や5xxを返す: 1秒、2秒と待ってから再試行します。404（モデルIDの誤りなど）は再試行せず、サービスの説明文をSettingsとwarningに表示します（APIキーらしい文字列は伏せます）。
- GPUが見つからない: NVIDIA driverと`nvidia-smi`を確認し、再起動後にSetupを再実行します。
- runtimeがNOT READY: Setupの「Managed Training Runtime」で`Repair`を押し、PyTorch/ONNX/sd-scripts各行の具体的な結果を確認します。同等の診断は`LoRA-Factory.cmd doctor --deep --strict`です。
- disk不足: project outputとmanaged runtimeを合わせ、十分な空き容量があるdriveを選びます。
- AIの接続先が利用できない（Codex未ログイン、APIキー未設定、ローカルサーバー停止など）: AUTOのDataset画像refinementはtimeout・不正応答を元tagへ戻し、warningとauditを残して自動継続します。REVIEWまたは意味tagを満たせない入力は`AWAITING_REVIEW`で確認してください。Dataset以外のreviewはfallback許可時に決定論的reviewへ移ります。認証fileやAPI keyをprojectへcopyしません。
- Codex候補が3件未満: AUTOでは候補がなくても安定したローカルトークンを自動生成して進みます。REVIEWでは正常な`AWAITING_REVIEW`で停止してTrigger Wordの手入力を求めます。入力を検証・保存した後、同じrunをResumeします。

障害解析用CLIの詳細は[developer guide](developer-guide.md)にあります。

## 10. AIの接続先

AIはdatasetのtag整理、Trigger Word候補、学習計画、学習失敗時の復旧案、最終候補の確認に使います。どの提案もローカルの規則で再検証してから採用し、AIが使えないときは決定論的な規則で学習を続けます。

Settingsの「AI assistant」でProviderを選びます。同じサービスでも、サインイン済みのCLI経由とAPIキー経由のどちらでも使えます。

| 経路 | Provider | 送信先 | 必要なもの |
| --- | --- | --- | --- |
| CLI | Codex（既定） | OpenAI（ChatGPTアカウント） | Codex CLIのinstallと`codex login` |
| CLI | Claude Code | Anthropic（Claudeアカウント） | Claude Codeのinstallとsign-in（一度`claude`を起動） |
| CLI | Antigravity（`agy`） | Google（Antigravityアカウント） | Antigravity CLIのinstallとsign-in（一度`agy`を起動） |
| API | OpenAI（GPT / Codex models） | OpenAI | `OPENAI_API_KEY`または保存したkey |
| API | Anthropic（Claude） | Anthropic | `ANTHROPIC_API_KEY`または保存したkey |
| API | Google Gemini（Antigravityのmodel） | Google | `GEMINI_API_KEY`または保存したkey |
| API | OpenRouter | OpenRouter | `OPENROUTER_API_KEY`または保存したkey |
| Local | Ollama / LM Studio | このPC | 画像入力に対応したmodel。keyは不要 |
| API | Other OpenAI-compatible | 指定したserver | API base URL、必要ならkey |
| なし | None | なし | ローカルの規則だけを使います |

### CLIの検出

CLIはそのPCにinstallされている場合だけ選べます。見つからないCLIは「— not installed」と表示されて選べません（PATH上の`.exe`を探します）。PATHにない場所へinstallした場合は、CLIを選んで`CLI path`に`.exe`の場所を入力します。`.cmd`などのscript経由の起動は安全のため使いません。

### Modelと Effort

Providerを選ぶと、そのProviderで使えるModelとEffort（推論の強さ）を自動で取得し、一覧から選べます。`Refresh list`で取り直せます。一覧にないmodel IDは欄へ直接入力できます。`Default`はそのCLIやserviceの既定値を使います。

| Provider | Modelの取得元 | Effortの取得元 |
| --- | --- | --- |
| Codex CLI | `codex debug models`（画像入力に対応した表示対象model） | modelごとの対応段階（例: low〜max） |
| Claude Code | `claude --help`の別名（opus、sonnet、haikuなど） | `claude --help`の`--effort`の選択肢 |
| Antigravity | `agy models` | `agy --help`の`--effort`の選択肢 |
| OpenAI互換API | `GET <API base URL>/models` | low / medium / high（`reasoning_effort`として送信） |
| Anthropic API | `GET /v1/models` | なし（回答形式を固定する呼び出しと併用できないため） |

一覧の取得ではmodelに処理をさせないため、利用枠は消費しません（API keyが必要なProviderは、keyを保存するか環境変数を設定してから取得します）。

### CLI経由の動き

- Codexは`--sandbox read-only`、保存しないsessionで実行し、選んだModelを`--model`、Effortを`model_reasoning_effort`として渡します。
- Claude Codeは`-p`の非対話モードで、回答の形をJSON Schemaで固定し（`--json-schema`）、独自のsystem prompt、`--safe-mode`（CLAUDE.md・skill・plugin・MCPを読み込まない）、session非保存で実行します。画像がない呼び出しではtoolを使わせず、画像がある場合は`Read`だけを許可し、`--restricted`で1回ごとの作業folderの中に限定します。依頼内容は標準入力で渡します。
- Antigravityは`-p`、`--json-schema`、`--mode plan`、`--sandbox`で実行し、1回ごとの作業folderに置いた依頼file（`request.md`）と画像を読ませます。
- 作業folderにはサニタイズ済みのデータと縮小画像の複製だけを置き、呼び出しが終わると削除します。CLIへ渡す環境変数はOSのpath類と、そのCLIのsign-inに必要なもの（proxy設定を含む）だけです。

### 共通

`Save AI settings`で保存します。

- Model・API base URL・Key variableは空欄なら各Providerの既定値を使います（欄の薄い文字が既定値です）。
- `Save key`はAPIキーをWindowsのデータ保護API（DPAPI）で現在のWindowsユーザー用に暗号化し、`data\secrets\`へ保存します。環境変数があればそちらを優先します。keyは設定file、project、log、auditに書きません。
- `Send resized image copies`を外すと画像を送りません。この場合、画像を使うtag整理はローカルの規則で行います。
- 暗号化されていない`http://`は`localhost`などこのPC内のserverにだけ使えます。URLにユーザー名やパスワードは含められません。
- `Test connection`は小さな確認requestを1回送り、応答時間か失敗理由を表示します。
- Codex CLI以外を選ぶと、SetupのCodex関連checkの代わりに「AI Assistant」checkを表示します（modelは呼ばず、CLIのinstallや設定・keyの有無だけを確認します）。

OpenAI互換APIでは構造化出力（JSON Schema）を使い、serverが対応していない場合はprompt内のschemaだけで1回再試行します。AnthropicではJSON Schemaを入力とするtool呼び出しで回答を受け取ります。
