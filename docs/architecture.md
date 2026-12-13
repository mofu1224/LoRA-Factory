# LoRA Factory architecture

## Boundaries

依存方向は`gui -> application -> core/domain`です。GUI widgetはdatabase、trainer command、raw imageを直接操作せず、Application Serviceだけを呼びます。ApplicationControllerは同期headless APIとして定義され、Qtはworker threadから呼び出してimmutableなevent payloadをmain threadへ返します。

主要境界は次の通りです。

- `gui/`: setup、project editor、dataset review、progress、completion、settings。重処理をしない。
- `application/`: project単位のworkflow orchestration、backend選択、event変換。
- `core/`: stage state machine、fingerprint、cancellation、resume。
- `project/`, `dataset/`, `caption/`: immutable importと派生dataset構築。
- `gpu/`, `runtime/`: UUID-first schedulingと分離backend runtime。
- `training/`, `sampling/`, `evaluation/`:同じprotocolを実装するReal/Fake adapters。
- `codex/`: sanitized structured reviewだけを行うread-only gateway。
- `packaging/`: final、alternatives、preview、comparison、manifestと安全なdestination copy。
- `storage/`: project-local SQLite/Alembic stateとaudit event。

## Durable project model

各projectは独立したdirectoryとSQLite databaseを持ちます。代表的なlayoutは次です。

```text
project.yaml
state.sqlite3
dataset/
  raw/          immutable content-hash copies
  working/      normalized PNGs
  captions/     derived captions
  training/     accepted training copies and captions
validation/
configs/        generated sd-scripts TOML
runs/<run-id>/
  logs/
  checkpoints/
  samples/
  evaluation/
  codex/
completion.json
```

`dataset/raw/`のfile名はcontent identityに基づき、元のpath/file名はmanifestへ記録します。source/rawにはcaption、crop、resize、rename、delete、hardlinkを行いません。Pipeline前後のhash mismatchは失敗です。

## Pipeline and recovery

順序はimport、normalize、analyze、deduplicate、tag、triggerなしcaption draft、Codex refinement、必要時の`AWAITING_REVIEW`、caption確定、dataset review、plan、Codex pretrain review、preflight、train、three-pass sampling、evaluation、Codex final review、select、package、readyです。

各stageはversion、input fingerprint、backend version、status、outputを永続化します。同じfingerprintで完成済みのstageは再利用でき、RUNNINGのまま終了したprocessは起動時にrecoverable stateへ戻します。cancelはcooperative tokenから外部processのterminate/killへ伝播し、resume可能なoptimizer stateとcheckpointを保持します。

学習attemptはdirectoryを分離し、model/dataset/plan/seed/backend/runtime fingerprintが一致するoptimizer stateだけをresumeします。OOM/NaNは最大3 attemptの決定論的ladder、disk fullは外部で容量を確保した後に同じrunをResumeできるrecoverable stateとして永続化します。

## GPU isolation

public identityはNVIDIA GPU UUIDです。実行直前に最新の`nvidia-smi` snapshotからUUIDをphysical indexへ解決し、選択pool外のdeviceは拒否します。子processは割り当てた1台だけを`CUDA_VISIBLE_DEVICES`で可視化し、その中のlogical `cuda:0`を使います。indexの並び替えを永続IDとして扱いません。

WD14 tagging、reference/generated CLIP embeddingは選択poolへ決定論的にshardし、独立leaseで並列実行して元の入力順へmergeします。sampling passはpool内でrotationし、標準training jobは1 GPUだけをleaseします。各leaseはSQLite heartbeatを持ち、crash後はstale leaseを回収します。並列GPU inventory更新はatomic upsertで競合を避けます。

WD14 helperはOOM時にbatchを半減し、成功batch sizeをGPU UUIDとmodel revisionごとにcacheします。CLIP helperも失敗batchのCUDA tensorとtraceback参照を解放してから半減再試行します。どちらもselected UUIDを再解決したchildのlogical `cuda:0`以外を使用しません。

## Base-model families and presets

系統ごとの違いは`model/families.py`の`FAMILY_SPECS`だけが持ちます。tensor判定（`detect`）、予測方式、学習スクリプトと追加引数、付属ファイル、解像度・batch・VRAMの見積もり、samplingの引数形式（`gen_img`／`minimal_inference`）を宣言し、inspector、planner、batch probe、command builder、sampler、GUIはspecを読むだけで、系統名で分岐しません。registryはimport時に`family_spec_problems()`で整合性を検証します。

Quick startのプリセットはコードではなく`resources/models/base_models.yaml`のデータです。`model/catalog.py`が読み込み時にpydanticで形式（40桁commit、SHA-256、相対`.safetensors` path）を検証し、さらにregistryと照合して、系統が対応しない予測方式、不足・余分な付属ファイル、未定義groupを拒否します。追加手順は`developer-guide.md`の「対応モデルの追加」を参照してください。

## Dataset review and planning

Review itemはAccepted、Warning、Rejected、Duplicate、Validationを重複可能なcategoryとして保持します。include/excludeとcaption overrideは次のimmutable run snapshotにだけ取り込まれます。手動includeされた品質Rejectは理由を失わずWarningへ格上げし、tag、caption、quality gate、TOML、manifestで同じaccepted集合を使います。

表示bucketは文字列placeholderではなく、pin済みsd-scripts v0.11.1のno-upscale `BucketManager.select_bucket`と同じ64px step計算です。Dataset Reviewで最終Planningと同じresolutionを先行解決し、Planningでparityを再検証します。極端なaspectで有効な短辺bucketが作れない画像は例外にせず`Unavailable (<64 px)`としてReviewへ残します。

## Managed runtime

FactoryのPython 3.12環境と、PyTorch/ONNX/sd-scripts/WD14/CLIPを含む大容量runtimeを分離します。`backend-manifest.json`にrelease、full commit、model revision、artifact size/hash、wheel profile、`runtime-lock.txt`のSHA-256をpinします。Torch/torchvisionはofficial cu130 indexからexact versionを導入し、残る57 packagesはhash検証済みexact lockを`--no-deps`で導入します。sd-scriptsはpinned checkoutを`--no-deps --editable`で登録し、upstream `requirements.txt`による再解決やsource改変を行いません。

Runtime Doctorは選択GPUだけを可視化したchild processで次を確認します。

- PyTorch version/CUDA runtimeと`sm_120` architecture
- CUDA tensor operationとbf16 operation
- ONNX Runtime CUDA Providerとdevice transfer
- pinned `sdxl_train_network` import

Training Plannerはdataset/GPUから暫定planを作った後、学習開始前にbatch probeを実行します。Real providerは計画されたGPU UUIDを直前にphysical indexへ再解決し、その1台だけを見せたmanaged Pythonで`torch.cuda.mem_get_info()`と最大32 MiBの実CUDA allocationを行います。候補batchを大きい順に判定し、保守的な学習VRAM予約と1 GiB safety marginを満たす最初の値で最終plan、effective batch、step数を再計算します。Fake providerも同じ予約式と降順選択を決定論的に実行します。probeはcheckpoint、optimizer state、学習datasetを作らず、結果・attempt・GPU lease・log pathだけをstage stateとreproducibility manifestへ残します。

## Runtime Codex boundary

実行環境の判定、Routerからisolated profileへの切替、stdout pipe詰まり対策、起動/無通信/総時間timeoutの状態機械は[Codex CLI実行環境非依存タイムアウト設計](codex-runtime-design.md)で定義します。全試行の時間予算を共有し、設定されたMCPとoptional toolを呼び出し単位で無効化します。

Runtime CodexのDataset refinementは、dedicated scratch Git repositoryへsanitized JSON、schema、promptを配置し、採用asset全件のmetadata-freeな縮小JPEGを安定順で最大8枚ずつ`codex exec --ephemeral --sandbox read-only --json --output-schema ... --image ...`へ渡します。Raw/original画像、元ファイル名、raw/project path、GPU UUID、認証情報、学習権限は渡しません。JPEGは各呼び出し後に削除し、packageへ含めません。進捗eventはpath-freeな`codex_image_progress`と`codex_batch_progress`としてApplication ServiceからGUI workerへ渡します。AUTOではbatchごとに上限付き再試行を行い、timeout・schema・mappingの失敗を検証済みのsource tagへ戻すdeterministic fallbackで吸収します。factory-acceptedな提案だけを自動採用し、それ以外はimmutableなdraftへ戻します。明示的REVIEW、意味tagを満たせないcaption、画像準備不能はTraining前に`AWAITING_REVIEW`またはrecoverable failureとして停止します。Dataset以外のCodex reviewは既存のpolicyに従い、許可時はdeterministic fallbackを維持します。全採用assetの構造化payloadは128 KiB未満にchunk化し、元WD14 tag/confidence、triggerなしdraft、既知warningだけを渡します。outputをPydantic schemaで再検証し、Codexは入力tagの削除・canonicalization・重複除去・並べ替えに加え、画像から直接確認できる不足tagをpin済みWD14語彙から追加できます。未知語彙、禁止category、区切り文字、重複、上限超過などの無効な追加tagは個別に拒否し、同じassetの検証済み変更は保持します。WD14元結果は上書きせず、Factory検証済み`effective_tags`だけを派生captionへ使います。画像入力は[Codex CLI reference](https://developers.openai.com/codex/cli/reference/)の`--image`に従います。

静的schemaはRuntimeのPydantic response modelから生成したものと完全一致させます。Codex Structured Outputsのsubsetに合わせ、rootをobject、全fieldをrequired、全objectを`additionalProperties: false`とし、`default`と表示用`title`は除去します。Dataset Refinement、Dataset、Caption、Training、Recovery、Finalの6 schemaをparity testで監視します。要件は[OpenAI Structured Outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs)を参照してください。

Trigger Wordはユーザー入力を最優先し、入力済みならCodex候補で上書きしません。空欄の場合は検証・正規化したCodex候補の先頭を自動採用し、AUTOで候補がない場合は安定したローカルトークンを生成します。明示的REVIEWで候補を確定できない場合だけ`AWAITING_REVIEW`へ移り、Trainingを開始しません。

確認待ちは例外ではなくdurableな`RunStatus.AWAITING_REVIEW`です。Codex process、worker、GPU lease、trainer、optimizer state、checkpointを残さずにreturnし、run directoryのPydantic review/approval JSONと上流fingerprintを使って同じrunを再開します。Trigger Wordだけを変えた場合、taggingとCodex refinementは元snapshot設定でcache hitし、caption確定以降だけが新しいTrigger Wordを含むfingerprintになります。

## Packaging and distribution

final publicationはLoRA名へ正規化したsafetensors、最大3つのalternatives、preview、comparison、README、resolved config、evaluation、training info、reproducibility manifestを含みます。reproducibility manifestはCodex画像profile、件数、安定順hash、batch input hash、cleanup statusを含めますが、scratch JPEG、絶対path、元ファイル名は含めません。Stable Diffusion install先へのcopyは既存名を上書きせずversioningし、copy後SHA-256を検証します。

Windows GUIはビルドせず、cloneしたrepositoryからsourceのまま実行します。`LoRA-Factory.cmd`が初回にpin済みの`uv`を`tools\uv\`へhash検証付きで取得し、`uv`がPython 3.12を`python\`へ、`uv.lock`どおりのFactory依存（PySide6/Qtを含む）を`.venv\`へ導入してからGUIを起動します。巨大なmanaged runtime（PyTorch/sd-scripts/WD14/CLIP）と補助ツールの`git`も、初回Setupでrepository内`runtime\`と`tools\`へhash検証付きで取得します。設定、キャッシュ、`Project`、生成物はすべてrepository内（Git管理外）に置き、`%LOCALAPPDATA%`などのユーザー領域を使いません。manifest、runtime lock、preset、Codex schema、外部managed processが読むWD14/CLIP helperはrepositoryのfileをそのまま使います。WD14とCLIPのmodel重みは含めず、hash検証付きSetupでmanaged runtimeへinstallします。これによりGUI更新（`git pull`）とbackend互換性profileを独立して管理できます。
