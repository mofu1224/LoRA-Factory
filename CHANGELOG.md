# Changelog

All notable changes to LoRA Factory are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and releases use semantic versioning.

## [Unreleased]

### Removed

- ビルド済みWindows版（PyInstallerのexe・ZIP）とGitHub Releaseの配布をやめました。ビルド用のspec・`build_windows.ps1`・Release用workflow・VC++ランタイム導入スクリプトを削除しました。

### Added

- `LoRA-Factory.cmd`を追加しました。クローンしたフォルダーでダブルクリックすると、初回だけ固定版の`uv`（SHA-256を検証）、Python 3.12、`uv.lock`どおりの依存パッケージをフォルダー内へ導入し、GUIを起動します。`--setup`・`--gui`・`--console`と、コマンドライン版への引数の受け渡しに対応します。

- `Quick start`画面を追加しました。ベースモデルのプリセット（Illustrious-XL v0.1/v2.0、NoobAI-XL ε/v-pred、Animagine XL 4.0、SDXL 1.0、Anima Base v1.0）を選び、画像をドロップすると、5秒のカウントダウン後に学習を自動開始します。プリセットはcommit・サイズ・SHA-256を固定してアプリフォルダー内`models\`へ取得し、中断後は続きから再開します。
- AIの接続先をCLI経由（Codex、Claude Code、Antigravity `agy`）とAPI経由（OpenAI、Anthropic、Google Gemini、OpenRouter、任意のOpenAI互換API）、ローカル（Ollama、LM Studio）、なしから選べます。CLIはそのPCにインストールされている場合だけ選べ、選んだ接続先で使えるModelとEffortを自動で取得して選べます（一覧取得は利用枠を消費しません）。APIキーは環境変数か、Windows DPAPIで暗号化した保存先から読みます。設定画面から接続テストができます。
- 対象のベースモデルをSDXL（Illustrious系・NoobAI ε/v-pred・Animagine）とAnimaに絞り、tensor構成から自動判定して学習します。v-predictionは`--v_parameterization --zero_terminal_snr`で学習します。SD 1.x/2.x、SD3、FLUX.1、Chroma、Luminaは系統名と理由を示して拒否します。
- GUIを再構築しました。上部の工程ナビ、プロジェクト絞り込み、ライト／ダークテーマ（保存・失敗時の巻き戻しあり）、モデル判定欄と付属ファイル指定を備えます。

### Changed

- 対応モデルを後から追加しやすくしました。Quick startのプリセットは`src/lora_factory/resources/models/base_models.yaml`へ移し、既存系統のモデルはこのファイルへの追記だけで追加できます（読み込み時に系統・予測方式・付属ファイル・hashを検証）。系統ごとの違い（tensor判定、予測方式、解像度・batch・VRAMの見積もり、samplingの引数）は`FamilySpec`へ集約し、新しい系統は`ModelFamily`と`FAMILY_SPECS`への追加で対応できます。手順は`docs/developer-guide.md`の「対応モデルの追加」にあります。
- SDXLの評価画像をcheckpointごとに1プロセスでまとめて生成し、base modelの再読み込みを減らしました。
- 学習用画像をhard linkで用意し、latentとtext encoder出力をdiskへcacheします。Animaは空きVRAMに応じてblock swapを自動で使います。

### Fixed

- Animagine XLの系譜表示に「Anima」が誤って付く問題を修正しました。
- プリセットの取得が途中で切れたとき、取得済みの部分を消さずに次回続きから再開します。HTTP 401/403では`HF_TOKEN`の設定を案内します。
- AIの接続先がHTTP 429や5xxを返したときは待ってから再試行し、404などは再試行せずにサービスの説明文（キーらしい文字列は伏せる）を表示します。画像送信を切った場合はAI必須の設定でもローカル規則で続行します。
- Quick startでサブフォルダーの画像も取り込み、Windowsで使えないフォルダー名でも開始できるようにし、完了後は画像一覧を空にして次の学習に混ざらないようにしました。
- ダークテーマでモデルカードのリンクが読みにくい問題、ドロップ枠内の背景帯、最小ウィンドウ高さで設定画面が切れる問題を修正しました。AI設定の保存後はSetupの確認項目を更新します。
- Codex CLIで設定画面の「CLI path」を指定しても、レビューでは別の（または見つからない）`codex` を実行していた問題を修正しました。
- 取得済みのプリセットを、サイズが同じならハッシュを確かめずに使っていた問題を修正しました。検証記録（SHA-256・サイズ・更新日時）と一致しないファイルは再確認し、一致しなければ取得し直します。
- API経由のAIレビューを取り消しても通信が続き、生成（と課金）が止まらなかった問題を修正しました。取り消し・時間切れのときは接続を切ります。
- Animaの付属モデル（Qwen3・VAE）を同じ場所で差し替えたときに、古い学習状態から再開していた問題を修正しました。付属モデルのSHA-256を再開の照合に含めます。
- AI設定・Quick start・テーマ・保存先の設定を同時に保存すると、片方の変更が失われることがある問題を修正しました。
- AI接続先の切り替えや設定保存の直後に、GUIがまれに固まる、または異常終了する問題を修正しました。バックグラウンド処理の作業オブジェクトをGUIスレッドで解放し、モデル一覧の取得はQtのスレッドを使わずに行います。
- バックグラウンド処理（コピー、昇格、Repair、承認保存など）の完了処理とスレッド終了処理が作業スレッド側で実行され、まれにGUIが異常終了する問題を修正しました。
- Codex CLIの設定にない名前のMCPサーバー（`blender`など）を無効化する指定を渡していたため、Codexが設定を読み込めず（invalid transport）必ず失敗する問題を修正しました。実在するMCPサーバーだけを無効化し、利用者の設定でCodexが動かない場合（未対応モデルの指定など）はその設定を使わずに再試行します。失敗時はCodexが示した理由を表示します。
- 設定画面のModelで「Default (provider setting)」を選んでも保存値が空にならないことがある問題と、接続先「なし」で接続テストを押せる問題を修正しました。
- サムネイルを表示サイズで読み込み、ベースモデルのSHA-256を同じファイルについて再計算しません。起動時のSetup確認とGPU検出をbackgroundで行います。

- 設定と学習環境をアプリフォルダー内に保存し、移動後はSetupの`Repair`から環境を再構築できます。
- 画像読み込みにPillow 13を使用します。既存の学習環境を上書きせず、新しい互換プロファイルをSetupから導入します。

- AUTO mode now retries Runtime Codex within one bounded budget, falls back to validated source tags after timeout/unavailable/invalid responses, auto-approves only safe proposals, and generates a stable local Trigger Word when no candidate is available. Explicit REVIEW and unresolved semantic coverage remain manual safety gates; existing AUTO waiting runs resume on GUI startup.

## [v0.3-bata] - 2026-08-27

### Changed

- Trigger Word now preserves any user-entered value and automatically uses the first validated Runtime Codex candidate only when the field is blank; candidate shortages still pause safely before training.
- Runtime Codex now detects Direct/Router installations, drains CLI pipes continuously, shares one total timeout across retries, and switches to an isolated profile only after Router/unknown startup failure.
- Windows GUI startup now pins the bundled PySide6 Qt DLLs before import and excludes build-host ICU DLL collisions that caused QtWidgets WinError 127.

### Security

- Added bounded image enumeration, byte-size, dimension, and pixel-count checks before import and full decoding.
- Removed local paths, original filenames, internal command arguments, and physical GPU UUIDs from final package metadata.

## [v0.1] - 2026-08-11

### Added

- Native Windows GUI for immutable image import, dataset review, WD14 tagging, Character/Style captioning, SDXL LoRA planning and training, sampling, evaluation, selection, packaging, destination copy, cancellation, and resume.
- Managed pinned backend runtime, selected-GPU isolation, deterministic Fake backend, and publication-grade Windows packaging.
