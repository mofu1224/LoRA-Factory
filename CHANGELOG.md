# Changelog

All notable changes to LoRA Factory are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and releases use semantic versioning.

## [Unreleased]

### Added

- `Quick start`画面を追加しました。ベースモデルのプリセット（Illustrious-XL v0.1/v2.0、NoobAI-XL ε/v-pred、Animagine XL 4.0、SDXL 1.0、Anima Base v1.0）を選び、画像をドロップすると、5秒のカウントダウン後に学習を自動開始します。プリセットはcommit・サイズ・SHA-256を固定してアプリフォルダー内`models\`へ取得し、中断後は続きから再開します。
- AIの接続先をCodex CLI、OpenAI、Anthropic、Google Gemini、OpenRouter、Ollama、LM Studio、任意のOpenAI互換API、なしから選べます。APIキーは環境変数か、Windows DPAPIで暗号化した保存先から読みます。設定画面から接続テストができます。
- 対象のベースモデルをSDXL（Illustrious系・NoobAI ε/v-pred・Animagine）とAnimaに絞り、tensor構成から自動判定して学習します。v-predictionは`--v_parameterization --zero_terminal_snr`で学習します。SD 1.x/2.x、SD3、FLUX.1、Chroma、Luminaは系統名と理由を示して拒否します。
- GUIを再構築しました。上部の工程ナビ、プロジェクト絞り込み、ライト／ダークテーマ（保存・失敗時の巻き戻しあり）、モデル判定欄と付属ファイル指定を備えます。

### Changed

- SDXLの評価画像をcheckpointごとに1プロセスでまとめて生成し、base modelの再読み込みを減らしました。
- 学習用画像をhard linkで用意し、latentとtext encoder出力をdiskへcacheします。Animaは空きVRAMに応じてblock swapを自動で使います。

### Fixed

- バックグラウンド処理（コピー、昇格、Repair、承認保存など）の完了処理とスレッド終了処理が作業スレッド側で実行され、まれにGUIが異常終了する問題を修正しました。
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
