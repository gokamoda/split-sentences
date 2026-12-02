# split-sentences

英語の文章を spaCy の `en_core_web_trf` で文に分け、tokenizer の token と対応させるライブラリ。複数の研究リポジトリから使う。

## インストール

```toml
# 使う側の pyproject.toml
dependencies = ["split-sentences"]

[tool.uv.sources]
split-sentences = { git = "https://github.com/gokamoda/split-sentences.git", rev = "<commit>" }
```

`en_core_web_trf`（約480MB）と torch も入る。torch のバージョンと入手元（CPU / GPU）は、使う側の extra で決める。

開発するときは `make install`。

## 使い方

```python
from split_sentences import split_sentence_spans, split_sentences, token_sentence_ids

split_sentences(["Mr. Brown arrived. He sat down."])
# [["Mr. Brown arrived.", "He sat down."]]

# [(start, end), ...]。text[start:end] が文
spans = split_sentence_spans([text])[0]

# token ごとの文の番号
encoding = tokenizer(text, return_offsets_mapping=True)
ids = token_sentence_ids(text, spans, encoding["offset_mapping"])
```

- 文は、元の文章の中の文字の範囲 `(start, end)` で返す。前後の空白は含まない。
- 文章全体を tokenize してから文の番号を割り当てる。文ごとに tokenize すると、文頭の空白の有無などで token 列が変わるため。

## 分け方

1. 改行で段落に分ける。`en_core_web_trf` は、句点のない改行では分けない。
2. 段落ごとに `en_core_web_trf` で分ける（構文解析器が決めた文の境界を使う）。
3. `en_core_web_trf` の次の誤りを直す。

| 誤り | 例 | 直し方 |
|---|---|---|
| 句読点の直前で切る | `Rises ‖ , based`、`on PC ‖ . Rather` | 句読点が文末の記号（`. ? ! ] )`）を含み、空白の後に文頭らしい文字（大文字、数字、開き引用符）が続けば、境界をそこへ移す。それ以外は境界を消す |
| ハイフンの前後で切る | `co ‖ - ‖ published` | 空白を挟まずにハイフンと接する境界を消す。ダッシュはそのまま |

## token との対応

- token は、最初の空白でない文字を含む文に属する（`" The"` の空白は見ない）。
- 境界をまたぐ token（`reported.“By` の `.“`）は前の文に属する。
- 特殊トークンと、空白だけの token（段落の間の改行など）は -1。
- `offset_mapping` は先に `repair_offsets` で直す。llm-jp-3 の tokenizer は、続けて並んだ byte token（`\n\n` の `<0x0A>` 2 つなど）に、並び全体の範囲を与える。token の数が範囲の UTF-8 のバイト数と同じとき、各 token にそのバイトを含む文字の範囲を与える。`repair_offsets` は単独でも使える。

## 精度

openwebtext と Wikipedia（英語）の各50文書（約13万語）で確かめた。

- 文章の部分では、`en_core_web_sm`、`md`、`lg` より正確だった。これらは `Fig. ‖ 2d`、`ref. ‖ 12` のような略語の後や、`You're up ‖ and we need` のような接続詞の前で切る誤りが多い。
- 表、コード、リスト、ログなど、文章でない部分はうまく分けられない。
- 句読点を含む引用の中で、文を分けることがある（`He said, "I am tired. ‖ I want to go home."`）。

## 開発

- `make test`: 単体テスト（モデルを使わない）。`make test-model`: `en_core_web_trf` と tokenizer を使うテスト。
- `make ruff`, `make ty`
