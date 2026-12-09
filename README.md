# Sema benchmark: Amharic speech recognition, measured

A benchmark for Amharic speech-to-text that includes **conversational**
speech, not only read sentences. It has a normalizer that scores Amharic
fairly, a WER/CER scorer, and three public test sets that anyone can rebuild
exactly. Every number below was run on the same audio and scored by the same
code in this repo.

Published Amharic results are almost all on read speech. Of the seven
engines we ran on both, five make 1.6 to 1.9 times as many character errors
on conversation as on read speech, and the order of the engines changes
between the two. A benchmark that leaves conversation out can pick the wrong
model.

The write-up, with what surprised us and how the scoring works:
[Benchmarking Amharic speech recognition on real conversation](https://semaspeech.com/benchmark/conversation).

## Results

WER is the share of words wrong and CER the share of characters wrong. Lower
is better. Both are always reported, because one Amharic word can carry a
whole phrase, so a single wrong letter costs a whole word in WER.

| Engine | Leyu conversation (169) | FLEURS read (120) | Cost |
|---|---|---|---|
| **[Brana 0.6.1](https://semaspeech.com/brana)** (Sema engine, int8, CPU) | **18.9% / 6.3%** | **12.4% / 3.8%** | free, offline |
| Addis AI Scribe Standard | 21.3% / 8.3% | 15.9% / 5.1% | paid API |
| Addis AI Scribe Turbo | not run | 15.1% / 4.7% | paid API |
| [Ethio-ASR Amharic](https://huggingface.co/badrex/Ethio-ASR-amharic) | 29.0% / 10.0% | 16.2% / 5.4% | free |
| [Meta Omnilingual ASR 1B](https://github.com/facebookresearch/omnilingual-asr) (CTC v2) | 35.6% / 11.0% | 55.4% / 9.6% | free |
| [w2v-bert 2.0, Amharic 100 h](https://huggingface.co/GABA/w2v-bert-2.0-am-amharic-dataset-100hr-v3) | 43.2% / 14.2% | 26.5% / 7.6% | free |
| [Meta MMS-1b-all](https://huggingface.co/facebook/mms-1b-all), Amharic adapter | 48.0% / 16.7% | 21.9% / 6.2% | non-commercial |
| [wav2vec2 XLSR-53 Amharic](https://huggingface.co/agkphysics/wav2vec2-large-xlsr-53-amharic) | 110.6% / 27.2% | 90.9% / 15.7% | free |

Each cell is WER / CER. The full table, with the real-time factor, the
hardware, the date and the licence of each engine, is in
[results/results.csv](results/results.csv). Runs are from October 2026.

Notes on reading it:

- **Open models were run greedy, as published.** Brana adds the Sema
  decoder and language model on top of its own fine-tuned weights. That is
  the comparison a user faces: what each engine gives you as it is.
- **Brana has heard Leyu's kind of audio before.** Its engine was fine-tuned
  on Leyu's other speakers and scripts, so 8 kHz phone recordings are
  familiar to it in a way they may not be to the others. None of the
  speakers or scripts in this test set were in its training.
- **FLEURS is not a blind test for Brana either.** These 120 clips were
  watched while Brana was developed: a change was kept only if FLEURS did
  not get worse. Its language model also includes FLEURS's training
  transcripts, though none from the test split. The open models were run as
  published, with no such tuning from us.
- **Brana 0.6.0**, the release before, scored 19.2% / 6.4% and
  12.8% / 3.9%. Both are in the CSV.
- **Turbo was not run on the conversation set** because its backend was down.
  On an earlier Leyu split with the same speakers it scored 21.0% / 8.2%.
- **Whisper large-v3** cannot write Amharic script. Forced to Amharic it
  collapses into repeated characters, at 142% WER on 30 FLEURS clips. It is
  left out of the table.
- **`Bedru/w2v-bert-2.0-Amharic`** emits the same token on every frame and
  produces empty transcripts as published.
- **Download count is not quality.** The XLSR-53 model has more downloads than
  every other Amharic ASR model combined and comes last here.

The FLEURS transcripts behind each open model's and Brana's row are in
[results/hypotheses/](results/hypotheses), so the numbers can be checked:

```bash
sema-bench fetch fleurs-120
sema-bench score data/fleurs-120/manifest.jsonl results/hypotheses/brana-0.6.1.fleurs-120.jsonl
```

The conversation transcripts will be published once the licence question in
[Leyu](#leyu-conversation) is settled. Paid APIs' outputs are not
republished.

## Score your own model

You can do this in about ten minutes on FLEURS.

```bash
pip install "sema-benchmark[fetch] @ git+https://github.com/Robelob/sema-benchmark"
sema-bench fetch fleurs-120          # 370 MB, writes data/fleurs-120/
```

`data/fleurs-120/manifest.jsonl` has one line per clip:
`{"id": ..., "audio": "clips/....wav", "text": ...}`. Run your model on
each clip and write one line per transcript:

```json
{"id": "fleurs-0000-01924", "text": "your model's transcript"}
```

Then score it:

```bash
sema-bench score data/fleurs-120/manifest.jsonl my-model.jsonl
sema-bench score data/fleurs-120/manifest.jsonl my-model.jsonl --csv per-clip.csv
```

A clip with no transcript counts as empty: every word in it is an error.
Transcripts can also be CSV with `id` and `hypothesis` columns, or TSV
(`id<TAB>text`).

To put your model in the table, send its transcripts:
[CONTRIBUTING.md](CONTRIBUTING.md) says how.

Audio is written as published: FLEURS at 16 kHz, Leyu at 8 kHz, WAXAL at
48 kHz MP3. **Resample to your model's rate, usually 16 kHz mono, before
inference.** Feeding a model the wrong rate produces garbage that looks like
a model failure.

The scorer has no dependencies. Fetching needs `huggingface_hub` and
`pyarrow`, which the `[fetch]` extra installs.

## Test sets

The repo stores no audio and no transcripts. For each clip it stores the
dataset, a pinned commit, the parquet file and the row. `sema-bench fetch`
reads only the parts of each file it needs. It checks every transcript
against a SHA-256 recorded when the benchmark was run, so a test set either
comes out exactly as scored or the command stops.

| Set | What | Download | Licence |
|---|---|---|---|
| `fleurs-120` | First 120 utterances of [FLEURS](https://huggingface.co/datasets/google/fleurs) Amharic test: read sentences, 16 kHz | 370 MB | CC-BY-4.0 |
| `leyu-test2` | 169 clips (1.9 h) of 20 people answering everyday questions in five regional accents, phone audio at 8 kHz | about 8 GB | see below |
| `waxal-test-500` | First 500 clips of [WAXAL](https://huggingface.co/datasets/google/WaxalNLP)'s Amharic test split, read speech | 520 MB | CC-BY-SA-4.0 |

### Leyu conversation

From [Leyu](https://leyu.ai)'s Amharic dialect datasets (549 h, five dialects,
295 speakers). Leyu's speakers read shared scripts, about four readers per
script. Holding out speakers alone is not enough: our first split did that,
and 168 of its 178 test clips read scripts that were in training. This set is
held out **by speaker and by script**. No speaker in it, and no script in it,
was used to train or tune the Sema engine.

The transcripts are Leyu's and were not checked by us. Some stop mid-word,
so WER on this set overstates every engine's errors. **CER is the steadier
number here.**

Licences: Addis Ababa, Gonder, Shewa and Wello are
[CC-BY-4.0](https://huggingface.co/datasets/gheero-Leyu/leyu-amharic-addis-ababa-dialect).
The [Gojjam](https://huggingface.co/datasets/gheero-Leyu/leyu-amharic-gojjam-dialect)
dataset's card does not state a licence. 29 of the 169 clips are from it.
This repo only points at those clips. Check Gojjam's terms before using them
for anything beyond evaluation.

The WAXAL set is read speech and has no engine in the table yet.

## How text is normalized

Scoring raw Amharic text measures spelling conventions, not recognition.
Every number here goes through [`sema_bench/normalize.py`](sema_bench/normalize.py),
and every rule can be switched off to measure what it is worth:

```python
from sema_bench import wer, cer
wer("ሠላም ነው።", "ሰላም ነው")                     # 0.0
wer("ሠላም ነው።", "ሰላም ነው", homophones=False)   # 0.5: what that rule is worth
```

- **Homophone letters merge.** ሀ ሐ ኀ (and ሃ ሓ ኃ), ሰ ሠ, አ ዐ (and ኣ), ጸ ፀ are each
  one sound written differently. A model that writes ሰላም against a reference
  of ሠላም is right.
- **Ethiopic punctuation** (። ፣ ፤ ፥ ፦ ፧ ፡) and ASCII punctuation become spaces.
- **Ethiopic numerals become digits.** ፻፳፩ is 121.
- **Spoken numbers read as digits when scoring.** "ሃያ አምስት" and "25" are the
  same answer. A phone number said digit by digit stays digits. Without this,
  every digit an engine writes against a spelled-out reference scores as a
  wrong word.
- **Archaic labialized forms** merge with their modern spelling, invisible
  characters are removed, Latin is lower-cased and whitespace collapses.

Some distinctions are deliberately kept, because each one hides a real
difference: ኸ against ከ, ሀ against አ (ሆነ is not አነ), and ቈ and ጐ.

Corpus WER and CER are total edits over total reference length. They are
never an average of per-utterance rates, which over-weights short clips.

```bash
sema-bench normalize "ሠላም ነው። ሃያ አምስት ብር"
```

## Brana

Brana is a free Amharic voice notebook for Windows that runs offline. It is
built on the Sema engine: our fine-tuned acoustic model, decoder,
character language model and calibrated per-word confidence. The engine
marks words it is unsure of instead of guessing fluently. Download it free
at [semaspeech.com/brana](https://semaspeech.com/brana).

## Credits

The test sets come from Google's [FLEURS](https://huggingface.co/datasets/google/fleurs)
(CC-BY-4.0), [Leyu](https://leyu.ai)'s Amharic dialect recordings, and
[WAXAL](https://huggingface.co/datasets/google/WaxalNLP), whose Amharic
speech is by Digital Umuganda (CC-BY-SA-4.0). The engines are credited and
linked in the table above.

The conversation set would not exist without Leyu's recordings: hundreds of
hours of people from five regions answering everyday questions, published
openly on Hugging Face. Thank you.

## Licence

The code is [Apache-2.0](LICENSE). The test-set lists point at other
people's data, which stays under its own licences, listed above. Published
transcripts in `results/hypotheses/` are model outputs on FLEURS.

Built by Robel Muhammed Kebede, for [Sema](https://semaspeech.com).
