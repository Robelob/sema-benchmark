# Adding your model to the table

Any Amharic speech recognition engine can be added: an open model, your own,
or a paid service. You send its transcripts. We score them with this repo's
scorer, and the number that goes in the table is that score.

## 1. Run your model

```bash
pip install "amharic-asr-benchmark[fetch] @ git+https://github.com/Robelob/amharic-asr-benchmark"
amharic-bench fetch fleurs-120          # read speech, 370 MB
amharic-bench fetch leyu-test2          # conversation, about 8 GB
amharic-bench fetch waxal-test-500      # read speech, 520 MB
```

FLEURS alone is enough to get into the table. The conversation set is where
engines differ most, so please run it if you can.

Resample to the rate your model expects (usually 16 kHz mono) before
inference. Write one line per clip:

```json
{"id": "fleurs-0000-01924", "text": "your model's transcript"}
```

Check that it scores:

```bash
amharic-bench score data/fleurs-120/manifest.jsonl my-model.fleurs-120.jsonl
```

## 2. Send it

Open a pull request that adds:

- `results/hypotheses/<slug>.fleurs-120.jsonl`, and the same for
  `waxal-test-500` if you ran it. `<slug>` is a short name for your engine,
  such as `my-model-v2`.
- One row per test set in [results/results.csv](results/results.csv):
  the engine's name, the slug, the test set, the number of clips, WER and CER
  as the scorer printed them, the real-time factor if you measured it, what
  it ran on ("GPU, fp16", "CPU, 8 threads"), the date, the licence, a link,
  and the path to the transcripts.

If you would rather not make a pull request, open an issue with the same
information and the files attached.

**Conversation transcripts:** do not add `leyu-test2` transcripts to the repo
yet. One of Leyu's five datasets has no stated licence, and until that is
settled we publish only the scores on that set. Open an issue saying you
have them and we will arrange how to send them.

**Paid services:** send the transcripts the same way. We publish the scores,
not the service's output.

## 3. What we check

- Every file is re-scored here. If our number differs from yours, ours goes
  in the table and we tell you why.
- Every clip of the set must be there. A missing clip counts as an empty
  transcript.
- Don't train or tune on the test sets. If you trained on Leyu, leave out
  every clip by a speaker listed in
  [leyu-test2.jsonl](amharic_bench/testsets/leyu-test2.jsonl), and every clip
  whose transcript is the same as one in the test set: Leyu's speakers read
  shared scripts, so holding out speakers alone is not enough. Say in the
  pull request what your model was trained on.
- The link should let a reader get the model or use the service.

Questions, or a test set you think belongs here: open an issue.
