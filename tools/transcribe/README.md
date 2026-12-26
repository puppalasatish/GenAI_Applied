# tools/transcribe - batch transcription with faster-whisper

Two small command-line tools I use to turn a folder of recorded videos into text that the RAG
projects can index. They run [faster-whisper](https://github.com/SYSTRAN/faster-whisper) locally;
nothing is uploaded anywhere.

| Script | Use it when |
|---|---|
| `transcribe_folder.py` | one folder, run it and forget it; skips files whose `.txt`/`.srt` already exist |
| `transcribe_batch.py` | many folders or hours of material; keeps a JSON manifest with per-file status, errors and attempt counts |

## Install and run

```bash
pip install -e ".[transcribe]"          # faster-whisper (+ CTranslate2); uses the GPU if available

python tools/transcribe/transcribe_folder.py videos/ --model small --language en
python tools/transcribe/transcribe_folder.py videos/ --out transcripts/ --recursive --formats txt

python tools/transcribe/transcribe_batch.py talks/ lectures/ --out transcripts/ --manifest batch.json
python tools/transcribe/transcribe_batch.py talks/ --manifest batch.json --dry-run
python tools/transcribe/transcribe_batch.py talks/ --manifest batch.json --report
```

Useful options: `--model tiny|base|small|medium|large-v3`, `--device cpu|cuda`,
`--compute-type int8` (fast on CPU), `--no-vad`, `--overwrite`, `--max-attempts`, `--limit`.

## How resuming works

- **Outputs are written atomically** (`name.srt.partial` then rename), so an interrupted run never
  leaves a truncated transcript that looks finished.
- `transcribe_folder.py` treats a file as done when all requested outputs exist and are not empty.
- `transcribe_batch.py` stores, per file, the status, attempts, error, size and modification time
  of the source, language and duration. On the next run:
  - `done` files are skipped, unless their outputs were deleted;
  - `failed` files are retried until `--max-attempts`;
  - a file that changed (different size or mtime) starts again from zero attempts.
- The manifest is saved after every file, so a crash loses at most the file in progress.
- One broken file never stops the batch; the exit code is `1` if anything failed.
- The model is loaded only if there is work to do, so re-running a finished batch is instant.

## Output

```text
1
00:00:00,000 --> 00:00:04,180
Welcome back. Today we look at retrieval evaluation.

2
00:00:04,180 --> 00:00:09,020
...
```

## Tests

`tests/test_transcribe.py` replaces the model with a fake that has the same `transcribe()`
interface (a segment iterator plus an info object), so the tests are fast and need neither
faster-whisper nor any media. They cover timestamps, SRT/TXT formatting, discovery, resume,
failure handling, retry limits, change detection, dry run, limit and report.
