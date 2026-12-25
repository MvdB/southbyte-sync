# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Python tool (`hf_sync.py`) that mirrors a named HuggingFace collection to local
directories, plus `pruefsummen.py`, which checks and copies those directories by checksum. Driven by SHA comparison: each model's remote commit SHA is checked against
`.sync_state.json`, and only changed/missing models are downloaded via `snapshot_download`.

## Commands

```bash
# Run the sync (reads .env from the repo root)
python hf_sync.py
python hf_sync.py --platz   # only report what is outstanding and whether it fits

# Windows entrypoint — note: hardcoded to A:\.venv\Scripts\python.exe in hf_sync.bat
hf_sync.bat

# Copy a model to a second store / check a store / re-download what is damaged
python pruefsummen.py kopieren owner--repo /mnt/store/owner--repo
python pruefsummen.py pruefen /mnt/store
python pruefsummen.py reparieren /mnt/store

# Lint / format / type-check / tests — these four are what CI runs
ruff check .
ruff format --check .
mypy hf_sync.py pruefsummen.py
python -m unittest test_pruefsummen test_hf_sync   # name the module: discovery walks into model directories
```

## Architecture

Everything lives in `hf_sync.py`. The control flow in `main()`:

1. `load_token()` — reads `HF_TOKEN` from `.env` (loaded eagerly at module import so
   `HF_COLLECTION` is available before `main()` runs).
2. `api.whoami()` → username, then `find_collection()` resolves `HF_COLLECTION` (default
   `LocalCache`) against the user's collections. Falls back from exact-match to
   case-insensitive substring match. `api.get_collection(slug)` is required because
   `list_collections` returns truncated item lists.
3. `get_remote_info()` for every model first → current commit SHA **and** the file list with
   sizes and checksums. `ausstehend()` turns that into bytes per model, `platz_melden()` logs the
   total before the first download starts.
4. For each model:
   - `passt()` measures the disk again and holds a model back if less than `HF_MIN_FREE_GB`
     (default 200) would remain. The disk is usually shared, so the overview alone is not enough.
     A model of unknown size is not started either.
   - `sync_model()` decides skip / download / update based on `(local dir exists)`,
     `state[model_id].sha`, and `remote_sha`. State is written after every successful
     model so the run is resumable.
   - `prune_removed()` cleans up files that no longer exist upstream —
     `snapshot_download` never deletes, so a shard set that was replaced upstream would
     otherwise sit on disk forever. Runs after `[OK]` too, since a file deleted in a
     commit that was already synced is only ever caught by a later sweep.
   - `pruefen_und_nachladen()` compares every file with HuggingFace's checksum and re-downloads
     a damaged one once. Already verified, unchanged files are skipped.

### Checksums (`pruefsummen.py`)

HuggingFace publishes a checksum per file: SHA-256 for LFS/xet files, git-SHA-1 for the rest.
The hub writes it to `.cache/huggingface/download/<path>.metadata` at download time, for gated
repos too. That file is the reference for `pruefen` and `kopieren`, so neither needs the network.

- **Never compare by size.** An aborted write to a network share leaves a full-size file with
  holes, and an upstream update can have the same size as its predecessor. Both happened, and the
  first one cost archived models their only good copy.
- `kopieren` writes to `<name>.unvollstaendig` past the page cache, reads it back, and renames only
  a correct copy. It refuses to leave less than 50 GB free at the target. Exit 0 means every file at the target is right — anything that deletes the source
  afterwards must depend on that exit code.
- Computed checksums are kept in `.pruefsummen.sqlite`, valid while size and mtime are unchanged.
- `pruefen` reports small files that differ as `geaendert`: people edit configs by hand.
- **The metadata file can be outdated itself** in a mirror that was ever filled by size comparison:
  it has the same length after an update, so it never arrived. An old file next to an old metadata
  file looks correct. `reparieren` therefore asks HuggingFace for the file list of the commit in
  `.sync_state.json` (fallback: the newest metadata file) and brings the whole directory to it.
- A small file that differs is replaced only if its content matches an earlier upstream revision.
  Anything else was edited by hand and stays.
- When the share stops answering, `reparieren` skips to the next model and does not record the failed
  one, so the next run retries it. Three failures in a row end the run. Models whose revision is gone
  from HuggingFace are recorded and retried once a day.

Layout convention: `owner/repo` on HF becomes the directory `owner--repo/` locally
(via `local_dir_for()`). `*--*/` is gitignored so model directories never get committed.

Persistent files at repo root, all gitignored:
- `.sync_state.json` — `{model_id: {sha, local_dir}}`, the source of truth for "is this up to date"
- `hf_sync.log` — full run log (appended each run)
- `.env` — `HF_TOKEN` (required), `HF_COLLECTION` (optional, default `LocalCache`),
  `HF_MIN_FREE_GB` (optional, default 200) and `HF_PRUNE_MODE` (optional, default `move`). It is loaded
  *before* the config constants are evaluated — they are module-level, so a later load
  would be silently ignored. Loaded without `override`, so a one-off
  `HF_PRUNE_MODE=report ./hf_sync.sh` beats the `.env` value.

## Conventions

- Log/comment strings in `hf_sync.py` are in German — match that style when editing.
- Two knobs at the top of `hf_sync.py` control which files get downloaded:
  - `IGNORE_PATTERNS` — global blocklist applied to every repo (e.g. skip TF/Flax weights).
    `None` by default = download everything.
  - `ALLOW_PATTERNS` — `{model_id: [glob, ...]}`, an allowlist for individual repos. Not listed
    = whole repo. For repos shipping many quantization variants of the same weights, where the
    whole repo is hundreds of GB and you want three files. The patterns are stored in
    `.sync_state.json` under `allow`, so editing them re-downloads that model on the next run
    instead of waiting for the remote SHA to change.
- Pruning is governed by `HF_PRUNE_MODE` (env or `.env`), default `move`:
  - `move` — file goes to `~/southbyte/_retired/hf_models-prune/<date>/<owner--repo>/<path>`.
    Same filesystem, so it's a rename, not a copy — but disk is only reclaimed once that
    directory is emptied by hand. This is the default because of the house rule that
    nothing in `$HOME` gets deleted.
  - `delete` — removed on the spot. Only reasonable if a mirror elsewhere holds a copy:
    once a file is gone upstream, the sync can never fetch it back.
  - `report` — logs `[PRUNE?]` lines and changes nothing. Also the fallback for a typo'd
    value, so a bad `HF_PRUNE_MODE` can never delete anything.

  Only files carrying a `.cache/huggingface/download/<path>.metadata` sidecar are ever
  touched — that's the hub's own record of what it downloaded. Locally maintained files
  such as `vllm_profile.conf` have no sidecar and are never candidates. An empty remote
  file list (API hiccup, gated repo) is treated as "no information", never as "everything
  was deleted".
- Python 3.11+, line length 100, ruff rules `E,F,W,I,UP` with `E501` ignored (see `pyproject.toml`).
