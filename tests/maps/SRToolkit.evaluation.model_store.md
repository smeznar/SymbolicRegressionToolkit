# SRToolkit.evaluation.model_store

Tests: `tests/evaluation/test_model_store.py`

Not tested anywhere, on purpose: the exact wording of error messages (tests match the key word: the
argument, the file name, "read-only", "commit failed"), and the case of SQL keywords (SQLite ignores it).
The evaluator's own use of the store (commits at stop and at result collection, checkpoint vs memory runs,
cleanup after a failing constructor, freeing a dropped evaluator's store) is tested in
`tests/evaluation/test_evaluator.py`.

## ModelStore

**Behaviour**
- Without a path the database is in memory: no file appears. → `memory_store_touches_no_disk`
- It is closed once the store and its models are dropped (it gave ResourceWarnings on 3.13). → `dropped_memory_store_closes_its_database`
- An atexit handler can still read it (it was closed first). → `memory_store_is_readable_at_exit`
- A reader sees each commit, never the uncommitted part. → `read_mode_sees_each_commit`

**Guarantees**
- An evaluator on a checkpoint works from another thread. → `evaluator_works_from_another_thread`

**Edge cases**
- A new checkpoint read before the writer's first commit is an empty store. → `read_before_first_commit_is_empty`
- In read mode commit and close work and change nothing. → `read_mode_commit_and_close_change_nothing`
- A failed create removes its file with its -wal/-shm files. → `failed_create_removes_file_and_sidecars`
- A checkpoint without write access still opens in read mode. → `read_mode_reads_a_read_only_file`

**Raises**
- ValueError: None path with resume/read, empty path, unknown mode, not a checkpoint, other version (3 is SRToolkit 2.0). → `open_errors`
- FileExistsError: create on an existing file, which is left unchanged. → `open_errors[create-existing]`
- FileNotFoundError: resume or read of a missing file. → `open_errors`
- sqlite3.OperationalError: the directory does not exist. → `open_errors[missing-dir]`
- sqlite3.OperationalError: writing methods in read mode. → `read_mode_write_methods_raise`

**Regressions**
- Reading a closed checkpoint left -wal / -shm files behind (read-only WAL connection).
  → `read_mode_leaves_no_sidecar_files`

## ModelStore.models, ModelsView, ModelsView.__len__, ModelsView.__iter__, ModelsView.__getitem__, ModelsView.__eq__

**Behaviour**
- len, negative index, slice to a list, iteration, numpy integer index. → `models_read_like_a_list`
- The view is live: models added later appear. → `models_see_later_additions`
- Equal to a list or tuple of equal items in order; not to an int or str. → `models_equal_sequences`
- A model reads back as its to_dict JSON, numpy scalars as Python. → `model_reads_back_as_saved`
- Each read is a new object; changing one saves nothing. → `changing_a_read_model_saves_nothing`

**Raises**
- IndexError: an index out of range. → `models_read_like_a_list`

**Not tested, on purpose**
- The view cannot be assigned to. (decided: no plausible bug)

## ModelStore.history, ModelStore.add_skip, ModelStore.begin_step, ModelStore.end_step

**Behaviour**
- add, add_call and add_skip add rows in order, with index and reason. → `rows_are_recorded_in_order`
- Rows get the step in progress, counted from 1; end_step saves the time, None if cut short. → `steps_number_their_rows`

**Raises**
- RuntimeError: begin_step inside a step. → `nested_step_raises`
- RuntimeError: end_step without a step. → `end_step_without_step_raises`

## ModelStore.trace, ModelStore.counts, ModelStore.skips

**Behaviour**
- counts and skips are right after reopening with resume and read. → `counts_after_reopening`

**Guarantees**
- trace(count), counts and skips equal those of the EvalResult built from the store. → `store_traces_match_result`

**Raises**
- ValueError: an unknown count. → `unknown_count_raises`

## ModelStore.lookup, ModelStore.add, ModelStore.add_call

**Behaviour**
- add returns the model's index; add and add_call record calls. → `add_and_add_call_fill_the_trace`
- lookup gives (index, error, status), or None if not stored. → `lookup_finds_stored_models`
- The same tokens under another spec_key are another model. → `same_tokens_other_spec_key_is_another_model`

**Raises**
- TypeError: a model that cannot be saved, naming the value; nothing stored. → `unsaveable_model_stores_nothing`
- sqlite3.IntegrityError: a model already stored; nothing stored. → `add_existing_model_raises_integrity_error`

**Regressions**
- lookup of a model with error NaN gave error None. → `lookup_of_nan_model_gives_nan`

**Not tested, on purpose**
- add_call does not check that the index is stored. (decided: only the evaluator calls it)

## ModelStore.commit_due, ModelStore.snapshot_due

**Behaviour**
- commit_due: 1000 models since opening or the last commit; calls don't count. → `commit_due_after_1000_new_models`
- commit_due: 30 s since the last commit with a new model, call or skip. → `commit_due_after_30_seconds_with_something_new`
- snapshot_due: at least interval s passed and something new. → `snapshot_due`
- snapshot_due counts the interval from the last snapshot. → `snapshot_due_counts_from_last_snapshot`

**Edge cases**
- Header values and snapshots do not make a commit due. → `header_and_snapshot_do_not_make_commit_due`

## ModelStore.save_snapshot, ModelStore.snapshot

**Behaviour**
- None before; records the counts, replaces, commits with the headers. → `save_snapshot_replaces_and_commits`
- A None header value deletes its key. → `save_snapshot_none_header_deletes_key`

**Raises**
- TypeError: callbacks or a header value not JSON; nothing recorded. → `save_snapshot_unsaveable_records_nothing`

**Regressions**
- A None header value was stored as JSON null instead of deleting the key. → `save_snapshot_none_header_deletes_key`

**Not tested, on purpose**
- snapshot of a store in memory. (decided: low value)
- After Ctrl-C between COMMIT and BEGIN, headers and snapshot commit separately. (decided: needs an exact interrupt)

## ModelStore.min_error

**Behaviour**
- The smallest stored error; inf for an empty store; inf is not the minimum. → `min_error`

**Not tested, on purpose**
- A model with error -inf is returned as the minimum. (decided: the evaluator never stores -inf)

## ModelStore.summary

**Behaviour**
- Ranks top_k and fills every RunSummary field (hand-computed). → `summary_fields_hand_computed`
- Answers like the full EvalResult: ties, failed models, fewer than top_k, empty. → `summary_result_answers_like_full_result`

**Raises**
- ValueError: top_k < 1, naming top_k. → `summary_rejects_top_k_below_one`

## ModelStore.rewind

**Behaviour**
- A resumed store shows the whole run; rewind cuts models, rows, skips and steps back to the snapshot, or to nothing. → `rewind_cuts_back_to_snapshot`

**Edge cases**
- A second rewind right after the first changes nothing. → `rewind_twice_changes_nothing`

## ModelStore.consistent_read

**Behaviour**
- In read mode all reads in the block, summary too, see one state. → `consistent_read_sees_one_state`
- Outside read mode it changes nothing. → `consistent_read_in_write_mode_does_nothing`

**Not tested, on purpose**
- Nested blocks in read mode raise sqlite3.OperationalError. (decided: unsupported, nothing nests it)

## ModelStore.get_header, ModelStore.set_header

**Behaviour**
- get_header sees uncommitted values, as json.loads gives them; default if missing. → `header_round_trips_through_commit`
- set_header(key, None) deletes the key, saved at commit. → `set_header_none_deletes_key`

**Raises**
- TypeError: a value that is not JSON; the old value stays. → `set_header_rejects_unsaveable_value`

## ModelStore.commit, ModelStore.close, ModelStore.closed

**Behaviour**
- After close the main file alone holds the whole run (no -wal/-shm). → `close_completes_the_file`
- Closing again does nothing; the due checks still answer. → `close_twice_and_due_checks_after_close`
- closed is False until close, then True; also True after a failed commit. → `close_twice_and_due_checks_after_close`, `failed_commit_rolls_back_and_closes`

**Edge cases**
- close works after an interrupt between COMMIT and BEGIN. → `close_after_interrupt_between_commit_and_begin`
- A refused resume (closed without changes) leaves a compacted file unchanged. → `resume_closed_without_changes_leaves_compacted_file_unchanged`
- Compacting waits for a reader; one that stays only gives a warning, and the file is complete. → `compacting_waits_for_a_reader`, `compacting_gives_up_with_a_warning`

**Raises**
- sqlite3.Error: a failed commit rolls back and closes; the file stays resumable. → `failed_commit_rolls_back_and_closes`
- RuntimeError: any use after a failed commit. → `failed_commit_rolls_back_and_closes`
- sqlite3.ProgrammingError: methods and views after close. → `closed_store_raises`

## Snapshot

**Behaviour**
- The rngs the evaluator saves replay the Python, NumPy and PyTorch streams. → `rng_round_trip`

**Not tested, on purpose**
- Its fields on their own. (covered) `save_snapshot_replaces_and_commits`
