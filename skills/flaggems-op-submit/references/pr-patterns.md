# Observed PR patterns (checked 2026-10-23)

Sampled through the GitHub REST API against the **main** repository. This is observed practice, not a repository rule; conventions age.

| PR | Base | Work | Changed files |
|---|---|---|---|
| [#7616 _make_per_tensor_quantized_tensor](https://github.com/flagos-ai/FlagGems/pull/7616) | master | New operator, KernelGen/Nvidia | 6 files: `src/flag_gems/ops/<op>.py`, `src/flag_gems/ops/__init__.py`, `src/flag_gems/__init__.py`, `tests/test_<op>.py`, `benchmark/test_<op>.py`, `conf/operators.yaml`; +591/−0 |
| [#7614 make_per_tensor_quantized_tensor](https://github.com/flagos-ai/FlagGems/pull/7614) | master | New operator, same family | Same 6-file shape |
| [#7612 sym_constrain_range_for_size](https://github.com/flagos-ai/FlagGems/pull/7612) | master | New operator, KernelGen/Nvidia | Same 6-file shape |
| [#7561 _foreach perf](https://github.com/flagos-ai/FlagGems/pull/7561) | master | Existing-operator perf tuning | Implementation modules, helper, tests; +4100/−313 |
| [#7610 frexp](https://github.com/flagos-ai/FlagGems/pull/7610) | master | Kunlunxin backend fix | Backend scope |
| [#5557 Hygon](https://github.com/flagos-ai/FlagGems/pull/5557), [#5556 MThreads](https://github.com/flagos-ai/FlagGems/pull/5556), [#5558 Iluvatar](https://github.com/flagos-ai/FlagGems/pull/5558), [#5559 MetaX](https://github.com/flagos-ai/FlagGems/pull/5559), [#5560 T-Head](https://github.com/flagos-ai/FlagGems/pull/5560) | master | Vendor backend migration | Backend implementation + backend `ops/__init__.py` (2 files) |

Facts worth keeping:

- **All open PRs sample base `master`.** Nothing current targets `infra-ci`; the Experimental repository is retired.
- New operators on the main repo follow the same six-file integration as the old intake. A two-file backend-specialization diff is not a template for omitting test/benchmark/metadata.
- A new-operator diff should be additions only. Deletions in a new-operator PR are churn or damage — see the rebuild procedure in [verification.md](verification.md).
- Vendor backend migrations keep the original authors as separate commits; a single squashed commit from the migrator is a different (worse) deliverable.

Backend directory map on the main repo — `src/flag_gems/runtime/backend/`:

| Chip | Directory | Example |
|---|---|---|
| Iluvatar 天数 | `_iluvatar/` | #5558 |
| Hygon 海光 | `_hygon/` | #5557 |
| MetaX 沐曦 | `_metax/` | #5559 |
| MThreads 摩尔线程 | `_mthreads/` | #5556 |
| T-Head 平头哥 | `_thead/` | #5560 |
| Ascend 昇腾 | `_ascend/` | check current tree |
| Kunlunxin 昆仑芯 | `_kunlunxin/` | check current tree |
| Enflame 燧原 | `_enflame/` | check current tree |

The map shows where code goes; it does not prove this run's code, authors or CI are correct.
