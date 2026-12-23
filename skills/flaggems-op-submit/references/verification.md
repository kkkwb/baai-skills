# Verification: proving the change is real

Static checks passing is not evidence that the operator works. Four layers, each with saved output, on the **task commit** and with the **task worktree** on `PYTHONPATH`.

```text
1  ast.parse every changed .py          → syntax
2  check_init_exports (whole file)      → __all__ sorted/unique
3  real package import + hasattr sweep  → the module actually imports
4  sort_exports --check                 → same tooling as CI
```

Layer 3 is the one that catches what layers 1/2/4 miss. Real case: an upstream rename left `__init__.py` importing `ldl_factor` from a module that only defined `linalg_ldl_factor`. AST, exports and sorting were all green; `import flag_gems.runtime.backend._hygon.ops` raised `ImportError` immediately.

```bash
cd "$TASK_DIR"
PYTHONPATH="$TASK_DIR/src" "$PYTHON" - <<'PY'
import os, sys, flag_gems
expect = os.environ["TASK_DIR"] + "/src"
assert os.path.realpath(flag_gems.__file__).startswith(os.path.realpath(expect)), flag_gems.__file__
import importlib
mod = importlib.import_module("flag_gems.runtime.backend._hygon.ops")
print(mod.__file__)
PY
```

Never start the probe with `python -I/-E/-S` — they strip `PYTHONPATH` and you silently test the preinstalled copy.

## Registration proves dispatch only inside the context manager

`use_gems()` registers on `__enter__`. Dumping or calling outside it shows the unregistered state and looks identical to "my fix did nothing".

Three things must hold:

1. Real aten name resolves, and the overload exists:

   ```python
   def key_ok(k):
       base, _, ov = k.partition(".")
       if not hasattr(torch.ops.aten, base):
           return f"NO-OP({base})"
       ovs = getattr(torch.ops.aten, base).overloads()
       return "OK" if (ov or "default") in ovs else f"NO-OVERLOAD({ov} not in {ovs})"
   ```

   `hasattr(torch.ops.aten, "foo.out")` is always False and proves nothing.

2. Inside `with flag_gems.use_gems():`, `torch._C._dispatch_dump("aten::<name>")` shows a device-key entry.

3. The kernel is actually reached: replace the `_FULL_CONFIG` entry's function with a spy that keeps the tuple's remaining elements (`condition`, extra dispatch keys), call through `torch.ops.aten.<real name>`, and assert the spy fired.

   ```python
   real = getattr(importlib.import_module(f"flag_gems.ops.{OP}"), ATEN)
   calls = []
   def spy(*a, **k):
       calls.append(1); return real(*a, **k)
   flag_gems._FULL_CONFIG = tuple(
       (c[0], spy) + tuple(c[2:]) if isinstance(c, tuple) and c and c[0] == ATEN else c
       for c in flag_gems._FULL_CONFIG)
   with flag_gems.use_gems():
       torch.ops.aten.__getattr__(ATEN)(*args)
   assert calls
   ```

   `hits: 0` has three causes — registered under the wrong key, key correct but this input takes another path, or the probe ran outside the context. Distinguish before concluding.

Registration keys must match the real aten name. `conf/operators.yaml` `id:` drops a leading underscore; `for:` and the `_FULL_CONFIG` key keep it (`id: adaptive_avg_pool2d` / `for: _adaptive_avg_pool2d`). A two-element `("op", fn)` tuple registers on the backend device key — that is right for metadata-only ops and wrong for a CPU-callable one.

## Conflict resolution: content-level review, not "it merged"

`keep-both` and the sort tool guarantee syntax and order. They do **not** guarantee field or line completeness.

After any merge/rebase that touched a shared file:

1. Structural diff of the conflict file — every `conf/operators.yaml` key (`id/for/labels/kind/stages`) intact except ordering; every `__init__.py` symbol present.
2. Reproduce CI's own view: `derive_changed_operators.py --base <base> --head <head>` then `check_operators_yaml.py --operators '<that exact list>'`. An empty list only proves the script runs.
3. Registration consistency both ways: each operator source file ⇒ a yaml entry with the same id; each yaml `for:` ⇒ a `_FULL_CONFIG` entry.

Real failure: a `keep-both` merge dropped `kind`/`labels`/`stages` from yaml entries; local checks were green because they ran with `'[]'`, and CI caught it. A second case lost an entire yaml entry while `rule-check` stayed green, because `derive` infers ids from source-file paths.

Set comparison beats reading a 600-line diff:

```python
def ids(ref):
    out = subprocess.run(["git","show",f"{ref}:conf/operators.yaml"],
                         capture_output=True, text=True).stdout
    return {o["id"] for o in yaml.safe_load(out)["ops"]}
assert not (ids("master") - ids("HEAD"))          # nothing deleted
assert ids("HEAD") - ids("master") == {OP_ID}     # only ours added
```

For a new-operator PR, `git diff --shortstat master` should show zero deletions. Large diffs made entirely of reordering are churn from an old base, not work.

## Removing unrelated churn by rebuilding from master

Do not hand-revert churn; that is how fields get lost again.

```bash
# 1. confirm master is idempotent for the tool
git checkout master -- conf/operators.yaml && "$PYTHON" tools/ci_checks/sort_exports.py --fix
git status --porcelain                     # must be empty; otherwise diagnose separately
# 2. take the volatile files wholesale from master
git checkout master -- conf/operators.yaml src/flag_gems/__init__.py
# 3. re-insert only this operator's entries (real aten names; assert labels/kind/stages)
# 4. normalize and confirm idempotence
"$PYTHON" tools/ci_checks/sort_exports.py --fix && git status --porcelain
# 5. assert no deletions
git diff --shortstat master
```

## Envelope: the false red/green sources

- **Fetch failures.** `subprocess.run(capture_output=True)` returns 0 with empty stdout for a failed fetch. Assert the return code and print stderr, or "fetch failed" becomes "branch is empty" becomes "defect is gone".
- **Directory pollution.** A stray `platform.py` in `/tmp` breaks `import torch`. Run probes from a dedicated directory by absolute path.
- **Wrong interpreter.** Tool envs may lack isort/black/flake8. Take flake8 args from `.pre-commit-config.yaml` (`--ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120`); never defaults.
- **Empty operator list.** `--operators` with an unquoted list validates zero operators and exits 0. Assert stdout reports the expected count.
- **Parsing benchmark tables.** Parse only rows starting `SUCCESS/FAILED/ERROR`; a missing number is a failure, not 0.
- **Stale env.** A replaced test command invalidates the old log. Never rename an old result onto a new SHA.
