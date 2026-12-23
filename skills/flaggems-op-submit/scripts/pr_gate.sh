#!/bin/sh
# pr_gate.sh — CI-4 串行发布门禁
#
# 用法: scripts/pr_gate.sh <PR号> [--repo OWNER/REPO] [--sha <期望的 head SHA>]
#
# 退出码:
#   0  required 全绿且绑定当前 head -> CI 子检查通过，其他门禁仍适用
#   1  有检查失败 / 被取消 / 需要人工处理        -> 阻塞
#   2  required 未跑完，或 API 失败、无法判定    -> 阻塞（unknown 不等于通过）
#   3  参数错误 / 找不到 token
#
# required 默认: code-style rule-check-required unittest-required
#   (triage 只做打标, 默认不参与放行; 需要时用 --require 追加)
# 注意: unittest-required 把 skipped 当通过, 它绿不代表 python-op 真跑了 —
#   本脚本只判 CI 结论, 算子测试是否实际执行必须另外核对 (见 main-repo-ci.md).
# 显式忽略的 SKIPPED 可选作业: build-doc cpp-op python-op examples backend-tests alpha-ops
# preprocess 的 CANCELLED 在 required 全绿时放过（记入账本），否则仍是阻塞信号。
#
# 凭据从 GitHub credential store 读取,绝不打印. 只发 GET.

set -u

REPO="flagos-ai/FlagGems"
EXPECT_SHA=""
REQUIRED_OVERRIDE=""
PR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --sha)  EXPECT_SHA="$2"; shift 2 ;;
    --require) REQUIRED_OVERRIDE="$2"; shift 2 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) PR="$1"; shift ;;
  esac
done

if [ -z "$PR" ]; then
  echo "usage: $0 <PR号> [--repo OWNER/REPO] [--sha <head SHA>] [--require \"check ...\"]" >&2
  exit 3
fi

CRED="${GH_CREDENTIAL_FILE:-/root/.git-credentials-flaggems}"
if [ ! -r "$CRED" ]; then
  echo "GATE=unknown (credential file not readable: $CRED)" >&2
  exit 3
fi

TOKEN=$(python3 - "$CRED" <<'PY'
import sys, urllib.parse
for line in open(sys.argv[1], encoding="utf-8"):
    p = urllib.parse.urlsplit(line.strip())
    if p.scheme == "https" and p.hostname == "github.com" and p.password:
        print(urllib.parse.unquote(p.password))
        break
PY
)
if [ -z "$TOKEN" ]; then
  echo "GATE=unknown (no token resolved)" >&2
  exit 3
fi

api() {
  curl -sS --max-time 30 -H "Authorization: token $TOKEN" \
       -H "Accept: application/vnd.github+json" "https://api.github.com$1"
}

PR_JSON=$(api "/repos/$REPO/pulls/$PR") || {
  echo "GATE=unknown (pull request API unreachable)" >&2; exit 2; }

HEAD_SHA=$(printf '%s' "$PR_JSON" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("head",{}).get("sha",""))' 2>/dev/null)
STATE=$(printf '%s' "$PR_JSON"  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("state",""))' 2>/dev/null)
MERGED=$(printf '%s' "$PR_JSON" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("merged",False))' 2>/dev/null)

if [ -z "$HEAD_SHA" ]; then
  echo "GATE=unknown (could not read head sha from PR $PR)" >&2
  exit 2
fi

echo "PR=#$PR repo=$REPO state=$STATE merged=$MERGED head=$HEAD_SHA"

if [ -n "$EXPECT_SHA" ] && [ "$HEAD_SHA" != "$EXPECT_SHA" ]; then
  echo "GATE=red  PR head ($HEAD_SHA) != expected ($EXPECT_SHA)"
  exit 1
fi

# 合并/关闭的 PR 不再需要门禁放行,但也绝不算"通过"
if [ "$STATE" != "open" ]; then
  echo "GATE=closed (#$PR is not open; nothing to gate, but this is NOT a pass)"
  exit 1
fi

RUNS=$(api "/repos/$REPO/commits/$HEAD_SHA/check-runs?per_page=100&filter=latest") || {
  echo "GATE=unknown (check-runs API unreachable)" >&2; exit 2; }

# 注意: 不能写成 `printf ... | python3 - <<'PY'` —— 管道和 heredoc 都重定向
# stdin, heredoc 后生效, python 的 sys.stdin 会被掏空, 得到假的 "empty payload"。
# 数据走临时文件, 脚本走 heredoc。
RUNS_TMP=$(mktemp "${TMPDIR:-/tmp}/pr_gate.XXXXXX") || {
  echo "GATE=unknown (cannot create temp file)" >&2; exit 2; }
trap 'rm -f "$RUNS_TMP"' EXIT HUP INT TERM
printf '%s' "$RUNS" > "$RUNS_TMP"

python3 - "$HEAD_SHA" "$RUNS_TMP" "${REQUIRED_OVERRIDE:-}" <<'PY'
import json, sys

head = sys.argv[1]
payload_path = sys.argv[2]
REQUIRED = (sys.argv[3].split() if len(sys.argv) > 3 and sys.argv[3].strip()
            else ["code-style", "rule-check-required", "unittest-required"])
IGNORED  = {"build-doc", "cpp-op", "python-op", "examples",
            "backend-tests", "alpha-ops"}

try:
    with open(payload_path, encoding="utf-8") as fh:
        data = json.load(fh)
except Exception as e:
    print("GATE=unknown (bad check-runs payload: %s)" % e)
    sys.exit(2)

runs = data.get("check_runs", [])
if not runs:
    print("GATE=unknown (no check-runs reported yet)")
    sys.exit(2)

by_name = {}
for r in runs:
    name = r.get("name", "")
    # 只认绑定当前 head 的 run
    if r.get("head_sha") and r["head_sha"] != head:
        continue
    by_name.setdefault(name, []).append(r)

def worst(rs):
    """任一非 success 的结论都胜出;全 success 才算 success。"""
    bad = [r for r in rs if r.get("conclusion") != "success"]
    if not bad:
        return "success", None
    # 优先报没有结论的(还在跑)
    for r in bad:
        if r.get("status") != "completed":
            return "pending", r
    return "bad", bad[0]

blocking, pending, missing = [], [], []
for name in REQUIRED:
    if name not in by_name:
        missing.append(name)
        continue
    verdict, run = worst(by_name[name])
    if verdict == "pending":
        pending.append(name)
    elif verdict == "bad":
        blocking.append("%s=%s" % (name, run.get("conclusion")))

# 其余作业:只在结论是硬失败时告警,skipped/neutral 不影响放行
warn = []
for name, rs in by_name.items():
    if name in REQUIRED or name in IGNORED:
        continue
    for r in rs:
        c = r.get("conclusion")
        if name == "preprocess" and c in ("cancelled", "skipped"):
            continue
        if c in ("failure", "timed_out", "action_required", "startup_failure"):
            warn.append("%s=%s" % (name, c))

for name, rs in sorted(by_name.items()):
    tag = "*" if name in REQUIRED else " "
    for r in rs:
        print("  %s %-22s %-12s %s" % (tag, name, r.get("status"), r.get("conclusion")))

if missing:
    print("GATE=unknown missing required check(s): %s" % ", ".join(missing))
    sys.exit(2)
if blocking:
    print("GATE=red  %s" % ", ".join(blocking))
    if pending:
        print("       (still running: %s)" % ", ".join(pending))
    sys.exit(1)
if pending:
    print("GATE=pending still running: %s" % ", ".join(pending))
    sys.exit(2)

if warn:
    print("GATE=green (non-required failures present, review before merging: %s)" % ", ".join(warn))
    print("GATE=ok  required %d/%d success on %s -> CI checks passed; mergeability and publication gates still apply"
          % (len(REQUIRED), len(REQUIRED), head[:12]))
    print("NOTE: unittest-required counts skipped as pass; confirm python-op actually ran for this operator.")
    sys.exit(0)

print("GATE=ok  required %d/%d success on %s -> CI checks passed; mergeability and publication gates still apply"
      % (len(REQUIRED), len(REQUIRED), head[:12]))
print("NOTE: unittest-required counts skipped as pass; confirm python-op actually ran for this operator.")
sys.exit(0)
PY
