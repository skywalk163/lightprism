#!/bin/sh
# 把 main 推到各远端并逐个复核。
# 用法：sh scripts/push-all.sh [branch]
#      SKIP_OPENI=1 sh scripts/push-all.sh     # 没配 OpenI token 时跳过第四远端
# 复核方式按 lightharness 的教训：**不信 `git push | tail`**，逐远端 ls-remote 比对 SHA。
set -eu
BRANCH="${1:-main}"
LOCAL=$(git rev-parse "$BRANCH")

# origin/github/gitcode 是必备三远端；openi 存在才推（训练任务要从它挂代码）。
REMOTES="origin github gitcode"
if [ "${SKIP_OPENI:-0}" != "1" ] && git remote get-url openi >/dev/null 2>&1; then
    REMOTES="$REMOTES openi"
fi

for remote in $REMOTES; do
    echo "== push $remote ($BRANCH)"
    git push "$remote" "$BRANCH"
done

echo
echo "== 复核（local $LOCAL）"
fail=0
for remote in $REMOTES; do
    remote_sha=$(git ls-remote "$remote" "refs/heads/$BRANCH" 2>/dev/null | awk '{print $1}')
    if [ "$remote_sha" = "$LOCAL" ]; then
        echo "  ✅ $remote $remote_sha"
    else
        echo "  ❌ $remote ${remote_sha:-<missing>}"
        fail=1
    fi
done
exit "$fail"
