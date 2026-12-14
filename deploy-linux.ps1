param(
    [Parameter(Mandatory = $true)]
    [string]$Target,
    [string]$SshConfig = (Join-Path $env:USERPROFILE '.ssh\config'),
    [ValidatePattern('\A([a-zA-Z0-9_][a-zA-Z0-9_.-]*\$?)?\z')]
    [string]$MediaGroup = '',
    [string]$Ref = 'HEAD',
    [switch]$AllowDirty
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$ReleaseId = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
$BundleName = "qq-bot-$ReleaseId.tar"
$ScriptName = "deploy-$ReleaseId.sh"
$Bundle = Join-Path ([IO.Path]::GetTempPath()) $BundleName
$TempScript = Join-Path ([IO.Path]::GetTempPath()) $ScriptName
$PackagePaths = @(
    'run.py', 'requirements.txt', 'pytest.ini', 'README.md', 'AGENTS.md', '.env.example',
    'voice_refs.example.json', 'deploy-linux.ps1', 'src', 'tests'
)

$RemoteScript = @'
#!/usr/bin/env bash
set +x
set -euo pipefail
umask 077

RELEASE_ID="__RELEASE_ID__"
COMMIT_SHA="__COMMIT_SHA__"
MEDIA_GROUP='__MEDIA_GROUP__'
INCOMING="$HOME/incoming/qq-bot"
BUNDLE="$INCOMING/__BUNDLE__"
BASE="$HOME/deployments/qq-bot"
SHARED="$BASE/shared"
CURRENT="$BASE/current"
VENV="$BASE/venv"
CANDIDATE="$BASE/stage-$RELEASE_ID"
SERVICE=qq-bot.service

die() {
  printf '%s\n' "$*" >&2
  exit 1
}

exec 9>"$BASE/.deploy.lock"
flock -x 9
command -v python3 >/dev/null || die "python3 >= 3.10 is required."
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' ||
  die "python3 >= 3.10 is required."

systemctl --user cat "$SERVICE" >/dev/null ||
  die "Install the qq-bot.service user unit before deploying."
WORKDIR="$(systemctl --user show "$SERVICE" --property=WorkingDirectory --value)"
EXEC_START="$(systemctl --user show "$SERVICE" --property=ExecStart --value)"
[[ "${WORKDIR%/}" == "$CURRENT" ]] ||
  die "Set qq-bot.service WorkingDirectory=$CURRENT and run systemctl --user daemon-reload."

invalid_exec_start() {
  die "Set qq-bot.service ExecStart to $CURRENT/venv/bin/python $CURRENT/run.py and run systemctl --user daemon-reload."
}

# Check the effective command after drop-ins, including a relative run.py
# resolved through the verified WorkingDirectory.
EXEC_START_FORMAT='^\{ path=([^ ]+) ; argv\[\]=(.+) ; ignore_errors=[^{}]*\}$'
[[ "$EXEC_START" =~ $EXEC_START_FORMAT ]] || invalid_exec_start
EXECUTABLE="${BASH_REMATCH[1]}"
ARGS="${BASH_REMATCH[2]}"
[[ "$ARGS" == "$EXECUTABLE "* ]] || invalid_exec_start
ARGS="${ARGS#"$EXECUTABLE "}"
PYTHON_FLAGS='^-[BEIsSu]+$'
while [[ "${ARGS%% *}" =~ $PYTHON_FLAGS && "$ARGS" == *' '* ]]; do
  ARGS="${ARGS#* }"
done
case "${ARGS%% *}" in
  "$CURRENT/run.py"|run.py|./run.py) ;;
  *) invalid_exec_start ;;
esac
[[ "${EXECUTABLE##*/}" =~ ^python(3(\.[0-9]+)?)?$ ]] || invalid_exec_start
USE_LEGACY_VENV=0
case "${EXECUTABLE%/*}" in
  "$CURRENT/venv/bin") ;;
  "$VENV/bin") USE_LEGACY_VENV=1 ;;
  *) invalid_exec_start ;;
esac

[[ -f "$SHARED/.env" && -r "$SHARED/.env" ]] || die "shared/.env must exist and be readable."
[[ -d "$SHARED/data" && -w "$SHARED/data" && -x "$SHARED/data" ]] ||
  die "shared/data must exist and allow writing and traversal."

# Save literal targets to preserve relative links when swapping them back.
[[ -L "$CURRENT" && -d "$CURRENT" && -f "$CURRENT/run.py" && -x "$EXECUTABLE" ]] ||
  die "A working current symlink and old service interpreter are required for rollback."
OLD_CURRENT="$(readlink -- "$CURRENT")"
OLD_VENV=
LEGACY_BACKUP=
if (( USE_LEGACY_VENV )); then
  if [[ -L "$VENV" && -d "$VENV" ]]; then
    OLD_VENV="$(readlink -- "$VENV")"
  elif [[ -d "$VENV" ]]; then
    LEGACY_BACKUP="$BASE/venv-legacy-$RELEASE_ID"
    [[ ! -e "$LEGACY_BACKUP" && ! -L "$LEGACY_BACKUP" ]] ||
      die "Legacy venv backup path already exists."
    python3 -c 'import ctypes; ctypes.CDLL(None).renameat2' 2>/dev/null ||
      die "Atomic legacy venv recovery requires renameat2."
  else
    die "Cannot save the existing service venv for rollback."
  fi
fi

ACTUAL_SHA="$(sha256sum "$BUNDLE")"
[[ "${ACTUAL_SHA%% *}" == "__SHA__" ]] || die "Source bundle SHA256 mismatch."
mkdir -m 0700 -- "$CANDIDATE"
tar -xf "$BUNDLE" -C "$CANDIDATE"
printf '%s\n' "$RELEASE_ID" > "$CANDIDATE/.release_id"
printf '%s\n' "$COMMIT_SHA" > "$CANDIDATE/.commit_sha"
python3 -m venv "$CANDIDATE/venv"
PYTHON="$CANDIDATE/venv/bin/python"
[[ -x "$CANDIDATE/venv/bin/${EXECUTABLE##*/}" ]] ||
  die "The candidate venv does not provide the interpreter configured in ExecStart."
"$PYTHON" -m pip install -q -r "$CANDIDATE/requirements.txt" pytest
(cd "$CANDIDATE" && "$CANDIDATE/venv/bin/python" -m pytest -q)

media_dirs=("$SHARED/data/outbox" "$SHARED/data/stickers")
for dir in "${media_dirs[@]}"; do
  [[ ! -L "$dir" ]] || die "Media directory must not be a symlink: $dir"
  mkdir -p -- "$dir"
done
if [[ -n "$MEDIA_GROUP" ]]; then
  # Existing category directories must also pass down the media group.
  for dir in "$SHARED/data/stickers/"*/; do
    dir="${dir%/}"
    if [[ -d "$dir" && ! -L "$dir" ]]; then
      media_dirs+=("$dir")
    fi
  done
  chgrp -- "$MEDIA_GROUP" "${media_dirs[@]}"
  chmod -- 2750 "${media_dirs[@]}"
else
  # GNU chmod preserves a directory's setgid bit unless explicitly cleared.
  chmod -- 00750 "${media_dirs[@]}"
fi
[[ ! -e "$CANDIDATE/.env" && ! -L "$CANDIDATE/.env" ]] || die "Unexpected .env in candidate release."
[[ ! -e "$CANDIDATE/data" && ! -L "$CANDIDATE/data" ]] || die "Unexpected data path in candidate release."
ln -sT -- "$SHARED/.env" "$CANDIDATE/.env"
ln -sT -- "$SHARED/data" "$CANDIDATE/data"

check_health() {
  "$PYTHON" - "$SHARED/.env" "$RELEASE_ID" <<'PY_HEALTH'
import json
import logging
import subprocess
import sys
import time

from dotenv import dotenv_values


def admin_config(path):
    logging.getLogger("dotenv.main").disabled = True
    settings = dotenv_values(path, encoding="utf-8")
    host = (settings.get("ADMIN_HOST") or "").strip() or "127.0.0.1"
    host = {"0.0.0.0": "127.0.0.1", "::": "[::1]", "::1": "[::1]"}.get(host, host)
    if host not in {"127.0.0.1", "localhost", "[::1]"}:
        raise ValueError("invalid host")
    port = int((settings.get("ADMIN_PORT") or "").strip() or 8787)
    if not 1 <= port <= 65535:
        raise ValueError("invalid port")
    token = (settings.get("ADMIN_TOKEN") or "").strip()
    if any(ord(char) < 32 or ord(char) == 127 for char in token):
        raise ValueError("invalid token")
    return f"http://{host}:{port}", token


def get_json(url, timeout, token=""):
    args = [
        "curl", "--disable", "--silent", "--noproxy", "*", "--globoff",
        "--max-time", f"{timeout:.3f}", "--write-out", "\n%{http_code}",
    ]
    config = ""
    if token:
        args.extend(["-K", "-"])
        config = "header = " + json.dumps("Authorization: Bearer " + token, ensure_ascii=False) + "\n"
    try:
        result = subprocess.run(
            [*args, url], input=config.encode("utf-8"), stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=timeout, check=False,
        )
        body, _, status = result.stdout.rpartition(b"\n")
        if result.returncode == 0 and status == b"200":
            return json.loads(body)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None


def verify_release(base_url, token, release_id):
    deadline = time.monotonic() + 20
    while (remaining := deadline - time.monotonic()) >= 0.001:
        health = get_json(base_url + "/healthz", min(3, remaining))
        if isinstance(health, dict) and health.get("release_id") == release_id:
            break
        time.sleep(max(0, min(1, deadline - time.monotonic())))
    else:
        sys.exit("Health check failed: /healthz did not return HTTP 200 with the expected release ID.")

    if token:
        status = get_json(base_url + "/api/status", 3, token)
        session = status.get("session") if isinstance(status, dict) else None
        if not isinstance(session, dict):
            sys.exit("Health check failed: authenticated /api/status did not return HTTP 200 with a session.")
        print(f"OneBot connected={session.get('connected') is True} authorized={session.get('authorized') is True}")


if __name__ == "__main__":
    try:
        base_url, token = admin_config(sys.argv[1])
    except (OSError, ValueError):
        sys.exit("Invalid shared admin settings.")
    verify_release(base_url, token, sys.argv[2])
PY_HEALTH
}

atomic_link() {
  local target="$1" link="$2" pending="$2.next-$RELEASE_ID"
  ln -s -- "$target" "$pending" || return 1
  if ! mv -Tf -- "$pending" "$link"; then
    rm -f -- "$pending"
    return 1
  fi
}

exchange_paths() {
  # Linux renameat2 can atomically swap paths of different types.
  python3 - "$1" "$2" <<'PY_EXCHANGE'
import ctypes
import os
import sys

renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
at_fdcwd, rename_exchange = -100, 2
if renameat2(at_fdcwd, os.fsencode(sys.argv[1]), at_fdcwd, os.fsencode(sys.argv[2]), rename_exchange):
    error = ctypes.get_errno()
    raise OSError(error, os.strerror(error))
PY_EXCHANGE
}

prune_releases() {
  local LC_ALL=C live previous path resolved i index=0
  local -a releases=()
  live="$(readlink -f -- "$CURRENT")" || return 1
  if [[ "$OLD_CURRENT" == /* ]]; then
    previous="$(readlink -f -- "$OLD_CURRENT")" || return 1
  else
    previous="$(readlink -f -- "$BASE/$OLD_CURRENT")" || return 1
  fi
  [[ -d "$live" && -d "$previous" ]] || return 1

  # Stage names sort chronologically. Ignore other directories and symlinks.
  for path in "$BASE"/stage-*; do
    [[ -d "$path" && ! -L "$path" ]] || continue
    [[ "${path##*/}" =~ ^stage-[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$ ]] || continue
    releases+=("$path")
  done
  for ((i=${#releases[@]}-1; i>=0; i--)); do
    path="${releases[i]}"
    if (( index >= 5 )); then
      resolved="$(readlink -f -- "$path")" || return 1
      if [[ "$live/" != "$resolved/"* && "$previous/" != "$resolved/"* ]]; then
        rm -rf --one-file-system -- "$path" || return 1
      fi
    fi
    index=$((index + 1))
  done
}

rollback() {
  local release_status=$? restored=1
  trap - EXIT
  trap '' HUP INT TERM
  printf 'Release %s failed (exit %s); restoring the previous deployment.\n' "$RELEASE_ID" "$release_status" >&2
  atomic_link "$OLD_CURRENT" "$CURRENT" || { restored=0; printf 'Could not restore current.\n' >&2; }
  if [[ -n "$OLD_VENV" ]]; then
    atomic_link "$OLD_VENV" "$VENV" || { restored=0; printf 'Could not restore the venv symlink.\n' >&2; }
  elif [[ -n "$LEGACY_BACKUP" ]]; then
    if [[ -d "$LEGACY_BACKUP" && ! -L "$LEGACY_BACKUP" ]]; then
      exchange_paths "$LEGACY_BACKUP" "$VENV" ||
        { restored=0; printf 'Could not restore the legacy venv directory.\n' >&2; }
    fi
    if [[ -L "$LEGACY_BACKUP" ]]; then
      rm -f -- "$LEGACY_BACKUP" || printf 'Could not remove the temporary venv link.\n' >&2
    fi
  fi
  if (( restored )) && systemctl --user restart "$SERVICE" && systemctl --user is-active --quiet "$SERVICE"; then
    printf 'Rollback succeeded: current=%s and %s is active.\n' "$OLD_CURRENT" "$SERVICE" >&2
  else
    printf 'Rollback failed: could not restore the previous deployment and verify the service is active.\n' >&2
  fi
  exit 1
}

trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
trap rollback EXIT
atomic_link "$CANDIDATE" "$CURRENT"
if (( USE_LEGACY_VENV )); then
  if [[ -n "$LEGACY_BACKUP" ]]; then
    ln -s -- "$CANDIDATE/venv" "$LEGACY_BACKUP"
    exchange_paths "$LEGACY_BACKUP" "$VENV"
  else
    atomic_link "$CANDIDATE/venv" "$VENV"
  fi
fi
systemctl --user restart "$SERVICE"
systemctl --user is-active --quiet "$SERVICE"
check_health
systemctl --user is-active --quiet "$SERVICE"
trap - EXIT HUP INT TERM
printf 'Release %s is healthy. Previous current=%s; new current=%s\n' "$RELEASE_ID" "$OLD_CURRENT" "$CANDIDATE"
prune_releases || printf 'Warning: could not remove all old releases.\n' >&2
find "$INCOMING" -maxdepth 1 -type f -mmin +10080 \( -name '*.tar' -o -name 'deploy-*.sh' \) -delete ||
  printf 'Warning: could not remove all expired upload files.\n' >&2
'@

try {
    if ($AllowDirty) {
        if ($Ref -ne 'HEAD') { Write-Warning '-AllowDirty packages the worktree and ignores -Ref.' }
        $CommitSha = 'dirty'
        tar.exe --exclude='__pycache__' --exclude='*.pyc' -cf $Bundle @PackagePaths
    }
    else {
        $Changes = git status --porcelain --untracked-files=normal -- . ':(exclude,top).env' ':(exclude,top)data' ':(exclude,top).pytest_cache'
        if ($LASTEXITCODE -ne 0) { throw 'Could not read Git worktree status' }
        if ($Changes) { throw 'The Git worktree has uncommitted changes. Commit them first or pass -AllowDirty explicitly.' }

        $CommitSha = git rev-parse --verify --end-of-options "${Ref}^{commit}"
        if ($LASTEXITCODE -ne 0) { throw "Could not resolve Git commit for ref '$Ref'" }
        git archive --format=tar --output $Bundle $CommitSha -- @PackagePaths
    }
    if ($LASTEXITCODE -ne 0) { throw 'Packaging failed' }

    $Sha = (Get-FileHash -Algorithm SHA256 -LiteralPath $Bundle).Hash.ToLowerInvariant()
    Write-Host "Bundle: $BundleName"
    Write-Host "Source: $CommitSha"
    Write-Host "SHA256: $Sha"
    $RemoteScript = $RemoteScript.Replace('__BUNDLE__', $BundleName).Replace('__SHA__', $Sha).Replace('__RELEASE_ID__', $ReleaseId).Replace('__MEDIA_GROUP__', $MediaGroup).Replace('__COMMIT_SHA__', $CommitSha)
    [IO.File]::WriteAllText($TempScript, ($RemoteScript -replace '\r\n?', [string][char]10) + [char]10, [Text.UTF8Encoding]::new($false))

    ssh -F $SshConfig -o BatchMode=yes -o ClearAllForwardings=yes $Target 'umask 077; mkdir -p ~/incoming/qq-bot && chmod 0700 ~/incoming/qq-bot'
    if ($LASTEXITCODE -ne 0) { throw 'Failed to prepare remote upload directory' }

    scp -F $SshConfig -o BatchMode=yes -o ConnectTimeout=10 $Bundle $TempScript "${Target}:incoming/qq-bot/"
    if ($LASTEXITCODE -ne 0) { throw 'Failed to upload release files' }

    ssh -F $SshConfig -o BatchMode=yes -o ClearAllForwardings=yes $Target "bash ~/incoming/qq-bot/$ScriptName"
    if ($LASTEXITCODE -ne 0) { throw 'Remote deployment failed' }
}
finally {
    Remove-Item -LiteralPath $Bundle, $TempScript -Force -ErrorAction SilentlyContinue
}
