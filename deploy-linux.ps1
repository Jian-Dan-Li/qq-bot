param(
    [Parameter(Mandatory = $true)]
    [string]$Target,
    [string]$SshConfig = (Join-Path $env:USERPROFILE '.ssh\config')
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$BundleName = 'qq-bot-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.tar'
$Bundle = Join-Path ([IO.Path]::GetTempPath()) $BundleName

tar.exe --exclude='__pycache__' --exclude='*.pyc' -cf $Bundle run.py requirements.txt pytest.ini README.md .env.example src tests
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed' }

$Sha = (Get-FileHash -Algorithm SHA256 -LiteralPath $Bundle).Hash.ToLower()
Write-Host "Bundle: $BundleName"
Write-Host "SHA256: $Sha"

ssh -F $SshConfig -o BatchMode=yes -o ClearAllForwardings=yes $Target 'mkdir -p -m 700 ~/incoming/qq-bot ~/deployments/qq-bot/shared/data/outbox'
if ($LASTEXITCODE -ne 0) { throw 'Failed to prepare remote directories' }

scp -F $SshConfig -o BatchMode=yes -o ConnectTimeout=10 $Bundle "${Target}:incoming/qq-bot/"
if ($LASTEXITCODE -ne 0) { throw 'Failed to upload source bundle' }

$RemoteScript = @'
#!/usr/bin/env bash
set -euo pipefail
BUNDLE="$HOME/incoming/qq-bot/__BUNDLE__"
EXPECTED_SHA="__SHA__"
ACTUAL_SHA="$(sha256sum "$BUNDLE" | awk '{print $1}')"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  echo "SHA256 mismatch: expected=$EXPECTED_SHA actual=$ACTUAL_SHA" >&2
  exit 1
fi
BASE="$HOME/deployments/qq-bot"
CANDIDATE="$(mktemp -d "$BASE/stage-XXXXXX")"
tar -xf "$BUNDLE" -C "$CANDIDATE"
ln -sfn "$BASE/shared/.env" "$CANDIDATE/.env"
ln -sfn "$BASE/shared/data" "$CANDIDATE/data"
if [ ! -x "$BASE/venv/bin/python" ]; then
  python3 -m venv "$BASE/venv"
fi
"$BASE/venv/bin/pip" install -r "$CANDIDATE/requirements.txt" pytest -q
(cd "$CANDIDATE" && "$BASE/venv/bin/python" -m pytest -q)
CURRENT="$BASE/current"
OLD="$(readlink -f "$CURRENT" 2>/dev/null || true)"
ln -s "$CANDIDATE" "$CURRENT.next-$$"
mv -Tf -- "$CURRENT.next-$$" "$CURRENT"
systemctl --user restart qq-bot.service
sleep 2
systemctl --user is-active qq-bot.service
curl -fsS -o /dev/null -w 'ADMIN_HTTP=%{http_code}\n' http://127.0.0.1:8787/
echo "OLD=$OLD"
echo "NEW=$CANDIDATE"
'@
$RemoteScript = $RemoteScript.Replace('__BUNDLE__', $BundleName).Replace('__SHA__', $Sha)

$TempScript = Join-Path ([IO.Path]::GetTempPath()) "deploy-$BundleName.sh"
[IO.File]::WriteAllText($TempScript, $RemoteScript.Replace("`r", ""), [Text.UTF8Encoding]::new($false))
scp -F $SshConfig -o BatchMode=yes -o ConnectTimeout=10 $TempScript "${Target}:incoming/qq-bot/deploy-latest.sh"
if ($LASTEXITCODE -ne 0) { throw 'Failed to upload remote deploy script' }

ssh -F $SshConfig -o BatchMode=yes -o ClearAllForwardings=yes $Target 'bash ~/incoming/qq-bot/deploy-latest.sh'
if ($LASTEXITCODE -ne 0) { throw 'Remote deployment failed' }
