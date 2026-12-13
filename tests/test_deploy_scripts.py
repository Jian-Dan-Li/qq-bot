from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from qq_voice_bridge import admin_server


ROOT = Path(__file__).resolve().parents[1]


def read_script(name: str) -> tuple[str, str]:
    powershell = (ROOT / name).read_text(encoding="utf-8-sig")
    bash = powershell.split("$RemoteScript = @'\n", 1)[1].split("\n'@", 1)[0]
    return powershell, bash


def test_local_shortcuts_use_same_release_workflow() -> None:
    linux, linux_bash = read_script("deploy-linux.ps1")
    for path in ROOT.glob("deploy-*.ps1"):
        if path.name == "deploy-linux.ps1" or not path.is_file() or path.is_symlink():
            continue
        alias = path.stem.removeprefix("deploy-")
        local, bash = read_script(path.name)
        assert f"$Target = '{alias}'" in local
        assert bash == linux_bash
        assert local.split("$ErrorActionPreference", 1)[1] == linux.split("$ErrorActionPreference", 1)[1]


def test_release_source_is_pinned_or_explicitly_dirty() -> None:
    powershell, bash = read_script("deploy-linux.ps1")
    assert "[string]$Ref = 'HEAD'" in powershell
    assert "[switch]$AllowDirty" in powershell
    assert "git status --porcelain" in powershell
    assert "git rev-parse --verify --end-of-options" in powershell
    assert "git archive --format=tar" in powershell
    assert "$CommitSha -- @PackagePaths" in powershell
    assert "tar.exe" in powershell and "@PackagePaths" in powershell.split("tar.exe", 1)[1]
    assert "'voice_refs.example.json'" in powershell
    assert "'AGENTS.md'" in powershell
    assert "'src', 'tests'" in powershell
    assert "$CommitSha = 'dirty'" in powershell
    assert 'printf \'%s\\n\' "$COMMIT_SHA" > "$CANDIDATE/.commit_sha"' in bash
    assert "finally {" in powershell
    assert "Remove-Item -LiteralPath $Bundle, $TempScript" in powershell


def test_release_cleanup_is_after_health_check_and_protects_both_targets() -> None:
    _, bash = read_script("deploy-linux.ps1")
    cleanup = bash.split("prune_releases() {\n", 1)[1].split("\n}\n", 1)[0]
    assert 'readlink -f -- "$CURRENT"' in cleanup
    assert 'readlink -f -- "$BASE/$OLD_CURRENT"' in cleanup
    assert 'readlink -f -- "$OLD_CURRENT"' in cleanup
    assert '[[ "$live/" != "$resolved/"* && "$previous/" != "$resolved/"* ]]' in cleanup
    assert '(( index >= 5 ))' in cleanup
    assert "check_health\nsystemctl" in bash
    assert bash.index("\nprune_releases || ") > bash.index("trap - EXIT HUP INT TERM")
    assert 'find "$INCOMING" -maxdepth 1 -type f' in bash
    assert "-mmin +10080" in bash


def test_release_id_written_where_healthz_reads_it(tmp_path, monkeypatch) -> None:
    powershell, bash = read_script("deploy-linux.ps1")
    assert "[guid]::NewGuid()" in powershell
    assert '"deploy-$ReleaseId.sh"' in powershell
    assert "deploy-latest.sh" not in powershell
    release_marker = re.search(r'^printf .+ > "\$CANDIDATE/(\.release_id)"$', bash, re.M)
    assert release_marker
    path = tmp_path / release_marker[1]
    release_id = "20261208-120000-a4b5c6d7"
    path.write_bytes(f"{release_id}\n".encode("utf-8"))
    assert admin_server._RELEASE_ID_PATH == ROOT / path.name
    monkeypatch.delenv("QQ_BRIDGE_RELEASE_ID", raising=False)
    monkeypatch.setattr(admin_server, "_RELEASE_ID_PATH", path)
    assert admin_server._release_id() == release_id


def test_preflight_and_candidate_build_precede_cutover() -> None:
    _, bash = read_script("deploy-linux.ps1")
    ordered = [
        'flock -x 9',
        'sys.version_info < (3, 10)',
        'systemctl --user cat "$SERVICE"',
        '--property=WorkingDirectory',
        '--property=ExecStart',
        'python3 -m venv "$CANDIDATE/venv"',
        '-m pip install',
        '-m pytest -q',
        'trap rollback EXIT',
        'atomic_link "$CANDIDATE" "$CURRENT"',
        'systemctl --user restart "$SERVICE"',
        'systemctl --user is-active --quiet "$SERVICE"',
        'check_health',
    ]
    for fragment in ordered:
        _, separator, bash = bash.partition(fragment)
        assert separator, fragment


def test_rollback_restores_both_links_before_restarting_old_service() -> None:
    _, bash = read_script("deploy-linux.ps1")
    rollback = bash.split("rollback() {\n", 1)[1].split("\n}\n", 1)[0]
    for fragment in (
        'atomic_link "$OLD_CURRENT" "$CURRENT"',
        'atomic_link "$OLD_VENV" "$VENV"',
        'exchange_paths "$LEGACY_BACKUP" "$VENV"',
        'systemctl --user restart "$SERVICE"',
        'systemctl --user is-active --quiet "$SERVICE"',
        "exit 1",
    ):
        _, separator, rollback = rollback.partition(fragment)
        assert separator, fragment


def test_media_modes_and_group_are_explicit() -> None:
    powershell, bash = read_script("deploy-linux.ps1")
    assert "[string]$MediaGroup = ''" in powershell
    assert "chmod 0700 ~/incoming/qq-bot" in powershell
    assert 'media_dirs=("$SHARED/data/outbox" "$SHARED/data/stickers")' in bash
    assert 'chgrp -- "$MEDIA_GROUP" "${media_dirs[@]}"' in bash
    assert 'chmod -- 2750 "${media_dirs[@]}"' in bash
    assert 'chmod -- 00750 "${media_dirs[@]}"' in bash


@pytest.fixture
def health_probe():
    _, bash = read_script("deploy-linux.ps1")
    source = bash.split("<<'PY_HEALTH'\n", 1)[1].split("\nPY_HEALTH", 1)[0]
    probe = {}
    exec(compile(source, "embedded-health-probe", "exec"), probe)
    return probe


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        ("", "http://127.0.0.1:8787"),
        ('ADMIN_HOST="::1" # IPv6\nADMIN_PORT=9900 # admin', "http://[::1]:9900"),
        ("ADMIN_HOST='0.0.0.0'\nADMIN_PORT='8765' # admin", "http://127.0.0.1:8765"),
    ],
)
def test_probe_parses_listen_settings(health_probe, tmp_path, contents, expected) -> None:
    fixture = tmp_path / "sample-admin-settings"
    fixture.write_text(contents + '\nADMIN_TOKEN="some#value" # ignored comment\n', encoding="utf-8")
    assert health_probe["admin_config"](fixture) == (expected, "some#value")


def test_probe_waits_for_candidate_and_passes_token_only_on_stdin(health_probe, monkeypatch, capsys) -> None:
    calls = []
    replies = iter([
        b'{"release_id":"old"}\n200',
        b'{"release_id":"candidate"}\n503',
        b'{"release_id":"candidate"}\n200',
        b'{"session":{"connected":false,"authorized":false,"account_id":"private"}}\n200',
    ])
    token = 'secret-with-"quote"'

    def fake_curl(args, **kwargs):
        assert all(token not in value for value in args)
        calls.append((args, kwargs["input"]))
        return SimpleNamespace(returncode=0, stdout=next(replies))

    monkeypatch.setitem(health_probe, "subprocess", SimpleNamespace(
        run=fake_curl, PIPE=-1, DEVNULL=-3, TimeoutExpired=TimeoutError,
    ))
    monkeypatch.setitem(health_probe, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    health_probe["verify_release"]("http://127.0.0.1:8787", token, "candidate")

    assert [args[-1].rsplit("/", 1)[1] for args, _ in calls] == ["healthz"] * 3 + ["status"]
    assert [stdin for _, stdin in calls[:3]] == [b""] * 3
    args, stdin = calls[-1]
    assert args[args.index("-K") + 1] == "-"
    assert stdin == b'header = "Authorization: Bearer secret-with-\\"quote\\""\n'
    assert capsys.readouterr().out == "OneBot connected=False authorized=False\n"


def test_probe_fails_on_timeout_or_rejected_authentication(health_probe, monkeypatch) -> None:
    remaining_times = iter([0, 19, 20])
    monkeypatch.setitem(health_probe, "time", SimpleNamespace(
        monotonic=lambda: next(remaining_times, 21), sleep=lambda _: None,
    ))

    def stale_release(url, timeout):
        assert timeout == 1
        return {"release_id": "old"}

    monkeypatch.setitem(health_probe, "get_json", stale_release)
    with pytest.raises(SystemExit, match="/healthz"):
        health_probe["verify_release"]("http://127.0.0.1:8787", "", "candidate")

    replies = iter([{"release_id": "candidate"}, None])
    monkeypatch.setitem(health_probe, "time", SimpleNamespace(monotonic=lambda: 0))
    monkeypatch.setitem(health_probe, "get_json", lambda *args: next(replies))
    with pytest.raises(SystemExit, match="/api/status"):
        health_probe["verify_release"]("http://127.0.0.1:8787", "token", "candidate")
