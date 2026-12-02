@echo off
chcp 65001 >nul
setlocal
set "SSH_TARGET=%~1"
if "%SSH_TARGET%"=="" set /p "SSH_TARGET=Enter SSH host alias from ~/.ssh/config: "
if "%SSH_TARGET%"=="" exit /b 1
title Remote QQ-Bot SSH Tunnel + Local GPU TTS (8787 / 3080 / -R 9880)
echo ============================================================
echo   Remote Server SSH Tunnel + Local GPT-SoVITS Voice Bridge [%SSH_TARGET%]
echo   - qq-bot Admin UI : http://127.0.0.1:8787
echo   - LLBot WebUI     : http://127.0.0.1:3080
echo   - Reverse TTS     : remote 127.0.0.1:9880 -^> local 127.0.0.1:9880
echo ============================================================
echo Start your local GPT-SoVITS API on 127.0.0.1:9880 for voice replies.
echo Close this window anytime; remote qq-bot continues replying in text.
echo.
ssh -F "%USERPROFILE%\.ssh\config" -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:8787:127.0.0.1:8787 -L 127.0.0.1:3080:127.0.0.1:3080 -R 127.0.0.1:9880:127.0.0.1:9880 "%SSH_TARGET%"
pause
