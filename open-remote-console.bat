@echo off
chcp 65001 >nul
setlocal
set "SSH_TARGET=%~1"
if "%SSH_TARGET%"=="" set /p "SSH_TARGET=Enter SSH host alias from ~/.ssh/config: "
if "%SSH_TARGET%"=="" exit /b 1
title Remote QQ-Bot SSH Tunnel (Admin 8787 + LLBot 3080)
echo ============================================================
echo   Remote Server SSH Tunnel [%SSH_TARGET%]
echo   - qq-bot Admin UI : http://127.0.0.1:8787
echo   - LLBot WebUI     : http://127.0.0.1:3080
echo ============================================================
echo Keep this window open while using the web consoles.
echo Press Ctrl+C to close the tunnel.
echo.
ssh -F "%USERPROFILE%\.ssh\config" -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:8787:127.0.0.1:8787 -L 127.0.0.1:3080:127.0.0.1:3080 "%SSH_TARGET%"
pause
