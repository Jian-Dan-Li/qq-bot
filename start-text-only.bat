@echo off
chcp 65001 >nul
setlocal

set "PROJECT_DIR=%~dp0"
set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"

echo ==================================================
echo   QQ Voice Bridge 一键启动 [纯文字轻量模式，不占显存]
echo ==================================================
echo [提示] 请确保 LLBot 已启动并保持 QQ 在线。
echo.

echo [1/2] 2 秒后自动打开本地管理页 http://127.0.0.1:8787 ...
start "" /B cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8787"

echo [2/2] 启动 QQ 桥接程序，按 Ctrl+C 停止...
echo.
cd /d "%PROJECT_DIR%"
if not exist ".venv\Scripts\python.exe" goto missing_venv

".venv\Scripts\python.exe" run.py
echo.
echo [提示] 桥接程序已退出。
pause
exit /b 0

:missing_venv
echo [错误] 未找到 .venv\Scripts\python.exe，请先安装虚拟环境。
pause
exit /b 1
