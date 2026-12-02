@echo off
chcp 65001 >nul
setlocal

set "PROJECT_DIR=%~dp0"
set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
set "GSV_DIR=%GPT_SOVITS_DIR%"

if "%GSV_DIR%"=="" if exist "%PROJECT_DIR%\.env" (
  for /f "usebackq tokens=1,* delims==" %%A in ("%PROJECT_DIR%\.env") do (
    if /i "%%A"=="GPT_SOVITS_DIR" set "GSV_DIR=%%B"
  )
)
if "%GSV_DIR%"=="" set "GSV_DIR=D:\GPT-SoVITS"
set "GSV_BAT=%GSV_DIR%\go-api-v5turbo.bat"

echo ==================================================
echo   QQ Voice Bridge 一键启动 [文字 + 语音全套]
echo ==================================================
echo [提示] 请确保 LLBot 已启动并保持 QQ 在线。
echo [提示] 可在环境变量或 .env 中配置 GPT_SOVITS_DIR 指向你的 GPT-SoVITS 目录。
echo.

netstat -ano | findstr ":9880 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 goto gsv_running

if not exist "%GSV_BAT%" goto gsv_missing
echo [1/3] 正在新窗口启动 GPT-SoVITS V5 Turbo API - 127.0.0.1:9880 ...
start "GPT-SoVITS V5 Turbo API" /D "%GSV_DIR%" cmd /k "%GSV_BAT%"
goto start_bridge

:gsv_running
echo [1/3] 检测到 GPT-SoVITS 端口 9880 已在运行，跳过重复启动。
goto start_bridge

:gsv_missing
echo [警告] 未找到 %GSV_BAT%，将跳过语音服务启动。

:start_bridge
echo [2/3] 2 秒后自动打开本地管理页 http://127.0.0.1:8787 ...
start "" /B cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8787"

echo [3/3] 启动 QQ 桥接程序，按 Ctrl+C 停止...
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
