from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qq_voice_bridge.app import BridgeApplication
from qq_voice_bridge.config import BridgeConfig


def _configure_logging(verbose: bool, config: BridgeConfig | None = None) -> None:
    from qq_voice_bridge._config_history import _secret_values
    from qq_voice_bridge._logging import configure_logging

    configure_logging(
        verbose=verbose,
        log_file=getattr(config, "log_file", None),
        max_bytes=getattr(config, "log_max_bytes", 10 * 1024 * 1024),
        backup_count=getattr(config, "log_backup_count", 5),
        secrets=_secret_values(config) if config is not None else (),
    )


def _clear_managed_logging() -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_qvb_managed", False):
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass


async def _run(args: argparse.Namespace) -> None:
    env_path = Path(args.env) if args.env else None
    config = BridgeConfig.from_env(env_file=env_path)
    _configure_logging(getattr(args, "verbose", False), config)
    app = BridgeApplication(config, demo_mode=args.demo)
    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()
    assert main_task is not None
    registered_signals: list[signal.Signals] = []
    stopping = False

    def request_stop() -> None:
        nonlocal stopping
        if not stopping:
            stopping = True
            main_task.cancel()

    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(signum, request_stop)
            except (NotImplementedError, RuntimeError):
                # Windows event loops and non-main threads cannot register these handlers.
                continue
            registered_signals.append(signum)
        await app.start()
        print(f"管理页已启动：http://{app.config.admin_host}:{app.config.admin_port}")
        if args.demo:
            print(f"Demo 临时会话 Token：{app.config.admin_token}")
        print("按 Ctrl+C 停止服务。")
        await asyncio.Event().wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        stopping = True
        try:
            await app.stop()
        finally:
            for signum in registered_signals:
                loop.remove_signal_handler(signum)
            _clear_managed_logging()


def main() -> None:
    parser = argparse.ArgumentParser(description="QQ Voice Bridge (OneBot 11 + LLM + GPT-SoVITS)")
    parser.add_argument(
        "--env",
        default=None,
        help="指定 .env 配置文件路径（默认读取当前目录下的 .env）",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="本地模拟模式：不连接 LLBot，直接在管理页模拟好友私聊测试",
    )
    parser.add_argument("--verbose", action="store_true", help="输出调试日志")
    args = parser.parse_args()

    _configure_logging(args.verbose)
    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
