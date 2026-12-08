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


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


async def _run(args: argparse.Namespace) -> None:
    env_path = Path(args.env) if args.env else None
    config = BridgeConfig.from_env(env_file=env_path)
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
