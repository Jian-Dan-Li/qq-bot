from __future__ import annotations

import argparse
import asyncio
import logging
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

    await app.start()
    print(
        f"管理页已启动：http://{app.config.admin_host}:{app.config.admin_port}"
        + (f"  (Demo 模式默认 ADMIN_TOKEN={app.config.admin_token})" if args.demo else "")
    )
    print("按 Ctrl+C 停止服务。")

    stop_event = asyncio.Event()
    try:
        await stop_event.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await app.stop()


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
