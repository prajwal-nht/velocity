import asyncio
from socket_server.socket_server import SocketServer
from pipeline.async_pipeline import AsyncPipeline
from socket_server.run_uvicorn import run_uvicorn_app  # or define inline
import sys


async def main():
    pipeline = AsyncPipeline("pipeline/pipeline_config.yaml", debug=False)
    socket_server = SocketServer(pipeline, config_path="socket_server/socket_config.yaml")
    pipeline.socket_server = socket_server
    # The pipeline won't start capturing frames until the client sends a "start" event
    # We'll just run uvicorn, and let the pipeline run in background tasks once "start" is called.

    # We DO NOT call pipeline.run_forever() or pipeline.start_pipeline() here.
    # run uvicorn
    uvicorn_task = asyncio.create_task(
        run_uvicorn_app(socket_server.app, socket_server.host, socket_server.port)
    )

    # If you want to keep the main thread running until uvicorn stops:
    await uvicorn_task
    print("Uvicorn stopped, exiting main.")


def run_main():
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Keyboard interrupt, shutting down.")
        sys.exit(0)


if __name__ == "__main__":
    run_main()
