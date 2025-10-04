import uvicorn


async def run_uvicorn_app(app, host="0.0.0.0", port=1886):
    config = uvicorn.Config(app, host=host, port=port, loop="asyncio")
    server = uvicorn.Server(config)
    # This call blocks until the server is stopped
    await server.serve()
