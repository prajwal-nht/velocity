import asyncio
from pipeline.async_pipeline import AsyncPipeline
from utils.profiler import Profiler

def test_async_pipeline():
    pipeline = AsyncPipeline(
        pipeline_config_path="pipeline/pipeline_config.yaml",
        debug=True
    )
    
    # Override exercise to use deadlift/RDL model
    pipeline.vh.exercise_name = "deadlift"
    
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(pipeline.run_forever())
    except KeyboardInterrupt:
        pipeline.stop()
    finally:
        loop.close()

    pipeline.calc_and_log_latency_metrics()
    Profiler.print()

if __name__ == "__main__":
    test_async_pipeline()
