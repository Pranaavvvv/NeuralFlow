from celery import Celery

from backend.app.config import REDIS_URL

celery_app = Celery("neuralflow", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.update(
    task_acks_late=True,              # a crashed worker's run is re-delivered instead of lost
    worker_prefetch_multiplier=1,     # AutoML runs are long; don't hoard them on one worker
    task_track_started=True,
    result_expires=7 * 24 * 3600,
)


@celery_app.task(name="run_orchestration_task")
def run_orchestration_task(session_id: str, prompt: str, target_metric: str | None = None,
                           target_column: str | None = None, options: dict | None = None) -> str:
    # Imported lazily so the API process doesn't load the ML stack just to enqueue a job.
    from backend.app.workflow.graph import run_pipeline

    state = run_pipeline(session_id, prompt, target_metric, target_column, options)
    return state.get("current_phase", "unknown")
