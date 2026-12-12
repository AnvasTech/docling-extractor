import asyncio

from services import job_queue


def _fresh():
    job_queue._jobs.clear()
    while not job_queue._queue.empty():
        job_queue._queue.get_nowait()
        job_queue._queue.task_done()


def test_cancel_queued_job_drops_data_and_finishes():
    _fresh()
    jid = job_queue.submit(b"%PDF-1.4", "a.pdf", "auto")
    assert job_queue.cancel(jid) is True
    rec = job_queue._jobs[jid]
    assert rec["status"] == "cancelled"
    assert "data" not in rec
    assert rec["finished_at"] > 0
    assert rec["event"].is_set()
    assert job_queue.get(jid)["status"] == "cancelled"


def test_cancel_unknown_or_finished_job_is_false():
    _fresh()
    assert job_queue.cancel("nope") is False
    jid = job_queue.submit(b"x", "b.pdf", "auto")
    job_queue._jobs[jid]["status"] = "done"
    assert job_queue.cancel(jid) is False


def test_cancel_processing_job_flags_it():
    _fresh()
    jid = job_queue.submit(b"x", "c.pdf", "auto")
    job_queue._jobs[jid]["status"] = "processing"
    assert job_queue.cancel(jid) is True
    assert job_queue._jobs[jid]["cancel_requested"] is True
    assert job_queue._jobs[jid]["status"] == "cancelled"


def test_worker_skips_cancelled_queued_job():
    _fresh()
    jid = job_queue.submit(b"x", "d.pdf", "auto")
    job_queue.cancel(jid)

    async def run_once():
        task = asyncio.create_task(job_queue._worker())
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(run_once())
    assert job_queue._jobs[jid]["status"] == "cancelled"
    assert job_queue._queue.qsize() == 0
