"""Node adapters with a fixed judge model, for comparing teachers on the compile step alone.

``python -m halo_env.eval --node_adapters formats.teacher_nodes:factory`` answers every workflow's own model calls
(judge, route, extract, decide) with one model, whatever teacher wrote the workflow. Without this the teacher is also
the judge, and most hosted reasoning models return no first-token logprobs for a one-token answer, so a correct
workflow fails for a reason that has nothing to do with how it was compiled.

Environment: ``TEACHER_NODE_BASE_URL`` (default ``http://127.0.0.1:9421/v1``), ``TEACHER_NODE_MODEL`` (required),
``TEACHER_NODE_EXTRA_BODY`` (JSON, optional).
"""

from __future__ import annotations

import json
import os


def factory(**kwargs):
    import agentrun_bridge

    base_url = os.environ.get("TEACHER_NODE_BASE_URL", "http://127.0.0.1:9421/v1")
    model = os.environ.get("TEACHER_NODE_MODEL")
    if not model:
        raise RuntimeError("set TEACHER_NODE_MODEL to the model that answers the workflows' own questions")
    extra = json.loads(os.environ.get("TEACHER_NODE_EXTRA_BODY") or "null")
    if extra:
        kwargs = {**kwargs, "extra_body": extra}
    return agentrun_bridge.openai_run_node(base_url, model, **kwargs), agentrun_bridge.openai_run_judge(base_url, model, **kwargs)
