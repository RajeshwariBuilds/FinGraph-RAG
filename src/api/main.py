import json
import time

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.agents.graph import initial_state


class AuditRequest(BaseModel):
    query: str


def sse(obj):
    return f"data: {json.dumps(obj)}\n\n"


def create_app(graph, n_chunks=0):
    api = FastAPI(title="FinGraph-RAG API", version="0.1.0")

    @api.get("/health")
    def health():
        return {"status": "ok", "child_chunks": n_chunks}

    @api.post("/api/v1/audit/stream")
    def stream_audit(request: AuditRequest):
        def events():
            t0 = time.time()
            yield sse({"step": "START", "msg": "Query received"})
            final = {}
            try:
                for update in graph.stream(initial_state(request.query), stream_mode="updates"):
                    for node, out in update.items():
                        ev = {"step": node.upper(), "t": round(time.time() - t0, 1)}
                        if node == "retrieve":
                            ev["pages"] = [d["page"] for d in out["documents"]]
                        elif node == "grade_docs":
                            ev["relevance_score"] = out["relevance_score"]
                        elif node == "fallback":
                            ev["new_pool"] = out["pool"]
                        elif node == "extract":
                            ev["missing"] = out["extracted_data"]["missing"]
                        elif node == "synthesize":
                            ev["grounded"] = out["is_grounded"]
                            final = out
                        yield sse(ev)
                yield sse({"step": "DONE", "grounded": final.get("is_grounded"),
                           "result": final.get("final_response"),
                           "seconds": round(time.time() - t0, 1)})
            except Exception as e:
                yield sse({"step": "ERROR", "msg": str(e)})
        return StreamingResponse(events(), media_type="text/event-stream")

    return api
