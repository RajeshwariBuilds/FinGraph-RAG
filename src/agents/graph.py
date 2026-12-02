import re
from typing import Dict, List, TypedDict

from langgraph.graph import END, StateGraph


class AgentState(TypedDict):
    question: str
    pool: int
    documents: List[Dict]
    relevance_score: float
    retry_count: int
    extracted_data: Dict
    is_grounded: bool
    final_response: str


METRICS = {
    "net_sales": ["total net sales"],
    "gross_margin": ["gross margin", "total gross margin"],
    "rnd": ["research and development", "research and development expense"],
}


def initial_state(question, pool=15):
    return {"question": question, "pool": pool, "documents": [],
            "relevance_score": 0.0, "retry_count": 0, "extracted_data": {},
            "is_grounded": False, "final_response": ""}


def parse_rows(content):
    rows = []
    for line in content.split("\n"):
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not cells or not cells[0]:
            continue
        nums = []
        for c in cells[1:]:
            t = c.replace("$", "").replace(",", "").replace("(", "").replace(")", "").strip()
            if re.fullmatch(r"\d+(\.\d+)?", t) and float(t) >= 1000:
                nums.append(float(t))
        rows.append((cells[0].lower(), nums))
    return rows


def find_metric(docs, labels):
    for d in docs:
        for label, nums in parse_rows(d["content"]):
            if label in labels and len(nums) >= 2:
                return {"fy2023": nums[0], "fy2022": nums[1], "page": d["page"]}
    return None


def extract_node(state):
    docs = state["documents"]
    found = {k: find_metric(docs, v) for k, v in METRICS.items()}
    missing = [k for k, v in found.items() if v is None]
    data = {"found": found, "missing": missing}
    if not missing:
        ns, gm, rd = found["net_sales"], found["gross_margin"], found["rnd"]
        gm23 = gm["fy2023"] / ns["fy2023"] * 100
        gm22 = gm["fy2022"] / ns["fy2022"] * 100
        data["gm_pct_fy23"] = round(gm23, 2)
        data["gm_pct_fy22"] = round(gm22, 2)
        data["variance_bps"] = round((gm23 - gm22) * 100)
        data["rnd_growth_pct"] = round((rd["fy2023"] - rd["fy2022"]) / rd["fy2022"] * 100, 1)
    print("[extract] missing:", missing)
    return {"extracted_data": data}


def critic_node(state):
    data = state["extracted_data"]
    if data["missing"]:
        return {"is_grounded": False,
                "final_response": f"Could not verify: figures for {data['missing']} not found in retrieved pages."}
    page_text = {d["page"]: d["content"] for d in state["documents"]}
    problems = []
    for name, v in data["found"].items():
        for fy in ("fy2023", "fy2022"):
            s = f"{int(v[fy]):,}"
            if s not in page_text[v["page"]]:
                problems.append((name, fy, s))
    f = data["found"]
    memo = (
        "FINANCIAL AUDIT MEMORANDUM\n"
        f"Gross margin: {data['gm_pct_fy22']}% (FY2022) -> {data['gm_pct_fy23']}% (FY2023), "
        f"change {data['variance_bps']:+d} bps.\n"
        f"R&D expense: ${int(f['rnd']['fy2022']):,}M -> ${int(f['rnd']['fy2023']):,}M, "
        f"growth {data['rnd_growth_pct']:+.1f}%.\n"
        f"Sources (Apple FY2023 10-K): net sales p.{f['net_sales']['page']}, "
        f"gross margin p.{f['gross_margin']['page']}, R&D p.{f['rnd']['page']}.\n"
        "Margin % = gross margin / net sales."
    )
    if problems:
        memo += f"\nWARNING: figures not found verbatim in cited pages: {problems}"
    return {"is_grounded": not problems, "final_response": memo}


def build_graph(retriever, threshold=0.60, max_retries=2):
    def retrieve_node(state):
        docs = retriever.retrieve_scored(state["question"], pool=state["pool"])
        return {"documents": docs}

    def grade_node(state):
        score = max((d["score"] for d in state["documents"]), default=0.0)
        print(f"[grade] pool={state['pool']} | best score={score} | retry={state['retry_count']}")
        return {"relevance_score": score}

    def fallback_node(state):
        return {"pool": state["pool"] + 20, "retry_count": state["retry_count"] + 1}

    def route_after_grade(state):
        if state["relevance_score"] < threshold and state["retry_count"] < max_retries:
            return "fallback"
        return "done"

    wf = StateGraph(AgentState)
    wf.add_node("retrieve", retrieve_node)
    wf.add_node("grade_docs", grade_node)
    wf.add_node("fallback", fallback_node)
    wf.add_node("extract", extract_node)
    wf.add_node("synthesize", critic_node)
    wf.set_entry_point("retrieve")
    wf.add_edge("retrieve", "grade_docs")
    wf.add_conditional_edges("grade_docs", route_after_grade,
                             {"fallback": "fallback", "done": "extract"})
    wf.add_edge("fallback", "retrieve")
    wf.add_edge("extract", "synthesize")
    wf.add_edge("synthesize", END)
    return wf.compile()
