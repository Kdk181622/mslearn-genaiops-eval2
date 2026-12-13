import os, sys
from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient
load_dotenv()
pc = AIProjectClient(endpoint=os.environ["AZURE_AI_PROJECT_ENDPOINT"], credential=DefaultAzureCredential())
c = pc.get_openai_client()
items = list(c.evals.runs.output_items.list(eval_id=sys.argv[1], run_id=sys.argv[2], limit=100))
def g(o, k):
    return o.get(k) if isinstance(o, dict) else getattr(o, k, None)
S = {}
for it in items:
    q = (g(it, "datasource_item") or {}).get("query", "")
    for r in (g(it, "results") or []):
        m = g(r, "metric") or g(r, "name"); s = g(r, "score")
        if m and s is not None:
            S.setdefault(m, []).append((float(s), q))
print("Items:", len(items))
print("%-34s %4s %6s %7s %7s %7s" % ("metric", "n", "mean", ">=3", ">=4", ">=5"))
for m, v in S.items():
    n = len(v); sc = [x for x, _ in v]
    p = lambda t: 100.0 * sum(1 for x in sc if x >= t) / n
    print("%-34s %4d %6.2f %6.1f%% %6.1f%% %6.1f%%" % (m[:34], n, sum(sc)/n, p(3), p(4), p(5)))
for m, v in S.items():
    if "ground" in m.lower():
        print("Lowest groundedness:")
        for x, q in sorted(v)[:3]:
            print("  %.0f  %s" % (x, q[:90]))
