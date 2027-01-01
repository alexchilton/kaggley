# Lists bestPublicScore of every public notebook in the competition (method from varshithakolupuri's notebook).
import time, requests, pandas as pd
C = "playground-predict-rental-price"
s = requests.Session()
# 2026-11-23 23 cron: kaggle.com returns 404 (empty body) to the default python-requests User-Agent; a browser UA gets 200.
s.headers["User-Agent"] = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
s.get("https://www.kaggle.com/competitions", timeout=60)
h = {"x-xsrf-token": s.cookies.get("XSRF-TOKEN", "")}
def api(svc, m, b):
    for a in range(4):
        r = s.post(f"https://www.kaggle.com/api/i/{svc}/{m}", json=b, headers=h, timeout=90)
        if r.status_code == 200: return r.json()
        time.sleep(3 * (a + 1))
    raise RuntimeError(f"{m}: HTTP {r.status_code}")
comp = api("competitions.CompetitionService", "GetCompetition", {"competitionName": C}); comp = comp.get("competition", comp)
raw = {}
for sb in ("SCORE_DESCENDING", "DATE_RUN"):
    for p in range(1, 4):
        b = {"kernelFilterCriteria": {"search": "", "listRequest": {"competitionId": comp["id"], "sortBy": sb, "pageSize": 100, "group": "EVERYONE", "page": p}},
             "detailFilterCriteria": {"deletedAccessBehavior": "RETURN_NOTHING", "unauthorizedAccessBehavior": "RETURN_NOTHING", "excludeResultsFilesOutputs": True}, "readMask": "pinnedKernels"}
        got = api("kernels.KernelsService", "ListKernels", b).get("kernels", [])
        if not got: break
        for k in got: raw[k["scriptUrl"]] = k
df = pd.DataFrame([{"nb": k["scriptUrl"].removeprefix("/code/"), "score": k.get("bestPublicScore"), "updated": str(k.get("scriptVersionDateCreated", ""))[:16],
                    "hidden": sum(1 for d in (k.get("dataSources") or []) if not d.get("dataSourceUrl"))} for k in raw.values()])
df = df.dropna(subset=["score"]).sort_values("score", ascending=True)
print(f"{len(raw)} notebooks, {len(df)} scored"); print(df.head(30).to_string(index=False))
