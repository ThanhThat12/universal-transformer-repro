"""Build an offline browser demo from the group's local bAbI 10K checkpoints."""
import base64
import json
import statistics
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
demo = {"models": [], "errors": []}
for model in ["transformer", "ut", "ut_act"]:
    name = f"babi_10k_{model}_s1.pt"
    ck = torch.load(ROOT / "checkpoints/e1_babi/10k" / name, map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    assert (cfg["d_model"], cfg["num_heads"], cfg["num_steps"], cfg["transformer_layers"], cfg["act_max_steps"]) == (128, 4, 8, 2, 8)
    assert ck["model"] == model and cfg["act_epsilon"] == .01
    assert demo.setdefault("vocab", ck["word2id"]) == ck["word2id"]
    answers = sorted(ck["ans2id"], key=ck["ans2id"].get)
    assert demo.setdefault("answers", answers) == answers
    demo["models"].append({k: base64.b64encode(v.detach().numpy().astype("<f4").tobytes()).decode("ascii")
                           for k, v in ck["state"].items()})
    logs = [json.loads((ROOT / f"docs/results/e1_babi/10k/babi_10k_{model}_s{i}.json").read_text(encoding="utf8"))["test"]
            for i in [1, 2, 3]]
    demo["errors"].append(statistics.mean(r["mean_error"] for r in logs))
    if model == "ut_act":
        demo["costs"] = [statistics.mean(r["ponder_by_n_support"][str(n)]["mean"] for r in logs) for n in range(1,6)]

html = (HERE / "page.html").read_text(encoding="utf8")
html = html.replace("/*ENGINE*/", (HERE / "model.js").read_text(encoding="utf8"))
html = html.replace("/*WEIGHTS*/", json.dumps(demo, ensure_ascii=True).replace("</","<\\/"))
out = ROOT / "checkpoints/Demo_bAbI.html"
out.write_text(html, encoding="utf8")
print(out)
