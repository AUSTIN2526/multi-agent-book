# -*- coding: utf-8 -*-
"""miniagents.review：審查員、程式檢查、測試與反思迴圈。"""
import json
import os
import re
import subprocess
import sys
import tempfile
from .utils import parse_json


JUDGE_PROMPT = """你是一位嚴格的審查員，負責依照評分標準審查別人的作品。
# 評分標準（每項 1～5 分，5 分最好）
{criteria}
# 審查步驟
1. 先逐項找出具體的問題，每個問題都要指出是哪一句或哪一段
2. 再依照問題的嚴重程度給分，沒有問題才可以給 5 分
# 輸出格式
只輸出 JSON：
{{"issues": ["具體的問題與修改建議"], "scores": {{{score_keys}}}}}"""


def build_judge_prompt(rubric):
    criteria = "\n".join(f"- {c['id']}：{c['desc']}" for c in rubric)
    score_keys = ", ".join(f'"{c["id"]}": 分數' for c in rubric)
    return JUDGE_PROMPT.format(criteria=criteria, score_keys=score_keys)


def validate_judgement(result, rubric):
    if not isinstance(result, dict):
        return ["輸出必須是 JSON 物件"]
    errors = []
    if not isinstance(result.get("issues"), list):
        errors.append("issues 必須是串列")
    scores = result.get("scores")
    if not isinstance(scores, dict):
        return errors + ["scores 必須是物件"]
    for c in rubric:
        s = scores.get(c["id"])
        if not isinstance(s, int) or not 1 <= s <= 5:
            errors.append(f"{c['id']} 的分數必須是 1～5 的整數，目前是 {s!r}")
    return errors


def weighted_score(scores, rubric):
    total = sum(c["weight"] for c in rubric)
    return round(sum(scores[c["id"]] * c["weight"] for c in rubric) / total, 2)


class Judge:
    def __init__(self, llm, rubric, pass_score=4.0, min_item=3, max_retries=2):
        self.llm = llm
        self.rubric = rubric
        self.pass_score = pass_score
        self.min_item = min_item
        self.max_retries = max_retries
        self.system_prompt = build_judge_prompt(rubric)

    def review(self, task, draft, reference=""):
        content = f"# 任務\n{task}\n\n# 參考資料\n{reference or '（無）'}\n\n# 待審查的作品\n{draft}"
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": content}]
        for _ in range(self.max_retries):
            raw = self.llm.chat(messages, temperature=0, max_new_tokens=600)
            try:
                result = parse_json(raw)
            except json.JSONDecodeError:
                errors = ["輸出不是合法的 JSON"]
            else:
                errors = validate_judgement(result, self.rubric)
                if not errors:
                    score = weighted_score(result["scores"], self.rubric)
                    passed = score >= self.pass_score and min(result["scores"].values()) >= self.min_item
                    return {"passed": passed, "score": score, "scores": result["scores"],
                            "issues": result["issues"]}
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "格式有誤，請修正後重新輸出：\n" + "\n".join(errors)}]
        return {"passed": False, "score": 0, "scores": {}, "issues": ["審查員無法產生合格的審查結果"]}


REVISE_TEMPLATE = """{task}

# 參考資料
{reference}

# 你的上一版
{draft}

# 審查意見
{feedback}

請依照審查意見修改，只輸出完整的新版本。"""


def review_all(reviewers, task, draft, reference=""):
    for reviewer in reviewers:
        result = reviewer.review(task, draft, reference)
        if not result["passed"]:
            return result
    return result


def reflect_loop(writer, reviewers, task, reference="", max_rounds=3, verbose=True):
    draft = writer.run(task + (f"\n\n# 參考資料\n{reference}" if reference else ""))["answer"]
    history, best = [], None
    for rnd in range(1, max_rounds + 1):
        review = review_all(reviewers, task, draft, reference)
        history.append({"round": rnd, "passed": review["passed"], "score": review["score"],
                        "issues": review["issues"]})
        if verbose:
            print(f"[第 {rnd} 版] 分數 {review['score']}，{'通過' if review['passed'] else '退件'}")
            for issue in review["issues"]:
                print("   -", issue)
        if best is None or review["score"] > best[0]:
            best = (review["score"], draft)
        if review["passed"]:
            return {"status": "passed", "answer": draft, "history": history}
        if rnd == max_rounds:
            break
        feedback = "\n".join(f"- {i}" for i in review["issues"])
        draft = writer.run(REVISE_TEMPLATE.format(task=task, reference=reference or "（無）",
                                                  draft=draft, feedback=feedback))["answer"]
    return {"status": "max_rounds", "answer": best[1], "history": history}


def numbers_in(text):
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def check_numbers(draft, reference):
    unknown = sorted(numbers_in(draft) - numbers_in(reference))
    return [f"數字 {n} 在參考資料中找不到" for n in unknown]


def make_keyword_check(keywords):
    def check(draft, reference):
        return [f"缺少必要內容「{k}」" for k in keywords if k not in draft]
    return check


def make_length_check(min_chars, max_chars):
    def check(draft, reference):
        n = len(draft)
        if n < min_chars:
            return [f"內容只有 {n} 字，少於 {min_chars} 字"]
        if n > max_chars:
            return [f"內容有 {n} 字，超過 {max_chars} 字"]
        return []
    return check


class ProgramChecker:
    def __init__(self, checks):
        self.checks = checks

    def review(self, task, draft, reference=""):
        issues = [i for check in self.checks for i in check(draft, reference)]
        return {"passed": not issues, "score": 5.0 if not issues else 0.0, "issues": issues}


RUNNER = r'''
import json, sys
sys.path.insert(0, ".")
results = []
try:
    from solution import *
except Exception as e:
    print(json.dumps([{"call": "import solution", "ok": False, "detail": f"{type(e).__name__}: {e}"}]))
    sys.exit(0)
for case in json.load(open("cases.json", encoding="utf-8")):
    try:
        value = eval(case["call"])
    except Exception as e:
        ok = case.get("raises") == type(e).__name__
        detail = f"丟出 {type(e).__name__}: {e}"
    else:
        ok = "raises" not in case and value == case["expect"]
        detail = f"回傳 {value!r}"
    want = f"丟出 {case['raises']}" if "raises" in case else f"回傳 {case['expect']!r}"
    results.append({"call": case["call"], "ok": ok, "detail": f"預期{want}，實際{detail}"})
print(json.dumps(results, ensure_ascii=False))
'''


def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return blocks[0].strip() if blocks else text.strip()


def run_tests(code, cases, timeout=5):
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "solution.py"), "w", encoding="utf-8") as f:
            f.write(code)
        with open(os.path.join(tmp, "cases.json"), "w", encoding="utf-8") as f:
            json.dump(cases, f, ensure_ascii=False)
        with open(os.path.join(tmp, "runner.py"), "w", encoding="utf-8") as f:
            f.write(RUNNER)
        try:
            proc = subprocess.run([sys.executable, "runner.py"], cwd=tmp, capture_output=True,
                                  text=True, encoding="utf-8", timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"passed": 0, "total": len(cases), "failures": [f"執行超過 {timeout} 秒，可能有無窮迴圈"]}
    try:
        results = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"passed": 0, "total": len(cases), "failures": ["測試程式沒有正常結束：" + proc.stderr[-300:]]}
    failures = [f"{r['call']}：{r['detail']}" for r in results if not r["ok"]]
    return {"passed": sum(r["ok"] for r in results), "total": len(cases), "failures": failures}


class TestRunner:
    def __init__(self, cases, timeout=5):
        self.cases = cases
        self.timeout = timeout

    def review(self, task, draft, reference=""):
        result = run_tests(extract_code(draft), self.cases, self.timeout)
        passed = not result["failures"]
        score = 5.0 if passed else round(result["passed"] / result["total"], 2)
        return {"passed": passed, "score": score,
                "issues": [f"測試失敗：{f}" for f in result["failures"]]}
