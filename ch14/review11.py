# -*- coding: utf-8 -*-
"""第 11 章：審查、評分與反思

本章 Notebook 中寫過的類別、函式與常數。之後的章節用
    from review11 import *
就能直接使用這些元件，也會一併匯入前面章節的內容。
"""
import json, re, time, os
import json
import re
import json, os, sys, subprocess, tempfile
from board10 import *


REPORT_RUBRIC = [
    {"id": "accuracy", "desc": "數字與事實都能在參考資料中找到，沒有捏造或算錯", "weight": 3},
    {"id": "coverage", "desc": "涵蓋顧客評價、銷售趨勢、競品比較與建議四個部分", "weight": 2},
    {"id": "clarity", "desc": "段落清楚、語氣專業，適合給主管閱讀", "weight": 1},
]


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


REF = """【評論分析員】顧客最常提到兩個問題：甜度太高（2 則，平均 3.5 星）與超商缺貨（2 則）。另有評論提到售價 89 元。
【銷售分析員】超商銷量最高且成長 31.7%；網路商店成長最快，四個月成長 183.3%；量販店持平（-1.2%）。
【競品分析員】我方售價 79 元，比綠野燕麥飲貴 4 元、比麥田燕麥拿鐵便宜 6 元；綠野有無糖版本，我方沒有。"""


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


CASES = [
    {"call": "overtime_pay(0, 200)", "expect": 0},
    {"call": "overtime_pay(2, 200)", "expect": 536},
    {"call": "overtime_pay(3, 200)", "expect": 870},
    {"call": "overtime_pay(4, 183)", "expect": 1102},
    {"call": "overtime_pay(-1, 200)", "raises": "ValueError"},
    {"call": "overtime_pay(5, 200)", "raises": "ValueError"},
]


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


buggy = """```python
def overtime_pay(hours, wage):
    return round(hours * wage * 1.34)
```"""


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


TASK = """請用 Python 寫一個函式 overtime_pay(hours, wage)，計算平日加班費：
- 前 2 小時以時薪的 1.34 倍計算，第 3、4 小時以 1.67 倍計算
- 回傳四捨五入後的整數金額
- hours 小於 0 或大於 4 時，丟出 ValueError
請把程式放在 ```python 程式碼區塊中。"""


CODE_RUBRIC = [
    {"id": "correctness", "desc": "邏輯是否符合需求，包括邊界情況", "weight": 2},
    {"id": "readability", "desc": "變數命名清楚、沒有難以理解的魔術數字", "weight": 2},
    {"id": "robustness", "desc": "錯誤訊息是否能幫助呼叫者了解問題", "weight": 1},
]


v2 = """```python
def overtime_pay(h, w):
    if h < 0 or h > 4:
        raise ValueError
    a = min(h, 2) * w * 1.34
    b = max(h - 2, 0) * w * 1.67
    return round(a + b)
```"""


v3 = '''```python
FIRST_RATE = 1.34   # 前 2 小時的倍率
SECOND_RATE = 1.67  # 第 3、4 小時的倍率
MAX_HOURS = 4

def overtime_pay(hours, wage):
    """計算平日加班費，回傳四捨五入後的整數金額"""
    if not 0 <= hours <= MAX_HOURS:
        raise ValueError(f"平日加班時數必須介於 0 到 {MAX_HOURS} 小時，收到 {hours}")
    first = min(hours, 2) * wage * FIRST_RATE
    second = max(hours - 2, 0) * wage * SECOND_RATE
    return round(first + second)
```'''


j2 = json.dumps({"issues": ["參數名稱 h、w、a、b 無法看出意義，建議改為 hours、wage 等名稱",
                            "1.34、1.67、4 是魔術數字，建議定義成有名稱的常數",
                            "ValueError 沒有錯誤訊息，呼叫者不知道為什麼失敗"],
                 "scores": {"correctness": 5, "readability": 2, "robustness": 2}}, ensure_ascii=False)


j3 = json.dumps({"issues": [], "scores": {"correctness": 5, "readability": 5, "robustness": 4}},
                ensure_ascii=False)


CODER = RoleSpec(
    name="工程師", goal="依照需求撰寫正確、易讀的 Python 程式。",
    inputs="程式需求，以及可能存在的上一版程式與審查意見。",
    output_format="只輸出一個 ```python 程式碼區塊，不要任何說明文字。",
    rules=["只使用 Python 標準函式庫", "有審查意見時，逐條修正後輸出完整程式"])
