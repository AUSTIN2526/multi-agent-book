# -*- coding: utf-8 -*-
# 第 11 章　自我審查：Reviewer Agent 與分工驗證
# 本檔與 ch11.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 11 章　自我審查：Reviewer Agent 與分工驗證
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用前面章節寫過的類別與函式，`board10.py` 收錄了到第 10 章為止的定義。

# %%
from board10 import *

# %% [markdown]
# ## 11.1 為什麼模型檢查自己容易失效
#
# ## 11.2 評分標準（Rubric）與 LLM-as-a-Judge
#
# 一份好的評分標準，每一項只看一件事，不要把正確和流暢放在同一項；描述要具體，「數字都能在參考資料中找到」就比「內容正確」容易判斷得多；還要依重要性給予權重，畢竟寫錯數字比語氣不好嚴重得多。以市場調查摘要為例：

# %%
REPORT_RUBRIC = [
    {"id": "accuracy", "desc": "數字與事實都能在參考資料中找到，沒有捏造或算錯", "weight": 3},
    {"id": "coverage", "desc": "涵蓋顧客評價、銷售趨勢、競品比較與建議四個部分", "weight": 2},
    {"id": "clarity", "desc": "段落清楚、語氣專業，適合給主管閱讀", "weight": 1},
]

# %% [markdown]
# 接著把評分標準轉成審查員的系統提示：

# %%
import json
from assistant3 import parse_json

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

print(build_judge_prompt(REPORT_RUBRIC))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 你是一位嚴格的審查員，負責依照評分標準審查別人的作品。
# # 評分標準（每項 1～5 分，5 分最好）
# - accuracy：數字與事實都能在參考資料中找到，沒有捏造或算錯
# - coverage：涵蓋顧客評價、銷售趨勢、競品比較與建議四個部分
# - clarity：段落清楚、語氣專業，適合給主管閱讀
# # 審查步驟
# 1. 先逐項找出具體的問題，每個問題都要指出是哪一句或哪一段
# 2. 再依照問題的嚴重程度給分，沒有問題才可以給 5 分
# # 輸出格式
# 只輸出 JSON：
# {"issues": ["具體的問題與修改建議"], "scores": {"accuracy": 分數, "coverage": 分數, "clarity": 分數}}
# ```
#
# 審查員的輸出也是模型的輸出，一樣需要驗證。最常見的問題是分數寫成字串（"4"）、超出範圍（6 分）或漏掉某一項。接著我們用權重算出加權平均：

# %%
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

print(validate_judgement({"issues": [], "scores": {"accuracy": "4", "coverage": 6}}, REPORT_RUBRIC))
print(weighted_score({"accuracy": 5, "coverage": 3, "clarity": 4}, REPORT_RUBRIC))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# ["accuracy 的分數必須是 1～5 的整數，目前是 '4'", 'coverage 的分數必須是 1～5 的整數，目前是 6', 'clarity 的分數必須是 1～5 的整數，目前是 None']
# 4.17
# ```
#
# 最後把它們組合成 Judge 類別。通不通過由程式依照分數判斷，模型不參與這個決定：加權平均要達到 pass_score，而且每一項都不能低於 min_item。後者可以避免文筆很好、但數字全錯的作品靠平均分過關。

# %%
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

# %% [markdown]
# review() 接收三樣東西：任務、參考資料與待審查的作品。參考資料就是審查員需要的新的資訊，沒有它，審查員就無法判斷數字對不對。如果重試之後仍然得不到合格的結果，我們保守地判定為不通過。我們用 ScriptLLM 測試，第一次故意把分數寫成字串：

# %%
REF = """【評論分析員】顧客最常提到兩個問題：甜度太高（2 則，平均 3.5 星）與超商缺貨（2 則）。另有評論提到售價 89 元。
【銷售分析員】超商銷量最高且成長 31.7%；網路商店成長最快，四個月成長 183.3%；量販店持平（-1.2%）。
【競品分析員】我方售價 79 元，比綠野燕麥飲貴 4 元、比麥田燕麥拿鐵便宜 6 元；綠野有無糖版本，我方沒有。"""
TASK = "根據參考資料，寫一份給主管看的晨光燕麥奶市場調查摘要，包含顧客評價、銷售趨勢、競品比較與建議。"

bad = '{"issues": [], "scores": {"accuracy": "5", "coverage": 4, "clarity": 4}}'
good = json.dumps({"issues": ["沒有提出任何改善建議", "沒有說明 89 元與 79 元的差異"],
                   "scores": {"accuracy": 4, "coverage": 2, "clarity": 4}}, ensure_ascii=False)
judge = Judge(ScriptLLM([bad, good]), REPORT_RUBRIC)
draft = "顧客最在意甜度與缺貨。超商銷量最高，網路商店成長 183.3%。我方售價 79 元，略高於綠野燕麥飲。"
print(judge.review(TASK, draft, REF))
print(judge.llm.calls[1][-1]["content"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {'passed': False, 'score': 3.33, 'scores': {'accuracy': 4, 'coverage': 2, 'clarity': 4}, 'issues': ['沒有提出任何改善建議', '沒有說明 89 元與 79 元的差異']}
# 格式有誤，請修正後重新輸出：
# accuracy 的分數必須是 1～5 的整數，目前是 '5'
# ```
#
# ## 11.3 反思與重寫迴圈（Reflection）
#
# 重寫時要給撰寫者四樣東西：原本的任務、參考資料、上一版的內容，以及審查意見。少了上一版，它會從頭寫起，把本來沒問題的地方也改掉；少了參考資料，它只能靠記憶修改數字。

# %%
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

# %% [markdown]
# ## 11.4 用程式驗證：不是所有檢查都要交給模型
#
# 報告最嚴重的錯誤是捏造或寫錯數字，例如把 183.3% 打成 138%。檢查方法很簡單：用正規表示式找出作品中所有的數字，再確認每一個都出現在參考資料中。

# %%
import re

def numbers_in(text):
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}

def check_numbers(draft, reference):
    unknown = sorted(numbers_in(draft) - numbers_in(reference))
    return [f"數字 {n} 在參考資料中找不到" for n in unknown]

print(numbers_in("售價 1,299 元，成長 31.7%"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {'31.7', '1299'}
# ```
#
# 其他檢查我們也寫成同樣的格式：接收作品與參考資料，回傳問題串列。需要設定的檢查，就用外層函式產生：

# %%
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

# %% [markdown]
# ProgramChecker 把好幾個檢查包成一位審查員，而且它的 review() 和 Judge 一樣回傳 passed、score 與 issues，所以可以直接放進 reflect_loop() 的審查員串列。不通過時給 0 分，是為了讓連程式檢查都沒過的版本，分數永遠低於已經進到模型審查的版本。

# %%
checker = ProgramChecker([check_numbers, make_keyword_check(["建議"]), make_length_check(40, 400)])
print(checker.review(TASK, "網路商店四個月成長 138%，超商成長 31.7%。我方售價 79 元。", REF))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {'passed': False, 'score': 0.0, 'issues': ['數字 138 在參考資料中找不到', '缺少必要內容「建議」', '內容只有 36 字，少於 40 字']}
# ```
#
# 現在我們把程式檢查器放在前面、LLM 審查員放在後面，讓報告撰寫員跑一次反思迴圈。撰寫員用 ScriptMember 依序交出三版：第一版寫錯了數字，第二版數字正確但內容單薄，到了第三版才完整。

# %%
v1 = ("【顧客評價】甜度太高與超商缺貨是主要問題。\n【銷售趨勢】網路商店四個月成長 138%，超商成長 31.7%。\n"
      "【競品比較】我方售價 79 元。\n【建議】推出無糖版本。")
v2 = v1.replace("138%", "183.3%").replace("79 元。", "79 元，比綠野燕麥飲貴 4 元。")
v3 = ("【顧客評價】顧客最常反映甜度太高與超商缺貨，各有 2 則評論。\n"
      "【銷售趨勢】超商銷量最高且成長 31.7%；網路商店四個月成長 183.3%，成長最快；量販店持平。\n"
      "【競品比較】我方售價 79 元，比綠野燕麥飲貴 4 元；綠野有無糖版本。"
      "評論中的 89 元可能是調價前或其他通路的價格，建議確認。\n"
      "【建議】一、推出無糖版本；二、改善超商補貨；三、加強網路商店行銷。")
writer = ScriptMember("報告撰寫員", "撰寫市場調查摘要", [v1, v2, v3])

j2 = json.dumps({"issues": ["競品比較只提到綠野，沒有提到麥田燕麥拿鐵",
                            "沒有說明評論中 89 元與價目表 79 元的差異", "建議只有一項，太過單薄"],
                 "scores": {"accuracy": 4, "coverage": 2, "clarity": 4}}, ensure_ascii=False)
j3 = json.dumps({"issues": [], "scores": {"accuracy": 5, "coverage": 4, "clarity": 5}}, ensure_ascii=False)
judge = Judge(ScriptLLM([j2, j3]), REPORT_RUBRIC)

result = reflect_loop(writer, [checker, judge], TASK, REF)
print(result["status"], [(h["round"], h["score"]) for h in result["history"]])
print(writer.inputs[1].split("# 審查意見")[1])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [第 1 版] 分數 0.0，退件
#    - 數字 138 在參考資料中找不到
# [第 2 版] 分數 3.33，退件
#    - 競品比較只提到綠野，沒有提到麥田燕麥拿鐵
#    - 沒有說明評論中 89 元與價目表 79 元的差異
#    - 建議只有一項，太過單薄
# [第 3 版] 分數 4.67，通過
# passed [(1, 0.0), (2, 3.33), (3, 4.67)]
#
# - 數字 138 在參考資料中找不到
#
# 請依照審查意見修改，只輸出完整的新版本。
# ```
#
# ## 11.5 程式碼實作與解析
#
# ### STEP 1：準備測試案例
#
# 測試案例（Test Case）是輸入什麼、應該得到什麼的清單。我們用字典來描述：call 是要執行的程式，expect 是預期的回傳值，raises 則是預期會丟出的錯誤類型。

# %%
CASES = [
    {"call": "overtime_pay(0, 200)", "expect": 0},
    {"call": "overtime_pay(2, 200)", "expect": 536},
    {"call": "overtime_pay(3, 200)", "expect": 870},
    {"call": "overtime_pay(4, 183)", "expect": 1102},
    {"call": "overtime_pay(-1, 200)", "raises": "ValueError"},
    {"call": "overtime_pay(5, 200)", "raises": "ValueError"},
]

# %% [markdown]
# ### STEP 2：在獨立的行程中執行測試
#
# 模型寫出來的程式不能直接在我們自己的程式裡用 exec() 執行。它可能有無窮迴圈、可能語法錯誤，甚至可能刪除檔案。比較安全的做法是：把程式寫進一個暫存資料夾，用 subprocess 啟動另一個 Python 行程（Process）來執行，並設定逾時時間。就算它當掉或卡住，也不會拖垮我們的主程式。

# %%
import json, os, sys, subprocess, tempfile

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

# %% [markdown]
# 我們用三份有問題的程式測試它：一份邏輯錯誤（所有時數都用 1.34 倍）、一份無窮迴圈、一份語法錯誤：

# %%
buggy = """```python
def overtime_pay(hours, wage):
    return round(hours * wage * 1.34)
```"""
print(run_tests(extract_code(buggy), CASES))
print(run_tests("def overtime_pay(hours, wage):\n    while True:\n        pass\n", CASES, timeout=3))
print(run_tests("def overtime_pay(hours, wage)\n    return 0\n", CASES))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {'passed': 2, 'total': 6, 'failures': ['overtime_pay(3, 200)：預期回傳 870，實際回傳 804', 'overtime_pay(4, 183)：預期回傳 1102，實際回傳 981', 'overtime_pay(-1, 200)：預期丟出 ValueError，實際回傳 -268', 'overtime_pay(5, 200)：預期丟出 ValueError，實際回傳 1340']}
# {'passed': 0, 'total': 6, 'failures': ['執行超過 3 秒，可能有無窮迴圈']}
# {'passed': 0, 'total': 6, 'failures': ["import solution：SyntaxError: expected ':' (solution.py, line 1)"]}
# ```
#
# ### STEP 3：把測試包成審查員
#
# 為了放進 reflect_loop()，我們用同樣的 review() 介面把 run_tests() 包起來。測試失敗時，分數是通過的比例（0～1），這樣通過較多測試的版本分數比較高，但永遠不會超過通過所有測試、進入模型審查的版本。

# %%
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

# %% [markdown]
# ### STEP 4：組成開發團隊
#
# 程式碼審查員使用另一份評分標準。請注意它不檢查答案對不對，因為那是測試員的工作；它專心看測試看不出來的東西：可讀性與錯誤訊息。工程師先用 ScriptMember 代替，依序交出三版：第一版就是剛剛的 buggy，第二版邏輯正確但難以閱讀，第三版是修正後的版本。

# %%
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
coder = ScriptMember("工程師", "撰寫 Python 程式", [buggy, v2, v3])

j2 = json.dumps({"issues": ["參數名稱 h、w、a、b 無法看出意義，建議改為 hours、wage 等名稱",
                            "1.34、1.67、4 是魔術數字，建議定義成有名稱的常數",
                            "ValueError 沒有錯誤訊息，呼叫者不知道為什麼失敗"],
                 "scores": {"correctness": 5, "readability": 2, "robustness": 2}}, ensure_ascii=False)
j3 = json.dumps({"issues": [], "scores": {"correctness": 5, "readability": 5, "robustness": 4}},
                ensure_ascii=False)
judge_llm = ScriptLLM([j2, j3])

result = reflect_loop(coder, [TestRunner(CASES), Judge(judge_llm, CODE_RUBRIC)], TASK)
print(result["status"], "審查員被呼叫了", len(judge_llm.calls), "次")
print(extract_code(result["answer"]))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [第 1 版] 分數 0.33，退件
#    - 測試失敗：overtime_pay(3, 200)：預期回傳 870，實際回傳 804
#    - 測試失敗：overtime_pay(4, 183)：預期回傳 1102，實際回傳 981
#    - 測試失敗：overtime_pay(-1, 200)：預期丟出 ValueError，實際回傳 -268
#    - 測試失敗：overtime_pay(5, 200)：預期丟出 ValueError，實際回傳 1340
# [第 2 版] 分數 3.2，退件
#    - 參數名稱 h、w、a、b 無法看出意義，建議改為 hours、wage 等名稱
#    - 1.34、1.67、4 是魔術數字，建議定義成有名稱的常數
#    - ValueError 沒有錯誤訊息，呼叫者不知道為什麼失敗
# [第 3 版] 分數 4.8，通過
# passed 審查員被呼叫了 2 次
# FIRST_RATE = 1.34   # 前 2 小時的倍率
# SECOND_RATE = 1.67  # 第 3、4 小時的倍率
# MAX_HOURS = 4
#
# def overtime_pay(hours, wage):
#     """計算平日加班費，回傳四捨五入後的整數金額"""
#     if not 0 <= hours <= MAX_HOURS:
#         raise ValueError(f"平日加班時數必須介於 0 到 {MAX_HOURS} 小時，收到 {hours}")
#     first = min(hours, 2) * wage * FIRST_RATE
#     second = max(hours - 2, 0) * wage * SECOND_RATE
#     return round(first + second)
# ```
#
# ### STEP 5：換上 Qwen
#
# 最後，把工程師與審查員使用的模型換成 Qwen。工程師使用 RoleSpec 與 LLMWorker：

# %%
llm = QwenLLM("Qwen/Qwen3-4B-Instruct-2507")
CODER = RoleSpec(
    name="工程師", goal="依照需求撰寫正確、易讀的 Python 程式。",
    inputs="程式需求，以及可能存在的上一版程式與審查意見。",
    output_format="只輸出一個 ```python 程式碼區塊，不要任何說明文字。",
    rules=["只使用 Python 標準函式庫", "有審查意見時，逐條修正後輸出完整程式"])
coder = LLMWorker(llm, CODER, temperature=0.2)
judge = Judge(llm, CODE_RUBRIC)

result = reflect_loop(coder, [TestRunner(CASES), judge], TASK)
print(result["status"])
print(extract_code(result["answer"]))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [第 1 版] 分數 0.67，退件
#    - 測試失敗：overtime_pay(4, 183)：預期回傳 1102，實際回傳 1101.66
#    - 測試失敗：overtime_pay(5, 200)：預期丟出 ValueError，實際回傳 1538.0
# [第 2 版] 分數 4.6，通過
# passed
# def overtime_pay(hours, wage):
#     """計算平日加班費。"""
#     if hours < 0 or hours > 4:
#         raise ValueError("加班時數必須介於 0 到 4 小時")
#     first_two = min(hours, 2) * wage * 1.34
#     remaining = max(hours - 2, 0) * wage * 1.67
#     return round(first_two + remaining)
# ```
