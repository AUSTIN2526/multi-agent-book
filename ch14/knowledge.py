from miniagents.rag import VectorStore, HybridRetriever, chunk_text

DOCS = {
    "交通局年報": (
        "晨曦市公共自行車「晨騎」於 2023 年上線，目前共有 320 座站點、4,800 輛自行車。"
        "2025 年全年騎乘量為 612 萬人次，較 2024 年成長 18%。"
        "每趟平均騎乘時間為 14 分鐘，八成以上的旅次在 30 分鐘內完成。"
        "上午 7 點至 9 點與下午 5 點至 7 點兩個尖峰時段，合計占全日騎乘量的 46%。"
        "位於捷運站 300 公尺內的站點雖然只占站點總數的三成，卻貢獻了 58% 的騎乘量。"
    ),
    "使用者問卷": (
        "交通局於 2025 年 10 月針對晨騎使用者進行問卷調查，共回收有效問卷 1,200 份。"
        "整體滿意度為 72%。"
        "最常見的抱怨依序為：尖峰時段捷運站無車可借（38%）、目的地站點無位可還（27%）、"
        "車輛故障未修復（19%）以及 App 操作不穩定（11%）。"
        "對於未來希望增加的服務，有 41% 的受訪者希望引進電動輔助自行車，"
        "33% 希望增加住宅區的站點。"
    ),
    "營運商報告": (
        "晨騎由晨光運輸公司負責營運。每輛車平均每日週轉 3.5 次。"
        "目前配置 12 輛調度車，主要在夜間把車輛從滿站載往空站，白天尖峰時段的調度能量明顯不足。"
        "車輛故障報修後，平均需要 2.6 天才能修復上線。"
        "2025 年營收為 1.9 億元，扣除成本後虧損 2,300 萬元。"
        "營運商計畫於 2026 年導入 600 輛電動輔助自行車，並把報修處理時間縮短到 1 天以內。"
    ),
    "議會紀錄": (
        "在 2025 年 11 月的市議會交通委員會中，多位議員質詢晨騎尖峰時段調度不足的問題。"
        "議員建議參考其他城市的做法，提供「還車獎勵」：使用者把車還到缺車站點時，每次折抵 5 元。"
        "交通局回應，將於 2026 年在 30 個捷運站周邊站點試辦還車獎勵，"
        "並要求營運商在尖峰時段增加白天調度班次。"
    ),
}

SEARCH_INSTRUCTION = "Given a research question, retrieve passages that help answer it"

def build_retriever(embedder, chunk_size=80):
    store = VectorStore(embedder, instruction=SEARCH_INSTRUCTION)
    for source, text in DOCS.items():
        chunks = chunk_text(text, chunk_size=chunk_size, overlap_sentences=0)
        store.add(chunks, [{"source": source, "chunk": i} for i in range(len(chunks))])
    return HybridRetriever(store)
