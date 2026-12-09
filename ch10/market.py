import time

REVIEWS = [
    {"rating": 5, "text": "燕麥味很濃，加在咖啡裡很順口，89 元一瓶還算可以接受。"},
    {"rating": 4, "text": "口感滑順，但甜度有點高，希望出無糖版本。"},
    {"rating": 2, "text": "瓶蓋很難打開，而且超商常常缺貨。"},
    {"rating": 5, "text": "全家人都愛喝，早餐配麥片剛剛好。"},
    {"rating": 3, "text": "味道不錯，但甜度太高，喝多了會膩。"},
    {"rating": 4, "text": "包裝好看，送禮也不錯，就是附近超商常缺貨。"},
]

SALES = {
    "超商": [1200, 1350, 1500, 1580],
    "量販店": [800, 780, 820, 790],
    "網路商店": [300, 420, 610, 850],
}
MONTHS = ["七月", "八月", "九月", "十月"]

PRICES = {
    "晨光燕麥奶": {"公司": "晨光食品", "售價": 79, "容量": "290ml", "特色": "原味、含糖"},
    "綠野燕麥飲": {"公司": "綠野飲品", "售價": 75, "容量": "290ml", "特色": "原味、無糖兩種"},
    "麥田燕麥拿鐵": {"公司": "麥田咖啡", "售價": 85, "容量": "300ml", "特色": "燕麥加咖啡"},
}

def search_reviews(keyword: str):
    """搜尋顧客評論，回傳包含關鍵字的評論與星等
    keyword: 要找的關鍵字，例如 甜、缺貨、價格，空字串代表全部
    """
    time.sleep(1)
    hits = [r for r in REVIEWS if keyword in r["text"]]
    avg = round(sum(r["rating"] for r in hits) / len(hits), 1) if hits else None
    return {"count": len(hits), "average_rating": avg, "reviews": hits}

def sales_summary(channel: str):
    """查詢某個通路最近四個月的銷售瓶數與成長率
    channel: 通路名稱，可用 超商、量販店、網路商店
    """
    time.sleep(1)
    if channel not in SALES:
        return {"error": f"沒有「{channel}」的資料，可用通路：{list(SALES)}"}
    data = SALES[channel]
    growth = round((data[-1] - data[0]) / data[0] * 100, 1)
    return {"channel": channel, "monthly": dict(zip(MONTHS, data)), "growth_percent": growth}

def lookup_product(name: str):
    """查詢商品的公司、售價、容量與特色
    name: 商品名稱，例如 晨光燕麥奶
    """
    time.sleep(1)
    return PRICES.get(name, {"error": f"找不到「{name}」，可查詢：{list(PRICES)}"})
