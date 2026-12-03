import os
import re
import smtplib
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.header import Header
from email.mime.text import MIMEText
from email.utils import parsedate_to_datetime
import feedparser
import requests

# ================= 基础配置 =================
# 免费层推荐 gemini-2.5-flash；如果已领取 Pro 额度且追求极致深度推演，可改为 gemini-2.5-pro
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
LOOKBACK_HOURS = 48  # 抓取过去 48 小时内的最新动态（避免跨时区漏抓）

def google_news_rss(query, lang="en"):
    encoded = urllib.parse.quote(query)
    if lang == "zh":
        return f"https://news.google.com/rss/search?q={encoded}&hl=zh-CN&gl=CN&ceid=CN:zh-Hans"
    return f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"

# ================= 多源分层抓取清单 =================
SOURCES = [
    # 1. AI Infra & 推理加速核心仓库 Releases
    ("GitHub Release", "https://github.com/vllm-project/vllm/releases.atom"),
    ("GitHub Release", "https://github.com/sgl-project/sglang/releases.atom"),
    ("GitHub Release", "https://github.com/NVIDIA/TensorRT-LLM/releases.atom"),
    ("GitHub Release", "https://github.com/ggml-org/llama.cpp/releases.atom"),
    ("GitHub Release", "https://github.com/kvcache-ai/Mooncake/releases.atom"),
    ("GitHub Release", "https://github.com/triton-lang/triton/releases.atom"),
    ("GitHub Release", "https://github.com/Dao-AILab/flash-attention/releases.atom"),
    ("GitHub Release", "https://github.com/anthropics/claude-code/releases.atom"),
    ("GitHub Release", "https://github.com/openai/openai-agents-python/releases.atom"),
    ("GitHub Release", "https://github.com/langchain-ai/langgraph/releases.atom"),

    # 2. 官方工程博客 & 高信噪比技术社区
    ("Tech Blog", "https://developer.nvidia.com/blog/feed/"),
    ("Tech Blog", "https://openai.com/news/rss.xml"),
    ("Tech Blog", "https://huggingface.co/blog/feed.xml"),
    ("Hardware", "https://www.servethehome.com/feed/"),
    ("Hacker News", "https://hnrss.org/newest?q=AI+OR+LLM+OR+GPU+OR+vLLM+OR+SGLang+OR+Agent+OR+Harness&points=80"),

    # 3. arXiv 底层系统与硬件架构论文
    ("arXiv cs.DC", "https://rss.arxiv.org/rss/cs.DC"),
    ("arXiv cs.AR", "https://rss.arxiv.org/rss/cs.AR"),

    # 4. 全球算力芯片与硬件生态（不限厂商，泛化 + 全梯队覆盖）
    ("Global Chips", google_news_rss('("AI chip" OR "AI accelerator" OR GPU OR TPU OR Trainium OR Groq OR Cerebras OR Tenstorrent OR ROCm OR CUDA OR HBM OR NVLink OR UALink) when:2d', "en")),
    ("CN Chips", google_news_rss('(国产算力 OR 国产GPU OR AI芯片 OR 算力卡 OR 昇腾 OR 寒武纪 OR 沐曦 OR 摩尔线程 OR 壁仞 OR 燧原 OR 天数智芯 OR 海光 OR 昆仑芯 OR 平头哥 OR 推理芯片) when:2d', "zh")),

    # 5. 大模型、推理加速、Agent & Harness
    ("LLM & Infra", google_news_rss('("inference engine" OR "KV cache" OR "speculative decoding" OR "AI infra" OR vLLM OR SGLang OR "agent harness" OR "AI agent") when:2d', "en")),
    ("CN AI Infra", google_news_rss('(大模型 OR 推理加速 OR "AI Infra" OR Agent OR Harness OR 算力集群 OR 超节点) when:2d', "zh")),

    # 6. 头部厂商高管最新发声
    ("Exec Voices EN", google_news_rss('("Jensen Huang" OR "Sam Altman" OR "Dario Amodei" OR "Demis Hassabis" OR "Lisa Su" OR "Satya Nadella" OR "Andrej Karpathy" OR "Mark Zuckerberg") AI when:2d', "en")),
    ("Exec Voices CN", google_news_rss('(黄仁勋 OR 奥特曼 OR 阿莫代伊 OR 苏姿丰 OR 梁文锋 OR 任正非 OR 马斯克) AI when:2d', "zh")),
]

ARXIV_KEYWORDS = [
    "llm", "inference", "kv cache", "moe", "mixture of experts", "quantization",
    "speculative", "gpu", "npu", "accelerator", "kernel", "triton", "attention",
    "agent", "serving", "disaggregat", "fp8", "fp4", "all-to-all", "scheduling"
]

def parse_entry_time(entry):
    for field in ("published_parsed", "updated_parsed"):
        t = entry.get(field)
        if t:
            return datetime(*t[:6], tzinfo=timezone.utc)
    for field in ("published", "updated"):
        raw = entry.get(field)
        if raw:
            try:
                dt = parsedate_to_datetime(raw)
                return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
            except Exception:
                pass
    return None

def clean_html(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def fetch_single_source(category, url, cutoff):
    items = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; AIInfraBriefingBot/1.0)"}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        feed = feedparser.parse(resp.content)
        for entry in feed.entries[:12]:
            dt = parse_entry_time(entry)
            if dt and dt < cutoff:
                continue
            title = clean_html(entry.get("title", ""))
            link = entry.get("link", "").strip()
            summary = clean_html(entry.get("summary", "") or entry.get("description", ""))[:450]

            # arXiv 只保留与 AI Infra / 推理 / 硬件 / Agent 强相关的论文
            if category.startswith("arXiv"):
                haystack = f"{title} {summary}".lower()
                if not any(kw in haystack for kw in ARXIV_KEYWORDS):
                    continue

            if title and link:
                date_str = dt.strftime("%Y-%m-%d %H:%M UTC") if dt else "Recent"
                items.append({
                    "category": category,
                    "title": title,
                    "link": link,
                    "summary": summary,
                    "date": date_str,
                })
    except Exception as e:
        print(f"[WARN] 抓取失败 ({category}) {url}: {e}")
    return items

def collect_all_news():
    cutoff = datetime.now(timezone.utc) - timedelta(hours=LOOKBACK_HOURS)
    all_items = []
    seen_keys = set()

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(fetch_single_source, cat, url, cutoff) for cat, url in SOURCES]
        for f in as_completed(futures):
            for item in f.result():
                key = item["link"].split("?")[0]
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_items.append(item)

    print(f"[INFO] 共收集到 {len(all_items)} 条去重后的近期资讯")
    return all_items

def build_prompt(items, today_str):
    # 控制输入上下文长度，优先保留各类别代表条目
    formatted = []
    for idx, it in enumerate(items[:100], 1):
        formatted.append(
            f"{idx}. [{it['category']}] {it['title']}\n"
            f"   时间: {it['date']} | 链接: {it['link']}\n"
            f"   摘要: {it['summary']}"
        )
    raw_feed_text = "\n\n".join(formatted)

    return f"""你是一位拥有 10 年经验的资深 AI Infra 架构师兼科技主笔。今天是 {today_str}。
请你基于下方抓取到的过去 48 小时原始素材，并**结合你联网搜索（Google Search）补充到的最新重磅动态**，为一位 AI Infra 从业者撰写一份【高信息密度、带深度对比与发散思考】的中文每日早报。

### 核心关注领域
1. **AI Infra 与推理加速**：vLLM、SGLang、TensorRT-LLM、llama.cpp、Mooncake、PD 分离、KV Cache 优化、投机解码、MoE 通信、Kernel/Triton 优化、分布式训练与调度集群。
2. **全球算力芯片与硬件生态（不限厂商，全面覆盖）**：
   - 海外 GPU / ASIC / 专用芯片（NVIDIA、AMD、Intel、Google TPU、AWS Trainium、Groq、Cerebras、Tenstorrent、Broadcom 等）；
   - 国内全梯队算力芯片（昇腾、寒武纪、沐曦、摩尔线程、壁仞、燧原、天数智芯、海光、昆仑芯、平头哥等）；
   - 底层生态（CUDA / ROCm / CANN、HBM、NVLink / UALink / RoCE、超节点与液冷）。
3. **大模型、Agent 与 Harness**：前沿模型发布、Agent 架构、Agent Harness 工程（沙箱、评测、上下文管理、MCP、Tool Use 落地）。
4. **头部厂商高管最新发声**：黄仁勋、Sam Altman、Dario Amodei、Demis Hassabis、Lisa Su、Satya Nadella、梁文锋、Karpathy 等人的最新访谈、演讲、播客核心观点与信号。

### 写作与深度要求（非常重要！）
- **严禁水文**：过滤掉泛消费级 AI 应用、纯公关软文、无技术含量的普通融资消息。
- **精选 6~9 条最具价值的深度条目**，按以下 4 个版块组织（如果某个版块当天确实无重要更新，请主动用联网搜索补齐近期 48 小时内的真实动态，绝不编造假新闻）：
  1. `⚙️ AI Infra 与推理加速`
  2. `💻 全球算力芯片与硬件生态`
  3. `🤖 大模型、Agent 与 Harness`
  4. `🎙️ 头部高管发声与战略风向`
- **单条篇幅要充实详细**，每条必须包含以下结构：
  - **核心详情（150~250字）**：讲清楚背景、具体技术改动/参数指标/事件来龙去脉，不要只用一两句话敷衍。
  - **🧠 深度点评（三段式，思维要发散有洞见）**：
    - **📈 纵向演进**：对比它自己以前的版本或历史痛点，这次到底解决了什么卡点、进步在哪？
    - **⚖️ 横向对比**：对比同赛道竞品或替代方案（例如 vLLM vs SGLang/TRT-LLM；某国产卡 vs NVIDIA/AMD/其他国产卡；某 Agent Harness vs 主流方案），各自优劣势与生态位差异是什么？
    - **🔭 发散思考**：跳出单条新闻，延伸推演它对 AI Infra 集群架构、算力成本、异构混部、商业格局或未来 6~12 个月技术演进的深层影响。
  - **原文链接**：保留真实可点击的 `<a>` 原文链接。

### 输出格式要求（直接用于 QQ 邮箱 HTML 渲染）
- **只输出纯 HTML 片段**（不要包含 `<html>`、`<body>` 标签，也不要用 ```html 代码块包裹）。
- 所有样式必须使用 **内联 CSS（inline `style="..."`）**，不要使用 `<style>` 标签或 Tailwind 类名（因为 QQ 邮箱会过滤外部样式）。
- 视觉规范：
  - 每个版块用白色卡片容器：`background:#ffffff; border:1px solid #e5e7eb; border-radius:12px; padding:20px; margin-bottom:20px;`
  - 版块标题：`font-size:17px; font-weight:700; color:#111827; border-bottom:2px solid #f3f4f6; padding-bottom:10px; margin:0 0 16px 0;`
  - 每条新闻卡片：`background:#f9fafb; border:1px solid #e5e7eb; border-radius:10px; padding:16px; margin-bottom:16px;`
  - 新闻标题链接：`font-size:15px; font-weight:700; color:#1d4ed8; text-decoration:none;`
  - 深度点评盒子：`background:#ffffff; border-left:4px solid #2563eb; border-radius:6px; padding:12px 14px; margin-top:12px; font-size:13px; line-height:1.75; color:#374151;`
  - 正文字体大小 `14px`，行高 `1.75`，段落之间留足呼吸感。

---
### 原始抓取素材如下：
{raw_feed_text}
"""

def call_gemini(prompt):
    api_key = os.environ["GEMINI_API_KEY"]
    # 候选模型池：主模型繁忙(503)或限流(429)时自动切换备用模型
    candidate_models = []
    for m in [GEMINI_MODEL, "gemini-3.6-flash", "gemini-3.5-flash-lite"]:
        if m and m not in candidate_models:
            candidate_models.append(m)

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 8192,
        },
    }

    last_err = None
    for model in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        for attempt in range(1, 4):
            print(f"[INFO] 正在调用 {model}（第 {attempt} 次尝试）...")
            try:
                resp = requests.post(url, json=payload, timeout=180)
                if resp.status_code == 200:
                    data = resp.json()
                    parts = data["candidates"][0]["content"]["parts"]
                    html_fragment = "".join(p.get("text", "") for p in parts).strip()
                    html_fragment = re.sub(r"^```html\s*", "", html_fragment)
                    html_fragment = re.sub(r"\s*```$", "", html_fragment)
                    print(f"[INFO] {model} 生成成功！")
                    return html_fragment, model

                print(f"[WARN] {model} 返回 {resp.status_code}: {resp.text[:200]}")
                last_err = f"{model} HTTP {resp.status_code}"
                if resp.status_code in (429, 500, 503):
                    time.sleep(12 * attempt)
                else:
                    break  # 404/400 等非临时错误，直接换下一个模型
            except Exception as e:
                print(f"[WARN] {model} 请求异常: {e}")
                last_err = str(e)
                time.sleep(10)

    raise RuntimeError(f"所有候选模型均调用失败，最后错误: {last_err}")

def wrap_email_html(content_html, today_str, total_scanned):
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8" /></head>
<body style="margin:0; padding:0; background-color:#f3f4f6; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'PingFang SC','Microsoft YaHei',sans-serif; color:#1f2937;">
  <div style="max-width:740px; margin:0 auto; padding:24px 14px;">
    <!-- 顶部头图卡片 -->
    <div style="background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 100%); border-radius:14px; padding:24px; color:#ffffff; margin-bottom:20px;">
      <div style="font-size:12px; letter-spacing:1px; color:#93c5fd; font-weight:600; margin-bottom:8px;">
        AI INFRA DAILY BRIEFING · 深度研报版
      </div>
      <div style="font-size:22px; font-weight:700; line-height:1.35; margin-bottom:10px;">
        AI Infra 每日早报（{today_str}）
      </div>
      <div style="font-size:13px; color:#dbeafe; line-height:1.6;">
        覆盖：推理加速 · 全球算力芯片与生态 · 大模型 / Agent / Harness · 头部高管发声<br/>
        本期扫描原始源条目：<strong>{total_scanned}</strong> 条 &nbsp;|&nbsp; 生成引擎：{GEMINI_MODEL}（含联网补盲）
      </div>
    </div>

    <!-- 正文内容 -->
    {content_html}

    <!-- 页脚 -->
    <div style="text-align:center; font-size:12px; color:#6b7280; padding:12px 0;">
      由 GitHub Actions + Gemini 自动生成 · 每日定时推送至 QQ 邮箱
    </div>
  </div>
</body>
</html>"""

def send_qq_email(subject, html_body):
    qq_email = os.environ["QQ_EMAIL"]
    auth_code = os.environ["QQ_AUTH_CODE"]

    msg = MIMEText(html_body, "html", "utf-8")
    msg["From"] = qq_email
    msg["To"] = qq_email
    msg["Subject"] = Header(subject, "utf-8")

    with smtplib.SMTP_SSL("smtp.qq.com", 465) as server:
        server.login(qq_email, auth_code)
        server.sendmail(qq_email, [qq_email], msg.as_string())
    print("[INFO] QQ 邮箱发送成功！")

if __name__ == "__main__":
    bj_tz = timezone(timedelta(hours=8))
    today_str = datetime.now(bj_tz).strftime("%Y-%m-%d")

    items = collect_all_news()
    # 精选前 60 条喂给模型，避免单次 Prompt 过大触发免费层 TPM 限流
    prompt = build_prompt(items[:60], today_str)
    content_html, used_model = call_gemini(prompt)
    full_html = wrap_email_html(content_html, today_str, len(items))

    send_qq_email(f"【AI Infra 深度早报】{today_str}", full_html)