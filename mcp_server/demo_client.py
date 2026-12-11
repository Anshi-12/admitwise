"""Connects to the AdmitWise MCP server over stdio, the way Claude Desktop or any MCP client
would, lists its tools and calls each one.

    python -m mcp_server.demo_client
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]

CALLS = [
    ("recommend_programs", {"field": "Computer Science", "gpa": 9.3, "gpa_scale": 10, "budget_usd": 140000,
                            "interests": "AI security, machine learning", "countries": ["US", "Canada", "UK", "Germany", "Australia"],
                            "english_test": "IELTS", "english_score": 7.5, "top_k": 5}),
    ("forecast_cost", {"program_id": "DE-TUM-MSCINF"}),
    ("ask_visa_question", {"question": "How long can I stay in the UK on a Graduate visa?", "country": "UK"}),
]


def show(name: str, data: dict) -> None:
    print(f"\n=== {name} ===")
    if "error" in data:
        print("error:", data["error"])
    elif name == "recommend_programs":
        print(data.get("constraints", {}) and data["constraints"]["summary"])
        for p in data["programs"]:
            print(f"  [{p['tier']:>6}] {p['score']:.2f}  {p['program']} - {p['university']} ({p['country']})")
    elif name == "forecast_cost":
        print(f"{data['program']} - {data['university']}")
        for s in data["series"]:
            if s["metric"] == "total_cost_usd":
                print(f"  {s['year']} {s['kind']:<8} ${s['value']:,.0f}  (80%: {s['low_80']:,.0f} - {s['high_80']:,.0f})")
    elif name == "ask_visa_question":
        print(data["answer"])
        for c in data["citations"]:
            print(f"  [{c['n']}] {c['title']} - {c['url']}")
    else:
        print(json.dumps(data, indent=2)[:1500])


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(ROOT))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            print("AdmitWise MCP server - tools:")
            for t in listed.tools:
                print(f"  - {t.name}: {(t.description or '').splitlines()[0]}")
            for name, args in CALLS:
                res = await session.call_tool(name, args)
                data = res.structured_content
                if data is None:
                    data = json.loads(res.content[0].text)
                if isinstance(data, dict) and set(data) == {"result"}:
                    data = data["result"]
                show(name, data)


if __name__ == "__main__":
    asyncio.run(main())
