import requests
from dotenv import load_dotenv
import os
import openai
import json
from datetime import datetime, timedelta

load_dotenv()

NEWS_API_KEY = os.getenv("NEWS_API")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_API_KEY

class NewsAgent:
    def __init__(self, news_api_key=NEWS_API_KEY, gpt_api_key=OPENAI_API_KEY):
        self.news_api_key = news_api_key
        self.gpt_api_key = gpt_api_key
        openai.api_key = self.gpt_api_key
    def get_finance_news(self, query=None, from_date=None, to_date=None, limit=3):
        if not query:
            query = "(stock market OR equities OR inflation OR interest rates OR Federal Reserve OR earnings OR GDP OR recession)"
        
        url = f"https://newsapi.org/v2/everything?q={query}&language=en&sortBy=relevancy&pageSize={limit}"

        if from_date:
            url += f"&from={from_date}"
        if to_date:
            url += f"&to={to_date}"

        url += f"&apiKey={self.news_api_key}"

        response = requests.get(url)
        if response.status_code != 200:
            raise Exception(f"NewsAPI request failed: {response.status_code} - {response.text}")

        data = response.json()
        articles = []
        for item in data.get("articles", []):
            articles.append({
                "title": item["title"],
                "description": item["description"] or "",
                "source": item["source"]["name"],
                "url": item["url"],
                "publishedAt": item["publishedAt"]
            })
        return articles


    def summarize_articles(self, articles):
        summaries = []
        for article in articles:
            prompt = f"""
You are a financial news analyst. Summarize only if relevant to stock market movement.

Article:
Title: {article['title']}
Description: {article['description']}

Return strict JSON:
{{
  "summary": "2-sentence summary of how it might impact the market",
  "sentiment": "Bullish/Bearish/Neutral",
  "reason": "short reason for sentiment"
}}
"""
            response = openai.ChatCompletion.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200
            )

            content = response.choices[0].message.content.strip()
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                result = {"summary": content, "sentiment": "Neutral", "reason": "Parsing failed"}

            summaries.append({
                "title": article['title'],
                "source": article['source'],
                "url": article['url'],
                "publishedAt": article['publishedAt'],
                **result
            })
        return summaries
