import streamlit as st
from datetime import timedelta
from MarketNews_agent import NewsAgent
from sentiment_aggregator import SentimentAggregator
from predictor import MarketPredictor

# -------------------------------
# Initialize agents
# -------------------------------
agent = NewsAgent()
aggregator = SentimentAggregator()
predictor = MarketPredictor()

# -------------------------------
# S&P 500 sample tickers
# -------------------------------
sp500 = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corp.",
    "GOOGL": "Alphabet Inc.",
    "AMZN": "Amazon.com Inc.",
    "TSLA": "Tesla Inc."
}
tickers = list(sp500.keys())

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("S&P 500 Stock Advisor")
st.write("Get a buy/sell recommendation based on recent news sentiment and historical prices.")

# Stock selection
stock = st.selectbox("Select a stock:", tickers)
company_name = sp500[stock]
st.write(f"You selected: **{company_name} ({stock})**")

# Run analysis button
if st.button("Get Recommendation"):
    st.info(f"Fetching historical prices and news for {company_name}...")
    
    try:
        # Fetch last 30 days of stock prices
        closing_prices = predictor.fetch_history(stock, days=30)
        predictor.create_labels()
        
        # Calculate sentiment features
        sentiment_features_list = []
        for i in range(len(closing_prices)):
            date = closing_prices['date'][i].strftime("%Y-%m-%d")
            next_day = (closing_prices['date'][i] + timedelta(days=1)).strftime("%Y-%m-%d")
            st.write(f"Fetching news for {date}...")

            try:
                articles = agent.get_finance_news(from_date=date, to_date=next_day, limit=3)
                if not articles:
                    features = {"avg_score": 0, "bullish_count": 0, "bearish_count": 0, "neutral_count": 0}
                else:
                    summaries = agent.summarize_articles(articles)
                    features, _ = aggregator.trend(summaries)
            except Exception as e:
                st.warning(f"Error fetching/summarizing news for {date}: {e}")
                features = {"avg_score": 0, "bullish_count": 0, "bearish_count": 0, "neutral_count": 0}

            sentiment_features_list.append(features)

        # Train model & evaluate
        predictor.add_features(sentiment_features_list)
        predictor.train_model()
        predictor.evaluate_model()

        # Predict tomorrow
        recommendation = predictor.predict_tomorrow()
        st.success(f"**Recommended action for {company_name}: {recommendation}**")

    except Exception as e:
        st.error(f"An error occurred: {e}")