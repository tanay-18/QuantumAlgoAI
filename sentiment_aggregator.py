class SentimentAggregator:
    def trend(self,summarized_articles):
        sentiment_map={"Bullish":1,"Bearish":-1,"Neutral":0}
        scores=[]
        for article in summarized_articles:
            sentiment=article.get("sentiment","Neutral")
            scores.append(sentiment_map[sentiment])
        
        avg_score=sum(scores)/len(scores) if scores else 0
        sentiment_features = {
        "avg_score": avg_score,
        "bullish_count": scores.count(1),
        "bearish_count": scores.count(-1),
        "neutral_count": scores.count(0)
    }

        return sentiment_features,avg_score  