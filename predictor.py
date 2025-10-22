import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from datetime import datetime, timedelta

class MarketPredictor:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.closing_prices = None
        self.feature_vectors = None
        self.labels = None

    def fetch_history(self, ticker="^GSPC", days=30):
        end = datetime.today()
        start = end - timedelta(days=days)

        data = yf.download(ticker, start=start, end=end, auto_adjust=False)

        # Print columns for debugging
        print("Columns returned by yfinance:", data.columns.tolist())

        # Flatten MultiIndex if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in data.columns]

        # Determine Close column
        if f'Close_{ticker}' in data.columns:
            close_col = f'Close_{ticker}'
        elif f'Adj Close_{ticker}' in data.columns:
            close_col = f'Adj Close_{ticker}'
        elif 'Close' in data.columns:
            close_col = 'Close'
        elif 'Adj Close' in data.columns:
            close_col = 'Adj Close'
        else:
            raise KeyError("No Close column found in downloaded data.")

        # Keep only date and Close
        self.closing_prices = data[[close_col]].reset_index()
        self.closing_prices.rename(columns={'Date': 'date', close_col: 'Close'}, inplace=True)

        print(self.closing_prices.head())
        return self.closing_prices

    def create_labels(self):
        self.labels = []
        for i in range(1, len(self.closing_prices)):
            # Scalar comparison
            prev = self.closing_prices['Close'].iloc[i - 1]
            curr = self.closing_prices['Close'].iloc[i]
            self.labels.append(1 if curr > prev else 0)

        print("First 10 labels:", self.labels[:10])
        return self.labels

    def add_features(self, sentiment_features_list):
        df = pd.DataFrame(sentiment_features_list)
        # Ensure same length as closing_prices
        if len(df) < len(self.closing_prices):
            df = df.reindex(range(len(self.closing_prices)), fill_value=0)
        self.feature_vectors = df
        return df

    def train_model(self):
        # Align features with labels (skip first row)
        features = self.feature_vectors.iloc[1:]
        labels = self.labels
        X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, shuffle=False)
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        print("Test Accuracy:", accuracy_score(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        return self.model

    def evaluate_model(self):
        features = self.feature_vectors.iloc[1:]
        labels = self.labels
        y_pred = self.model.predict(features)
        print("Full dataset accuracy:", accuracy_score(labels, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(labels, y_pred))

    def predict_tomorrow(self):
        last_row = self.feature_vectors.iloc[-1].values.reshape(1, -1)
        prediction = self.model.predict(last_row)[0]
        return "Bullish (Up)" if prediction == 1 else "Bearish (Down)"
