import re
from sklearn.base import BaseEstimator, TransformerMixin


class SupportTicketFeatureEngineer(BaseEstimator, TransformerMixin):
    urgent_pattern = re.compile(
        r"\b(urgent|outage|down|breach|critical|severe|failure|blocked|degraded)\b",
        flags=re.IGNORECASE,
    )

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        text_series = df["ticket_text"].fillna("").astype(str)

        df["text_length"] = text_series.str.len()
        df["urgent_keyword_count"] = text_series.apply(
            lambda value: len(self.urgent_pattern.findall(value))
        )
        df["vip_flag"] = df["customer_tier"].isin(["Gold", "Platinum"]).astype(int)
        df["impact_density"] = (
            df["affected_users"].fillna(0).astype(float)
            / df["sla_hours"].replace(0, 1).fillna(1).astype(float)
        )
        return df