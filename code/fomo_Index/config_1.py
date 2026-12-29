STOCKS = {
    "AZN.L": "AstraZeneca",
    "BARC.L": "Barclays",
    "BP.L": "BP",
    "IAG.L": "International Airlines Group",
    "MKS.L": "Marks & Spencer",
    "NG.L": "National Grid",
    "NWG.L": "NatWest",
    "ULVR.L": "Unilever",
    "VOD.L": "Vodafone",
    "WEIR.L": "Weir Group",
    "WTB.L": "Whitbread",
    "WPP.L": "WPP"
}
MARKET_WEIGHTS = {'Momentum':.28,'Acceleration':.20,'RelVolume':.22,'Volatility':.10,'HighProximity':.20}
SOCIAL_WEIGHTS = {'Social_Sentiment':.4,'Social_Volume':.3,'Social_Engagement':.3}
NEWS_WEIGHTS = {'News_Sentiment':.7,'News_Volume':.3}
AI_WEIGHTS = {'Bluesky_AI_Score':.5,'News_AI_Score':.5}
CATEGORY_WEIGHTS = {'Market_Score':.4,'Daily_Social_Score':.25,'News_Score':.2,'AI_FOMO_Score':.15}
GROQ_MODEL = 'openai/gpt-oss-20b'
DIRECTIONAL_WEIGHTS = {
    "Momentum": 0.50,
    "Acceleration": 0.30,
    "HighProximity": 0.20
}
WEIGHT_ADJUSTMENT_CONFIG = {
    "horizon": 5,
    "rolling_window": 60,
    "min_observations": 30,
    "adjustment_frequency": 5,
    "directional_learning_rate": 0.02,
    "activity_learning_rate": 0.01,
    "category_learning_rate": 0.01,
    "min_weight": 0.05,
    "max_weight": 0.50,
    "min_directional_signal": 0.05,
    "min_future_return": 0.005
}