import xgboost as xgb
from sklearn.datasets import make_classification
import sys
try:
    X, y = make_classification(n_samples=500, n_features=10, random_state=0)
    model = xgb.XGBClassifier(n_estimators=20, max_depth=3, tree_method='hist', device='cuda')
    model.fit(X, y)
    pred = model.predict(X[:5])
    assert len(pred) == 5
    print("smoke_gpu OK")
except Exception as e:
    import traceback; traceback.print_exc(); sys.exit(1)
