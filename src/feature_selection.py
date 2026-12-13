from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier


@dataclass
class FeatureSelectionResult:
    selected_names: list[str]
    importances: pd.Series


def select_features(
    X_train,
    y_train,
    feature_names: list[str],
    max_features: int = 40,
    random_state: int = 42,
) -> tuple[object, FeatureSelectionResult]:
    forest = RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=2,
        random_state=random_state,
    )
    forest.fit(X_train, y_train)
    limit = min(max_features, len(feature_names))
    importances = pd.Series(forest.feature_importances_, index=feature_names).sort_values(ascending=False)
    selector = SelectFromModel(
        forest,
        max_features=limit,
        threshold=-np.inf,
        prefit=True,
    )
    selected_names = importances.head(limit).index.tolist()
    return selector, FeatureSelectionResult(selected_names, importances)
