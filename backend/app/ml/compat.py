"""CatBoost predates sklearn 1.6's ``__sklearn_tags__`` protocol, which breaks cross_validate,
Pipelines and clone(). These subclasses add the missing tags. They live at module level so
pickled models can be loaded again."""
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.utils import ClassifierTags, InputTags, RegressorTags, Tags, TargetTags


class SkCatBoostClassifier(CatBoostClassifier):
    def __sklearn_tags__(self):
        return Tags(estimator_type="classifier", target_tags=TargetTags(required=True),
                    classifier_tags=ClassifierTags(), input_tags=InputTags(allow_nan=True))


class SkCatBoostRegressor(CatBoostRegressor):
    def __sklearn_tags__(self):
        return Tags(estimator_type="regressor", target_tags=TargetTags(required=True),
                    regressor_tags=RegressorTags(), input_tags=InputTags(allow_nan=True))
