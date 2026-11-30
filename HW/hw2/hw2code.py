import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)
    :param min_samples_leaf: минимальное число объектов в каждом из поддеревьев (по умолчанию 1)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector, dtype=float)
    n = len(feature_vector)

    order = np.argsort(feature_vector, kind="stable")
    features = feature_vector[order]
    targets = target_vector[order]

    boundary = features[1:] != features[:-1]
    n_left = np.arange(1, n)
    n_right = n - n_left
    boundary &= (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)

    if not boundary.any():
        return np.array([]), np.array([]), None, None

    thresholds = ((features[1:] + features[:-1]) / 2)[boundary]

    ones_left = np.cumsum(targets)[:-1][boundary]
    ones_right = targets.sum() - ones_left
    n_left = n_left[boundary]
    n_right = n_right[boundary]

    p_left = ones_left / n_left
    p_right = ones_right / n_right
    h_left = 1 - p_left ** 2 - (1 - p_left) ** 2
    h_right = 1 - p_right ** 2 - (1 - p_right) ** 2

    ginis = -(n_left / n) * h_left - (n_right / n) * h_right

    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(BaseEstimator, ClassifierMixin):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    def _make_terminal(self, node, sub_y):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if self.max_depth is not None and depth >= self.max_depth:
            self._make_terminal(node, sub_y)
            return
        if self.min_samples_split is not None and len(sub_y) < self.min_samples_split:
            self._make_terminal(node, sub_y)
            return

        min_leaf = 1 if self.min_samples_leaf is None else self.min_samples_leaf

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    current_click = clicks[key] if key in clicks else 0
                    ratio[key] = current_click / current_count
                sorted_categories = list(
                    map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                categories_map = dict(
                    zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array(
                    list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError

            if len(np.unique(feature_vector)) == 1:
                continue

            _, _, threshold, gini = find_best_split(
                feature_vector, sub_y, min_leaf)
            if threshold is None:
                continue
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            self._make_terminal(node, sub_y)
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self.feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split],
                       node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(
            split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self.feature_types[feature] == "real":
                go_left = x[feature] < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
