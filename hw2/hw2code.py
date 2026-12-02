import numpy as np
from collections import Counter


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
    :param min_samples_leaf: минимальное число объектов в каждом из поддеревьев, по умолчанию 1 (ограничения нет)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    x = np.asarray(feature_vector, dtype=float)
    y = np.asarray(target_vector) == 1
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    total = len(x)

    boundary = np.flatnonzero(x[1:] != x[:-1])
    n_left = boundary + 1
    n_right = total - n_left
    keep = (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
    boundary, n_left, n_right = boundary[keep], n_left[keep], n_right[keep]

    if boundary.size == 0:
        return np.array([]), np.array([]), None, None

    thresholds = (x[boundary] + x[boundary + 1]) / 2

    ones_cum = np.cumsum(y)
    ones_left = ones_cum[boundary]
    ones_right = ones_cum[-1] - ones_left

    p_left = ones_left / n_left
    p_right = ones_right / n_right
    h_left = 1 - p_left ** 2 - (1 - p_left) ** 2
    h_right = 1 - p_right ** 2 - (1 - p_right) ** 2
    ginis = -(n_left * h_left + n_right * h_right) / total

    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _make_leaf(self, sub_y, node):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            self._make_leaf(sub_y, node)
            return
        if self._max_depth is not None and depth >= self._max_depth:
            self._make_leaf(sub_y, node)
            return
        if self._min_samples_split is not None and len(sub_y) < self._min_samples_split:
            self._make_leaf(sub_y, node)
            return

        min_leaf = 1 if self._min_samples_leaf is None else self._min_samples_leaf

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            column = sub_X[:, feature]
            categories, ranks = None, None

            if feature_type == "real":
                feature_vector = column.astype(float)
            elif feature_type == "categorical":
                categories, inverse = np.unique(column, return_inverse=True)
                inverse = inverse.ravel()
                counts = np.bincount(inverse)
                clicks = np.bincount(inverse, weights=(sub_y == 1))
                ranks = np.empty(len(categories), dtype=int)
                ranks[np.argsort(clicks / counts, kind="stable")] = np.arange(len(categories))
                feature_vector = ranks[inverse].astype(float)
            else:
                raise ValueError

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, min_leaf)
            if threshold is None:
                continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                else:
                    threshold_best = categories[ranks < threshold].tolist()

        if feature_best is None:
            self._make_leaf(sub_y, node)
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = threshold_best
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] == "nonterminal":
            feature = node["feature_split"]
            if self._feature_types[feature] == "real":
                go_left = x[feature] < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        self._tree = {}
        self._fit_node(np.asarray(X), np.asarray(y), self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
