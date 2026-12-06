"""
MLSC PRACTICAL MASTER FILE
Experiments 1-8 | B.Tech Computer Engineering

Purpose:
    One-file, tagged revision collection for MLSC practical programs.

How to use:
    1. Install dependencies:
       python -m pip install numpy pandas matplotlib scikit-learn minisom scikit-fuzzy
    2. Keep required CSV files in the same folder as this script.
    3. Run:
       python MLSC_Practical_Master.py
    4. Select an experiment/program from the menu.

CSV files referenced in the practicals:
    Salary_dataset.csv, gender_submission.csv, heart.csv, tested.csv,
    Iris.csv, winequality-red.csv, Student_Performance.csv,
    student_performance.csv

Note:
    MiniSom and scikit-fuzzy are used only by the relevant programs.
    If a dataset or optional package is missing, the selected program
    will display an explanatory error.
"""

# ================================================================
# COMMON IMPORTS
# ================================================================
import sys


# ================================================================
# EXPERIMENT 1 - LINEAR REGRESSION & LOGISTIC REGRESSION
# Tags: #experiment-1 #linear-regression #logistic-regression
# ================================================================

def exp1_linear_regression_basic():
    """Linear regression using a small numerical dataset."""
    import numpy as np
    from sklearn.linear_model import LinearRegression

    X = np.array([2, 4, 6, 8, 10, 12]).reshape(-1, 1)
    y = [120, 180, 250, 320, 390, 450]

    model = LinearRegression().fit(X, y)
    print("Intercept:", model.intercept_)
    print("Slope:", model.coef_[0])
    print("Prediction:", model.predict([[14]])[0])


def exp1_linear_regression_salary():
    """Linear regression using Salary_dataset.csv."""
    import pandas as pd
    from sklearn.linear_model import LinearRegression

    df = pd.read_csv("Salary_dataset.csv")
    X, y = df[["YearsExperience"]], df["Salary"]

    model = LinearRegression().fit(X, y)
    print("Intercept:", model.intercept_)
    print("Slope:", model.coef_[0])
    print("Predicted salary:", model.predict([[6]])[0])


def exp1_logistic_regression_basic():
    """Logistic regression using a small numerical dataset."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    X = np.arange(1, 9).reshape(-1, 1)
    y = [0, 0, 0, 1, 1, 1, 1, 1]

    model = LogisticRegression().fit(X, y)
    test = [[2.5], [6.5]]
    print("Predictions:", model.predict(test))
    print("Probabilities:\n", model.predict_proba(test))


def exp1_logistic_regression_titanic():
    """Logistic regression using gender_submission.csv."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    df = pd.read_csv("gender_submission.csv")
    X, y = df[["PassengerId"]], df["Survived"]

    model = LogisticRegression().fit(X, y)
    test = [[893], [1306]]
    print("Predictions:", model.predict(test))
    print("Probabilities:\n", model.predict_proba(test))


# ================================================================
# EXPERIMENT 2 - PCA, SVD & LDA
# Tags: #experiment-2 #pca #svd #lda #dimensionality-reduction
# ================================================================

def exp2_pca():
    """PCA using the built-in Wine dataset; change X for another dataset."""
    from sklearn.datasets import load_wine
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    X = load_wine().data
    X_scaled = StandardScaler().fit_transform(X)

    reduced = PCA(n_components=2).fit_transform(X_scaled)
    print("Original:", X.shape)
    print("Reduced:", reduced.shape)


def exp2_svd():
    """Singular Value Decomposition and matrix reconstruction."""
    import numpy as np

    A = np.array([[4, 0], [3, -5]])
    U, S, VT = np.linalg.svd(A, full_matrices=False)
    reconstructed = U @ np.diag(S) @ VT

    print("U:\n", U)
    print("Singular values:", S)
    print("VT:\n", VT)
    print("Reconstructed:\n", np.round(reconstructed, 2))


def exp2_lda_basic():
    """LDA classification example for student pass/fail."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    X = [[2, 60], [3, 65], [4, 70], [7, 85], [8, 90], [9, 95]]
    y = [0, 0, 0, 1, 1, 1]
    model = LinearDiscriminantAnalysis().fit(X, y)

    for student in [[1, 55], [5, 75], [6, 80], [10, 100]]:
        result = "Pass" if model.predict([student])[0] else "Fail"
        print(student, ":", result)


def exp2_lda_wine():
    """LDA dimensionality reduction using the Wine dataset."""
    from sklearn.datasets import load_wine
    from sklearn.preprocessing import StandardScaler
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    data = load_wine()
    X = StandardScaler().fit_transform(data.data)
    lda = LinearDiscriminantAnalysis(n_components=2)
    reduced = lda.fit_transform(X, data.target)

    print("Original:", X.shape)
    print("Reduced:", reduced.shape)
    print("Variance ratio:", lda.explained_variance_ratio_)


# ================================================================
# EXPERIMENT 3 - SVM & RANDOM FOREST
# Tags: #experiment-3 #svm #random-forest #classification
# ================================================================

def exp3_svm_basic():
    """Linear SVM classification for student pass/fail."""
    from sklearn.svm import SVC

    X = [[2, 55], [3, 60], [4, 65], [6, 80], [7, 85], [8, 90]]
    y = [0, 0, 0, 1, 1, 1]
    model = SVC(kernel="linear").fit(X, y)

    print("Pass" if model.predict([[5, 75]])[0] else "Fail")


def exp3_svm_heart():
    """SVM classification using heart.csv."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score

    df = pd.read_csv("heart.csv")
    X, y = df.drop(columns="target"), df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = SVC(kernel="linear").fit(X_train, y_train)
    pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, pred) * 100, "%")


def exp3_svm_titanic():
    """SVM using Age and Sex columns from tested.csv."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score

    df = pd.read_csv("tested.csv")[["Age", "Sex", "Survived"]].dropna()
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    X, y = df[["Age", "Sex"]], df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = SVC(kernel="linear").fit(X_train, y_train)
    print("Accuracy:", accuracy_score(y_test, model.predict(X_test)) * 100)


def exp3_random_forest_basic():
    """Random Forest classification for student pass/fail."""
    from sklearn.ensemble import RandomForestClassifier

    X = [[2, 60], [3, 65], [4, 70], [5, 75],
         [6, 80], [7, 85], [8, 90], [9, 95]]
    y = [0, 0, 0, 1, 1, 1, 1, 1]

    model = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y)
    print("Prediction:", "Pass" if model.predict([[5, 80]])[0] else "Fail")


def exp3_random_forest_iris():
    """Random Forest classification using the Iris dataset."""
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, pred) * 100, "%")
    print("First prediction:", pred[0])


# ================================================================
# EXPERIMENT 4 - SELF ORGANIZING MAP (SOM)
# Tags: #experiment-4 #som #minisom #unsupervised-learning
# Install: python -m pip install minisom
# ================================================================

def exp4_som_basic():
    """SOM using a small two-feature dataset."""
    import numpy as np
    from minisom import MiniSom

    data = np.array([[150, 45], [160, 50], [170, 65],
                     [180, 75], [190, 90]])
    data = data / data.max(axis=0)

    som = MiniSom(2, 2, 2, sigma=1.0, learning_rate=0.5)
    som.random_weights_init(data)
    som.train(data, 100)

    for row in data:
        print(row, "->", som.winner(row))


def exp4_som_iris():
    """SOM using the Iris dataset."""
    import numpy as np
    from minisom import MiniSom
    from sklearn.datasets import load_iris

    iris = load_iris()
    data = iris.data / iris.data.max(axis=0)

    som = MiniSom(5, 5, 4, sigma=1.0, learning_rate=0.5)
    som.random_weights_init(data)
    som.train(data, 500)

    for row in data:
        print(row, "->", som.winner(row))


# ================================================================
# EXPERIMENT 5 - FUZZY SETS & FUZZY OPERATIONS
# Tags: #experiment-5 #fuzzy-sets #union #intersection #complement
# ================================================================

def exp5_fuzzy_set_operations():
    """Union, intersection and complements of two fuzzy sets."""
    X = ["A", "B", "C", "D", "E"]
    A = dict(zip(X, [0.2, 0.5, 0.8, 1.0, 0.6]))
    B = dict(zip(X, [0.7, 0.4, 0.5, 0.3, 0.9]))

    union = {k: max(A[k], B[k]) for k in X}
    intersection = {k: min(A[k], B[k]) for k in X}
    complement_A = {k: 1 - A[k] for k in X}
    complement_B = {k: 1 - B[k] for k in X}

    print("Union:", union)
    print("Intersection:", intersection)
    print("Complement A:", complement_A)
    print("Complement B:", complement_B)


def exp5_fuzzy_attendance():
    """Fuzzy membership values for attendance."""
    import pandas as pd

    df = pd.DataFrame({
        "Student": ["Amit", "Riya", "John", "Sara", "Rahul"],
        "Attendance": [35, 50, 65, 80, 95]
    })
    df["Low"] = (100 - df["Attendance"]) / 100
    df["High"] = df["Attendance"] / 100
    df["Union"] = df[["Low", "High"]].max(axis=1)
    df["Intersection"] = df[["Low", "High"]].min(axis=1)
    df["Complement_Low"] = 1 - df["Low"]
    df["Complement_High"] = 1 - df["High"]
    print(df)


def exp5_fuzzy_wine():
    """Fuzzy operations on existing wine membership columns."""
    import pandas as pd

    df = pd.read_csv("winequality-red.csv", sep=";")
    # The source practical assumes these membership columns already exist.
    if not {"Low_Alcohol", "High_Alcohol"}.issubset(df.columns):
        raise ValueError(
            "Create Low_Alcohol and High_Alcohol membership columns first."
        )

    df["Union"] = df[["Low_Alcohol", "High_Alcohol"]].max(axis=1)
    df["Intersection"] = df[["Low_Alcohol", "High_Alcohol"]].min(axis=1)
    df["Complement_Low"] = 1 - df["Low_Alcohol"]
    df["Complement_High"] = 1 - df["High_Alcohol"]
    print(df.head())


def exp5_fuzzy_iris_controller():
    """Compact fuzzy controller example using Iris measurements."""
    import pandas as pd
    import numpy as np
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl

    df = pd.read_csv("Iris.csv")
    if "SepalLengthCm" not in df.columns:
        df.columns = [
            "SepalLengthCm", "SepalWidthCm", "PetalLengthCm",
            "PetalWidthCm", "Species"
        ]

    sepal = ctrl.Antecedent(np.arange(4, 8.1, 0.1), "sepal")
    petal = ctrl.Antecedent(np.arange(1, 7.1, 0.1), "petal")
    flower = ctrl.Consequent(np.arange(0, 10.1, 0.1), "flower")

    sepal["Short"] = fuzz.trimf(sepal.universe, [4, 4, 5.5])
    sepal["Medium"] = fuzz.trimf(sepal.universe, [5, 6, 7])
    sepal["Long"] = fuzz.trimf(sepal.universe, [6.5, 8, 8])
    petal["Small"] = fuzz.trimf(petal.universe, [1, 1, 3])
    petal["Medium"] = fuzz.trimf(petal.universe, [2.5, 4, 5.5])
    petal["Large"] = fuzz.trimf(petal.universe, [5, 7, 7])
    flower["Small"] = fuzz.trimf(flower.universe, [0, 0, 4])
    flower["Medium"] = fuzz.trimf(flower.universe, [3, 5, 7])
    flower["Large"] = fuzz.trimf(flower.universe, [6, 10, 10])

    rules = [
        ctrl.Rule(sepal["Short"] & petal["Small"], flower["Small"]),
        ctrl.Rule(sepal["Medium"] & petal["Medium"], flower["Medium"]),
        ctrl.Rule(sepal["Long"] & petal["Large"], flower["Large"])
    ]
    sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))
    sim.input["sepal"] = float(df.loc[0, "SepalLengthCm"])
    sim.input["petal"] = float(df.loc[0, "PetalLengthCm"])
    sim.compute()
    print("Flower size:", round(sim.output["flower"], 2))


# ================================================================
# EXPERIMENT 6 - FUZZY CONTROLLER SYSTEM
# Tags: #experiment-6 #fuzzy-controller #temperature #alcohol
# ================================================================

def exp6_temperature_fan_controller():
    """Temperature-based fan speed controller."""
    temperature = int(input("Enter Temperature: "))

    if temperature <= 15:
        fan_speed = "LOW"
    elif temperature <= 30:
        fan_speed = "MEDIUM"
    else:
        fan_speed = "HIGH"

    print("Temperature:", temperature, "degree Celsius")
    print("Fan Speed:", fan_speed)


def exp6_alcohol_quality_controller():
    """Alcohol-based quality controller using winequality-red.csv."""
    import pandas as pd

    df = pd.read_csv("winequality-red.csv", sep=";")

    def fuzzy_controller(alcohol):
        if alcohol < 10:
            return "Low Quality"
        elif alcohol < 12:
            return "Medium Quality"
        return "High Quality"

    df["Controller_Output"] = df["alcohol"].apply(fuzzy_controller)
    print(df[["alcohol", "Controller_Output"]].head(15))


# ================================================================
# EXPERIMENT 7 - NEWTON'S METHOD & REGRESSION CALCULATION
# Tags: #experiment-7 #newtons-method #optimization #linear-regression
# ================================================================

def newton_method(x, first_derivative, second_derivative, iterations=9):
    """Reusable Newton iteration routine."""
    print("Iteration\t x")
    for i in range(iterations):
        print(i + 1, "\t\t", round(x, 2))
        x = x - first_derivative(x) / second_derivative(x)


def exp7_newton_examples():
    """Newton's method examples shown in the practical."""
    print("\nExample 1")
    newton_method(7, lambda x: 2*x + 4, lambda x: 2)

    print("\nExample 2")
    newton_method(
        10,
        lambda x: 4*x**3 - 9*x**2,
        lambda x: 12*x**2 - 18*x
    )

    print("\nExample 3")
    newton_method(5, lambda x: 2*(x - 6) + 1, lambda x: 2)


def exp7_manual_linear_regression():
    """Manual slope/intercept calculation using Student_Performance.csv."""
    import pandas as pd

    df = pd.read_csv("Student_Performance.csv")
    x = df["Hours Studied"].values
    y = df["Performance Index"].values

    x_mean, y_mean = x.mean(), y.mean()
    numerator = sum((x - x_mean) * (y - y_mean))
    denominator = sum((x - x_mean) ** 2)

    m = numerator / denominator
    c = y_mean - m * x_mean

    print("Slope:", round(m, 4))
    print("Intercept:", round(c, 4))
    print("Predicted score:", round(m * 20 + c, 2))


# ================================================================
# EXPERIMENT 8 - GENETIC ALGORITHM
# Tags: #experiment-8 #genetic-algorithm #optimization
# ================================================================

def genetic_algorithm(size, fitness, population_size=6, generations=5):
    """Simple genetic algorithm using selection, crossover and mutation."""
    import random

    population = [random.randint(0, size - 1)
                  for _ in range(population_size)]

    for generation in range(generations):
        print("\nGeneration:", generation + 1)
        for item in population:
            print(item, "Fitness:", fitness(item))

        parents = sorted(population, key=fitness, reverse=True)[:2]
        child1 = (parents[0] + parents[1]) // 2
        child2 = parents[0]

        if random.random() < 0.3:
            child1 = random.randint(0, size - 1)
        if random.random() < 0.3:
            child2 = random.randint(0, size - 1)

        population = parents + [child1, child2]
        while len(population) < population_size:
            population.append(random.randint(0, size - 1))

    return max(population, key=fitness)


def exp8_genetic_algorithm_basic():
    """Genetic algorithm example with fitness function f(x) = x squared."""
    best = genetic_algorithm(32, lambda x: x * x)
    print("\nBest solution:", best)
    print("Maximum fitness:", best * best)


def exp8_genetic_algorithm_student_csv():
    """Genetic algorithm selecting a student with a high FinalGrade."""
    import pandas as pd

    df = pd.read_csv("student_performance.csv")
    best_index = genetic_algorithm(
        len(df), lambda index: df.loc[index, "FinalGrade"]
    )
    print(df.loc[best_index])


# ================================================================
# MAIN MENU
# Tags: #menu #run-practical
# ================================================================

PROGRAMS = {
    "1": ("Exp 1.1 - Linear Regression (basic)", exp1_linear_regression_basic),
    "2": ("Exp 1.2 - Linear Regression (Salary CSV)", exp1_linear_regression_salary),
    "3": ("Exp 1.3 - Logistic Regression (basic)", exp1_logistic_regression_basic),
    "4": ("Exp 1.4 - Logistic Regression (Titanic CSV)", exp1_logistic_regression_titanic),
    "5": ("Exp 2.1 - PCA", exp2_pca),
    "6": ("Exp 2.2 - SVD", exp2_svd),
    "7": ("Exp 2.3 - LDA (basic)", exp2_lda_basic),
    "8": ("Exp 2.4 - LDA (Wine)", exp2_lda_wine),
    "9": ("Exp 3.1 - SVM (basic)", exp3_svm_basic),
    "10": ("Exp 3.2 - SVM (Heart CSV)", exp3_svm_heart),
    "11": ("Exp 3.3 - SVM (Titanic CSV)", exp3_svm_titanic),
    "12": ("Exp 3.4 - Random Forest (basic)", exp3_random_forest_basic),
    "13": ("Exp 3.5 - Random Forest (Iris)", exp3_random_forest_iris),
    "14": ("Exp 4.1 - SOM (basic)", exp4_som_basic),
    "15": ("Exp 4.2 - SOM (Iris)", exp4_som_iris),
    "16": ("Exp 5.1 - Fuzzy Set Operations", exp5_fuzzy_set_operations),
    "17": ("Exp 5.2 - Fuzzy Attendance", exp5_fuzzy_attendance),
    "18": ("Exp 5.3 - Fuzzy Wine Operations", exp5_fuzzy_wine),
    "19": ("Exp 5.4 - Fuzzy Iris Controller", exp5_fuzzy_iris_controller),
    "20": ("Exp 6.1 - Temperature Fan Controller", exp6_temperature_fan_controller),
    "21": ("Exp 6.2 - Alcohol Quality Controller", exp6_alcohol_quality_controller),
    "22": ("Exp 7.1 - Newton's Method", exp7_newton_examples),
    "23": ("Exp 7.2 - Manual Linear Regression", exp7_manual_linear_regression),
    "24": ("Exp 8.1 - Genetic Algorithm", exp8_genetic_algorithm_basic),
    "25": ("Exp 8.2 - Genetic Algorithm (Student CSV)", exp8_genetic_algorithm_student_csv),
}


def main():
    """Display program list and run the selected practical."""
    print("\n========== MLSC PRACTICAL MASTER FILE ==========")
    for key, (name, _) in PROGRAMS.items():
        print(f"{key:>2}. {name}")
    print(" 0. Exit")

    while True:
        choice = input("\nSelect program number (0 to exit): ").strip()
        if choice == "0":
            print("Good luck with your practical exam!")
            break
        if choice not in PROGRAMS:
            print("Invalid choice. Please select a number from the menu.")
            continue

        name, function = PROGRAMS[choice]
        print(f"\n--- {name} ---")
        try:
            function()
        except ModuleNotFoundError as error:
            print(f"Missing package: {error.name}")
            print("Install it using: python -m pip install PACKAGE_NAME")
        except FileNotFoundError as error:
            print(f"Required CSV file not found: {error.filename}")
            print("Place the required CSV file in the same folder as this script.")
        except Exception as error:
            print("Program error:", error)


if __name__ == "__main__":
    main()
