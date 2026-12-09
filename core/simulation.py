"""Simulates a DR screening camp using the model's measured test-set errors."""
import numpy as np

LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

# Confusion matrix from the Colab test set (rows = true grade, columns = predicted grade)
TEST_CONFUSION = np.array([
    [253, 18, 0, 0, 0],
    [2, 45, 9, 0, 0],
    [6, 51, 83, 6, 4],
    [1, 4, 16, 6, 2],
    [1, 21, 16, 2, 4],
])

# Assumed screening population (adjustable in the app). Not taken from the dataset.
DEFAULT_PREVALENCE = [0.80, 0.08, 0.06, 0.03, 0.03]


def row_normalize(matrix):
    matrix = np.asarray(matrix, dtype=float)
    return matrix / matrix.sum(axis=1, keepdims=True)


def simulate_camp(n_people, prevalence, confusion=TEST_CONFUSION, refer_from_grade=1,
                  specialist_per_day=40, seed=42):
    """
    Each person gets a true grade from `prevalence`, then the model's predicted grade is
    drawn from the matching row of `confusion`. A person is referred if the predicted
    grade is >= refer_from_grade. Referable DR means Moderate (grade 2) or worse.
    """
    prevalence = np.asarray(prevalence, dtype=float)
    if prevalence.shape != (5,) or np.any(prevalence < 0) or not np.isclose(prevalence.sum(), 1.0):
        raise ValueError("Prevalence must be 5 values that add up to 100%.")
    if specialist_per_day < 1:
        raise ValueError("Specialist reviews per day must be at least 1.")

    rng = np.random.default_rng(seed)
    true_grades = rng.choice(5, size=n_people, p=prevalence)
    probs = row_normalize(confusion)
    predicted = np.empty(n_people, dtype=int)
    for g in range(5):
        idx = np.where(true_grades == g)[0]
        predicted[idx] = rng.choice(5, size=len(idx), p=probs[g])

    referred = predicted >= refer_from_grade
    referable = true_grades >= 2
    healthy = ~referable

    referable_total = int(referable.sum())
    caught = int((referable & referred).sum())
    healthy_total = int(healthy.sum())
    healthy_cleared = int((healthy & ~referred).sum())
    referred_total = int(referred.sum())

    return {
        "people": n_people,
        "referred": referred_total,
        "cleared": n_people - referred_total,
        "referable_total": referable_total,
        "caught": caught,
        "missed": referable_total - caught,
        "false_referrals": int((healthy & referred).sum()),
        "sensitivity": caught / referable_total if referable_total else float("nan"),
        "specificity": healthy_cleared / healthy_total if healthy_total else float("nan"),
        "specialist_days": -(-referred_total // specialist_per_day),
        "people_by_grade": [int((true_grades == g).sum()) for g in range(5)],
        "cleared_by_grade": [int(((true_grades == g) & ~referred).sum()) for g in range(5)],
    }