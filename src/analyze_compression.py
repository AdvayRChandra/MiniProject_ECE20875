import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.decomposition import KernelPCA
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

digits = load_digits()
train_img, test_img, y_train, y_test = train_test_split(
    digits.images, digits.target, test_size=0.6, shuffle=False
)
clean = train_img.reshape(-1, 64)
test = test_img.reshape(-1, 64)

original_labels = y_train.copy()
noise = np.random.RandomState(1).normal(scale=10, size=train_img.shape)
poisoned = (train_img + noise).reshape(-1, 64)

kpca = KernelPCA(n_components=16, kernel="linear",
                fit_inverse_transform=True)
denoised = kpca.inverse_transform(kpca.fit_transform(poisoned))
matched_test = kpca.inverse_transform(kpca.transform(test))

models = {
    "GaussianNB": lambda: GaussianNB(),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=10),
    "MLP": lambda: MLPClassifier(random_state=0, max_iter=1000),
}
training_sets = {"Clean": clean, "Poisoned": poisoned,
                "Denoised": denoised}
results = {name: [] for name in models}

print("Check 1: train/test sizes:", len(y_train), len(y_test))
print("Check 2: labels unchanged by poisoning:",
      np.array_equal(y_train, original_labels))

for name, make_model in models.items():
    for condition, X in training_sets.items():
        model = make_model()
        model.fit(X, y_train)             # Test data is not used for fitting
        predictions = model.predict(test)
        accuracy = np.mean(predictions == y_test)
        nsa = accuracy / (1 + np.std(predictions))
        results[name].append(accuracy)
        print(name, condition, f"accuracy={accuracy:.3f}", f"NSA={nsa:.3f}")

        if condition == "Denoised":
            matched_accuracy = np.mean(model.predict(matched_test) == y_test)
            print(name, "matched-test accuracy",
                    f"{matched_accuracy:.3f}")

x = np.arange(3)
for offset, (name, scores) in enumerate(results.items()):
    plt.bar(x + (offset - 1) * 0.25, scores, width=0.25, label=name)
plt.xticks(x, training_sets)
plt.ylabel("Accuracy on clean test digits")
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig("figures/compression_analysis.png", dpi=150)
plt.close()