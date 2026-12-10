import time
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

from models.model import load_model
from metrics.counterfactual import counterfactual_score
from evaluate_sensitivity import confidence_drop


def main():
    torch.manual_seed(42)
    model = load_model()

    # Same normalized input as the sensitivity evaluation.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)

    methods = ["counterfactual", "random"]
    perturbations = ["flip", "invert", "blur"]
    k_values = [1, 3, 5, 10, 15]
    num_images = 100

    # results[perturbation][method][k] = list of confidence drops
    results = {}
    for perturbation in perturbations:
        results[perturbation] = {}
        for method in methods:
            results[perturbation][method] = {}
            for k in k_values:
                results[perturbation][method][k] = []

    runtimes = {}
    for method in methods:
        runtimes[method] = []

    for index in range(num_images):
        image, label = dataset[index]
        image = image.unsqueeze(0)

        for method in methods:
            start = time.perf_counter()

            if method == "random":
                regions = torch.randperm(49)
            else:
                scores = counterfactual_score(model, image)
                regions = scores.topk(max(k_values)).indices

            elapsed = time.perf_counter() - start
            runtimes[method].append(elapsed)

            for perturbation in perturbations:
                for k in k_values:
                    drop = confidence_drop(model, image, regions[:k], perturbation)
                    results[perturbation][method][k].append(drop)

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{num_images} images")

    Path("results").mkdir(exist_ok=True)

    for perturbation in perturbations:
        plt.figure()
        print(f"\nEvaluation Perturbation: {perturbation.capitalize()}")

        for method in methods:
            averages = []
            for k in k_values:
                total = sum(results[perturbation][method][k])
                average = total / num_images * 100
                averages.append(average)

            print(f"\n{method.capitalize()}:")
            for position in range(len(k_values)):
                k = k_values[position]
                average = averages[position]
                print(f"K={k}: {average:.2f} percentage points")

            plt.plot(k_values, averages, marker="o", label=method.capitalize())

        plt.xlabel("Number of Perturbed Regions (K)")
        plt.ylabel("Average Confidence Drop (Percentage Points)")
        plt.title(f"Counterfactual vs. Random - {perturbation.capitalize()}")
        plt.xticks(k_values)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"results/counterfactual_{perturbation}.png", dpi=300)

    print("\nAverage Runtime:")
    for method in methods:
        average_ms = sum(runtimes[method]) / num_images * 1000
        print(f"{method.capitalize()}: {average_ms:.3f} ms")

    plt.show()


if __name__ == "__main__":
    main()
