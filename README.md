# PCA: From Iris Petals to Handwritten Digits 🪻

A two-part teaching project on **Principal Component Analysis (PCA)**. Part 1 builds PCA by hand on the classic Iris dataset, one linear algebra step at a time. Part 2 applies scikit-learn's PCA to 6,304 handwritten digits and tests how many components a classifier actually needs.

---

## Why PCA? 🤔

Real datasets often have more features than anyone can picture: 4 measurements per flower, or 784 pixels per image. Many of those features overlap and carry the same information. PCA finds new axes, called **principal components**, that capture as much of the data's variation as possible in as few dimensions as possible.

Those components can be used to:
- **Visualize** high-dimensional data in 2D
- **Compress** data while keeping most of its information
- **Speed up** machine learning models by giving them fewer, more informative inputs

---

## What You'll Learn 🎓

| Part | Dataset | Approach | Key question |
|---|---|---|---|
| 1 | Iris (150 flowers, 4 features) | PCA from scratch with NumPy | What is PCA actually computing? |
| 2 | MNIST digits (6,304 images, 784 pixels) | PCA with scikit-learn + random forest | How much can we compress before a model suffers? |

---

# Part 1: PCA by Hand with Iris 🪻

The Iris dataset measures sepal length, sepal width, petal length, and petal width for 150 flowers from three species: *setosa*, *versicolor*, and *virginica*.

## Step 1: Explore the Features 🔍

![Scatter Matrix of Iris Features](scatterplot-matrix.png)

> 📖 **How to read this chart:** A scatter matrix plots every pair of features against each other. Each off-diagonal panel is a scatter plot of two features, and the diagonal shows a histogram of each feature on its own. Colors mark the three species (purple = setosa, teal = versicolor, yellow = virginica). Look for panels where the colors form separate groups, and for points that fall along a diagonal line, which means two features move together.

**What it shows:** Petal length and petal width are almost the same signal (correlation 0.96), and both track sepal length closely (0.87 and 0.82). Four features, but much of the information is shared. This redundancy is exactly what PCA exploits. Setosa (purple) also separates cleanly from the other two species in every petal panel.

## Step 2: Standardize ⚖️

Each feature is rescaled to a mean of 0 and a standard deviation of 1. Without this step, features measured on larger scales would dominate the components simply because their numbers are bigger. After standardizing, the covariance matrix is identical to the correlation matrix.

## Step 3: Covariance Matrix → Eigenvectors & Eigenvalues 🧮

The 4 × 4 covariance matrix records how each pair of features varies together. NumPy's `linalg.eig` breaks it into:

- **Eigenvectors:** the directions of the new axes (the principal components)
- **Eigenvalues:** how much variation lies along each direction

Sorted from largest to smallest:

| Component | Share of variance | Cumulative | Main ingredients |
|---|---|---|---|
| PC1 | 73.0% | 73.0% | Petal length, petal width, sepal length (overall flower size) |
| PC2 | 22.9% | 95.8% | Sepal width, almost entirely |
| PC3 | 3.7% | 99.5% | — |
| PC4 | 0.5% | 100% | — |

**Two components keep nearly 96% of the information in all four measurements.**

## Step 4: Project the Data 📐

Multiplying the standardized data by the eigenvectors gives each flower a position on the new axes. Plotting the first two components:

![First Two Principal Components](first-two-components.png)

> 📖 **How to read this chart:** Each dot is one flower, placed by its scores on PC1 (horizontal) and PC2 (vertical) instead of by any original measurement. Distance between dots now reflects overall similarity across all four features at once.

**What it shows:** Setosa (purple, left) sits in its own well-separated group. Versicolor and virginica sit side by side with some overlap, which tells us these two species are genuinely harder to tell apart, not just in one measurement but in the data as a whole. One 2D plot now summarizes what took 12 scatter panels above.

## A Note on Orientation 🔄

![Flipped Principal Components](flipped-components.png)

> 📖 **How to read this chart:** This is the same plot with PC2 multiplied by −1, so the image is mirrored top to bottom.

An eigenvector and its negative point along the same axis, so different software, or even different runs, may return components with flipped signs. The groupings and distances between points don't change. What matters is the **separation**, not which way the plot faces.

---

# Part 2: PCA at Scale with Handwritten Digits ✍️

The MNIST dataset contains images of handwritten digits 0 through 9. This version has 6,304 images, each 28 × 28 pixels, so every image is a row of **784 features**. The 114 missing pixel values were filled with 0 (blank), and pixels were standardized before PCA.

![Sample of 20 MNIST Digits](mnist-digits.png)

## Step 1: Reduce 784 Features to 10 📉

scikit-learn's `PCA` compressed each image from 784 pixels to 10 component scores. Those 10 components keep **30.1%** of the total variance.

![Explained Variance Per Principal Component](scree-plot.png)

> 📖 **How to read this chart:** This is a **scree plot**. Each bar shows how much of the data's variation one component explains, and the line shows the running total. The first component always explains the most, and each one after explains less.

**What it shows:** The first component explains 6.14%, and the first two together explain 10.43%. Compare that with Iris, where one component captured 73%. Handwriting varies in many independent ways (slant, thickness, loops, size), so the information is spread across many components instead of concentrated in a few.

## Step 2: See What the Components Look For 👀

Because each component is a weighting of the 784 pixels, it can be reshaped back into a 28 × 28 image.

![First Five Principal Components](pca-components.png)

> 📖 **How to read this chart:** Each square shows one component's weight on every pixel. Bright (yellow) areas are pixels the component weights heavily in one direction, and dark (purple) areas are weighted in the opposite direction. Together they form a template the component "looks for" in each image.

**What it shows:** Component 0 is clearly a **zero**: a bright ring with a dark center. Component 3 outlines the curves of a **three**. PCA was never told the digit labels, yet its components learned shapes that match specific digits.

## Step 3: How Many Components Does a Classifier Need? 🌲

A random forest classifier (100 trees, 67/33 train-test split) was trained on 2, 4, 6, … components until accuracy passed 90%.

![Accuracy by Number of Components](component-accuracy.png)

> 📖 **How to read this chart:** The x-axis is how many principal components the model was given, and the y-axis is the share of test digits it classified correctly. Look for where the curve stops climbing steeply, the same elbow idea as in the scree plot.

| Components | Accuracy |
|---|---|
| 2 | 33.5% |
| 4 | 66.9% |
| 6 | **80.1%** |
| 10 | 86.5% |
| 16 | 89.6% |
| 26 | **90.05%** |

**What it shows:**
- **6 components** (under 1% of the original 784 features) reach 80% accuracy.
- **26 components** reach 90%.
- Past about 10 components, gains slow sharply. The small dip at 18 components is ordinary run-to-run noise.

---

## Key Takeaways 💡

1. **PCA works by finding redundancy.** Iris compressed to 2 dimensions with almost no loss because its features overlap heavily. Handwriting has far less redundancy, so it needs more components.
2. **Variance explained is not the same as predictive power.** Ten MNIST components hold only 30% of the variance, yet they support 86.5% accuracy. The largest sources of variation happen to be the ones that tell digits apart.
3. **Standardize first.** Otherwise features with larger numeric ranges dominate the components.
4. **Component signs are arbitrary.** A flipped plot is the same result.
5. **Components can be interpreted.** Reshaping MNIST components into images shows what each one has learned.

---

## Limitations 🚧

- **PCA was fit on all 6,304 images before the train-test split.** This is fine for a teaching demonstration, but a production pipeline should fit PCA on the training data only, so no information from the test set leaks into the features.
- **Accuracy comes from a single random split.** Cross-validation would give a steadier estimate, especially for the small differences between 16 and 26 components.
- **PCA only finds straight-line relationships.** Nonlinear methods such as t-SNE or UMAP often separate MNIST digits more clearly in 2D.

---

## Tools & Technologies 🧰

- **Python:** NumPy, pandas, Matplotlib
- **Linear algebra:** `numpy.linalg.eig` for eigendecomposition
- **scikit-learn:** `PCA`, `StandardScaler`, `RandomForestClassifier`, `train_test_split`, `accuracy_score`, `load_iris`
- **Jupyter Notebook**

---

## Repository Structure 📁

```
├── Reduce_Dimensions.ipynb      # Part 1: PCA by hand with Iris
├── PCA_MNIST.ipynb              # Part 2: PCA + random forest with MNIST
├── test_code.py                 # Udacity check functions for Part 2
├── data/
│   └── train.csv                # MNIST subset (6,304 images)
├── scatterplot-matrix.png
├── first-two-components.png
├── flipped-components.png
├── mnist-digits.png
├── scree-plot.png
├── pca-components.png
├── component-accuracy.png
└── README.md
```

---

## How to Run ▶️

```bash
git clone https://github.com/mslawsky/pca-dimensionality-reduction.git
cd pca-dimensionality-reduction
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook
```

Open `Reduce_Dimensions.ipynb` first, then `PCA_MNIST.ipynb`. The Iris data loads from scikit-learn. The MNIST notebook needs `data/train.csv` and `test_code.py` in place.

---

## Contact Information 📫

- **LinkedIn:** [linkedin.com/in/melissaslawsky](https://www.linkedin.com/in/melissaslawsky/)
- **Client Results:** [melissaslawsky.com/portfolio](https://melissaslawsky.com/portfolio/)
- **Tableau Portfolio:** [Tableau Public](https://public.tableau.com/app/profile/melissa.slawsky1925/vizzes)
- **Email:** [melissa@melissaslawsky.com](mailto:melissa@melissaslawsky.com)

---

*These exercises were completed as part of the Udacity Data Science Nanodegree program.*

© 2026 Melissa Slawsky. All rights reserved.
