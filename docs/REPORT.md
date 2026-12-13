# Mini Project Report
## Project Info
Name 1: Advay Chandra 
Purdue username 1: chand289
Name 2: Santino Crudele-Sands
Purdue username 2: scrudele
Section (Qiu or Paré): Paré
Path chosen (1, 2, 3, or 4): 3

## Dataset Description:

MiniProjectPath3.py loads the scikit-learn digits dataset which contains 1,797 grayscale images of handwritten digits. The images are a 8 × 8 grid of pixels with shading values from 0 to 16. The label is the digit the model should predict, from 0-9.

The program keeps 60% of the images for testing without shuffling them (test_size=0.6, shuffle=False). `fig_1.png` shows the digits 20875 as examples.

## Methods and Analyses: 
To analyze the data and develop effective predictions, we chose to develop 3 sets of models: Gaussian Naive-Bayes (GaussianNB), K Nearest Neighbors (KNN), and Multi-layer Perceptron (MLP). These were tasked with predicting the numerical value of an image under different criteria of training.

These were then tested on multiple different sets of training. Each started with a blank and untrained version of each of the 3 model types. The first training was the control metric, training on unmodified and unpoisoned data. This was meant to test the performance of the model under default conditions. The next trained each model on data poisoned by adding noise, while attempting to predict the values of the unpoisoned test data. The 3rd training trained the model on data denoised using a KernelPCA algorithm, particularly to test whether this denoised data would be effective in restoring the performance of a model.

Afterwards, we conducted an AI-related investigation to diagnose the issues regarding the denoised data (see the Results section), and used it to attempt to resolve the problem.

## Results: 
### Predicted Values
[To Insert Images]

### Overall Accuracy
| Model Type | Regular | Poisoned | Denoised |
| ---- | ---- | ---- | ---- |
| GaussianNB | 0.801 | 0.815 | 0.715 |
| KNN | 0.955 | 0.605 | 0.582 |
| MLP | 0.914 | 0.794 | 0.262 |

### Raw Terminal Output
```
Fitting models
The overall results of the Gaussian model is 0.8007414272474513
The overall results of the K-Nearest Neighbors model is 0.9545875810936052
The overall results of the MLP Classifier model is 0.9147358665430955

Poisoned training data created.
Fitting models with poisoned data
The overall results of the Gaussian model is 0.8146431881371641
The overall results of the K-Nearest Neighbors model is 0.6051899907321594
The overall results of the MLP Classifier model is 0.794253938832252

Denoised training data created.
Fitting models with denoised data
The overall results of the Gaussian model is 0.7145505097312326
The overall results of the K-Nearest Neighbors model is 0.5820203892493049
The overall results of the MLP Classifier model is 0.2622798887859129
```

### Interpretation
#### Regular Training
With the regular training, all 3 models performed as expected, achieving high levels of accuracy. That being said, the GaussianNB generally had the lowest test accuracy by a larger margin, getting only about 80% of the images correct. The KNN had by far the highest prediction accuracy, getting about 96% of the images correct.

#### Poisoned Training
When the models were trained on poisoned, the accuracy dropped significantly on the KNN and MLP models, with the KNN having the steepest drop and lowest accuracy on poisoned data, dropping from a 96% accuracy to only a 61% accuracy. The drop for the MLP was less steep, dropping from a 91% accuracy to around an 80% accuracy. What was interesting, however, was that the performance of the GaussianNB model not only held up, but actually improved, from an 80% accuracy to an 82% accuracy.

#### Denoised Training
Although intended to help resolve the issue of poisoning, the actual results seemed to have the opposite effect, with the performance of all 3 models dropping to a low. The MLP now had the lowest performance, getting only 26% of the images correct, the KNN showed a visible decline as well, and the GaussianNB model seemed to perform the best of the three. 

## AI-assisted Investigation (for parts 1, 2, and 3):
State your additional question and identify the AI tool/model used. Describe the analysis, include a resulting figure or table, report at least two concrete checks and their outcomes, and give your own assessment of the conclusions and any corrections.

---

Question: "Why did the quality of the poisoned data labeling get worse after the compression?"

Prompt: "Look at MiniProjectPath3.py to get a scale for the project and run it. Why did the quality of the poisoned data labeling get worse after the compression? Propose an analysis and generate Python code in a file named analyze_compression.py to load the data, perform the analysis, and produce a visualization."

AI Model: openai gpt sol-6

AI Harness: Prime-Agent from Prime Intellect

The main result of the analysis was that we realized that the models themselves got worse at predicting the labels due to the compression, not that the labels inherently got worse. analyze_compression.py compared cleaned digit images, poisened images, and the compressed noisy images(Using KernalPCA then reconstructed), and then evaluated accuracy on the provided dataset. The results were as followed:

 ┌────────────┬──────────────────┬───────────────────┬───────────────────────┬──────────────────────┐
 │ Model      │ Clean training,  │ Poisoned          │ Reconstructed         │ Reconstructed        │
 │            │ raw test         │ training, raw     │ training, raw test    │ training and test    │
 │            │                  │ test              │                       │                      │
 ├────────────┼──────────────────┼───────────────────┼───────────────────────┼──────────────────────┤
 │ GaussianNB │ 80.1%            │ 81.5%             │ 71.5%                 │ 78.6%                │
 ├────────────┼──────────────────┼───────────────────┼───────────────────────┼──────────────────────┤
 │ KNN        │ 95.5%            │ 60.5%             │ 58.2%                 │ 70.3%                │
 ├────────────┼──────────────────┼───────────────────┼───────────────────────┼──────────────────────┤
 │ MLP        │ 91.5%            │ 79.4%             │ 26.2%                 │ 82.3%                │
 └────────────┴──────────────────┴───────────────────┴───────────────────────┴──────────────────────┘

The reason why we believe these results occured were because natively, the models were trained on reconstructed images, then tested on raw images, and the larger disparity between training data and test data, the worse models perform. Essentially, when it came to the raw test, the training data being poisoned caused less damage to accuracy than the training data being reconstructed.

When the reconstruction was applied to both training images and the test images, there is an improvement in accuracy compared to the poisoned training, raw test for 2/3 models.

# Checks

 Check 1 (line 36): I used len(y_train) and len(y_test) to check the train/test split. There were 718 training images and 1,079 test images.

 Check 2 (lines 37–38): I used np.array_equal(y_train, original_labels) to check whether poisoning changed any training labels. It returned True, so every label still matched its original value, answering the original question.


### AI-use Disclosure:
Describe AI assistance throughout the project and how you checked its contributions. If applicable, state that AI use was limited to the required final investigation.

---

AI assistance was mostly used for comprehending concepts or syntax. We did not import all of our files during the AI investigation, only the required ones(MiniProjectPath3.py & analyze_compression.py) to give it a sense of the project and give it edit rights.

### Appendix: AI Prompts and Relevant Responses

Include the prompts and relevant responses supporting the investigation: the initial proposed analysis/code, revisions discussed, and conclusions evaluated.
Remove credentials and private information.

---

"Before anything, here is the data description for this project: MiniProjectPath3.py loads the scikit-learn digits dataset which contains 1,797 grayscale images of handwritten digits. The images are a 8 × 8 grid of pixels with shading values from 0 to 16. The label is the digit the model should predict, from 0-9.

The program keeps 60% of the images for testing without shuffling them (test_size=0.6, shuffle=False). `fig_1.png` shows the digits 20875 as examples."

"Look at MiniProjectPath3.py to get a scale for the project and run it. Why did the quality of the poisoned data labeling get worse after the compression? Propose an analysis and generate Python code in a file named analyze_compression.py to load the data, perform the analysis, and produce a visualization."

The AI worked on src/analyze_compression.py to compare the three classifiers trained on clean, poisoned, or reconstructed digit images. To reconstruct an image, the script compressed its 64 pixel values to 16 components using KernelPCA, then converted those components back into an image. The script plotted each classifier’s accuracy in figures/compression_analysis.png. It also tested whether applying the same reconstruction to the test images improved accuracy without retraining the classifier.

The largest conclusion of this is that my question may have been somewhat flawed: a better question would have been "Why did the prediction accuracy get worse after compression". 

We were still able to reach a useful conclusion, and the largest piece of evidence for this was for the MLP classifier. The MLP scored 26.2% when only the training images were compressed and reconstructed, but 82.3% when the test images were processed the same way. This suggests that processing the training and test images differently was a major reason for the drop.