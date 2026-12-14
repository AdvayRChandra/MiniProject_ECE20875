#MiniProjectPath3
import numpy as np
import matplotlib.pyplot as plt
# Import datasets, classifiers and performance metrics
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split
#import models
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
from sklearn.decomposition import KernelPCA
import os


rng = np.random.RandomState(1)

# Function to save figures with a specific number in the filename
def save_figure(fig, figure_num, figures_dir="../figures"):
  """Save a figure to the figures folder with the specified number."""
  # Convert to absolute path relative to the script location
  script_dir = os.path.dirname(os.path.abspath(__file__))
  figures_path = os.path.join(script_dir, figures_dir)
  
  # Create figures directory if it doesn't exist
  if not os.path.exists(figures_path):
    os.makedirs(figures_path)
  
  # Save the figure with format fig_[#].png
  filename = os.path.join(figures_path, f"fig_{figure_num}.png")
  fig.savefig(filename, dpi=100, bbox_inches='tight')
  # print(f"Figure saved to {filename}")

digits = datasets.load_digits()
images = digits.images
labels = digits.target

#Get our training data
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.6, shuffle=False)

def dataset_searcher(number_list, images, labels):
  #insert code that when given a list of integers, will find the labels and images
  #and put them all in numpy arrary (at the same time, as training and testing data)
  images_list = []
  labels_list = []
  for number in number_list:
    indices = np.where(labels == number)[0]
    for i in indices:
      images_list.append(images[i])
      labels_list.append(labels[i])
  images_nparray = np.array(images_list)
  labels_nparray = np.array(labels_list)
  
  return images_nparray, labels_nparray

def print_numbers(images, labels, title="No Title", figure_num=None):
  #insert code that when given images and labels (of numpy arrays)
  #the code will plot the images and their labels in the title. 

  count = min(10, len(images))
  fig, axes = plt.subplots(2, 5, figsize = (15, 5))
  fig.suptitle(f"Fig {figure_num}: {title}")

  for axis, (image, label) in zip(axes.flatten(), zip(images[:count], labels[:count])):
    axis.imshow(image, cmap="gray")
    axis.set_title(f"Label: {label}")
    axis.axis("off")

  for axis in list(axes.flatten())[count:]:
    axis.axis("off")

  # Save the figure if figure_num is provided
  if figure_num is not None:
    save_figure(fig, figure_num)
  
  plt.show()

class_numbers = [2,0,8,7,5]
#Part 1
class_number_images , class_number_labels = dataset_searcher(class_numbers, images, labels)
#Part 2
indices = [np.where(class_number_labels == digit)[0][0] for digit in class_numbers]
print_numbers(class_number_images[indices], class_number_labels[indices], title="Class Number Images (Part 2)", figure_num=1)


model_1 = GaussianNB()

#however, before we fit the model we need to change the 8x8 image data into 1 dimension
# so instead of having the Xtrain data beign of shape 718 (718 images) by 8 by 8
# the new shape would be 718 by 64
X_train_reshaped = X_train.reshape(X_train.shape[0], -1)

#Now we can fit the model
model_1.fit(X_train_reshaped, y_train)
#Part 3 Calculate model1_results using model_1.predict()
X_test_reshaped = X_test.reshape(X_test.shape[0], -1)
model1_results = model_1.predict(X_test_reshaped)


def OverallAccuracy(results, actual_values):
  #Calculate the overall accuracy of the model (out of the predicted labels, how many were correct?)
  Accuracy = np.mean(results == actual_values)
  return Accuracy


# Part 4
print("\nFitting models")
Model1_Overall_Accuracy = OverallAccuracy(model1_results, y_test)
print("The overall results of the Gaussian model is " + str(Model1_Overall_Accuracy))


#Part 5
allnumbers = [0,1,2,3,4,5,6,7,8,9]
allnumbers_images, allnumbers_labels = dataset_searcher(allnumbers, images, labels)

# Making sure that figures show for labels 0-9 rather than just the first 5 labels
indices = [np.where(allnumbers_labels == digit)[0][0] for digit in allnumbers]
allnumbers_images = allnumbers_images[indices]
allnumbers_labels = allnumbers_labels[indices]

allnumbers_images_reshaped = allnumbers_images.reshape(allnumbers_images.shape[0], -1)
allnumbers_predictions_1 = model_1.predict(allnumbers_images_reshaped)
print_numbers(allnumbers_images, allnumbers_predictions_1, title="All Numbers Predictions - GaussianNB (Part 5)", figure_num=2)

#Part 6
#Repeat for K Nearest Neighbors
model_2 = KNeighborsClassifier(n_neighbors=10)
model_2.fit(X_train_reshaped, y_train)
model2_results = model_2.predict(X_test_reshaped)

Model2_Overall_Accuracy = OverallAccuracy(model2_results, y_test)
print("The overall results of the K-Nearest Neighbors model is " + str(Model2_Overall_Accuracy))

allnumbers_predictions_2 = model_2.predict(allnumbers_images_reshaped)
print_numbers(allnumbers_images, allnumbers_predictions_2, title="All Numbers Predictions - KNN (Part 6)", figure_num=3)

#Repeat for the MLP Classifier
model_3 = MLPClassifier(random_state=0)
model_3.fit(X_train_reshaped, y_train)
model3_results = model_3.predict(X_test_reshaped)

Model3_Overall_Accuracy = OverallAccuracy(model3_results, y_test)
print("The overall results of the MLP Classifier model is " + str(Model3_Overall_Accuracy))

allnumbers_predictions_3 = model_3.predict(allnumbers_images_reshaped)
print_numbers(allnumbers_images, allnumbers_predictions_3, title="All Numbers Predictions - MLP (Part 6)", figure_num=4)

#Part 8
#Poisoning
# Code for generating poison data. There is nothing to change here.
noise_scale = 10.0
poison = rng.normal(scale=noise_scale, size=X_train.shape)

X_train_poison = X_train + poison
print("\nPoisoned training data created.")
print_numbers(X_train_poison, y_train, title="Poisoned Training Data (Part 8)", figure_num=5)


#Part 9-11
#Determine the performance of the 3 models but with the poisoned training data X_train_poison and y_train instead of X_train and y_train
model_1p = GaussianNB()
model_2p = KNeighborsClassifier(n_neighbors=10)
model_3p = MLPClassifier(random_state=0)

X_train_poison = X_train_poison.reshape(X_train_poison.shape[0], -1)

# Fit the models with the poisoned training data
print("Fitting models with poisoned data")

# Fitting model 1 (GaussianNB) with poisoned data
model_1p.fit(X_train_poison, y_train)
model1p_results = model_1p.predict(X_test_reshaped)
Model1p_Overall_Accuracy = OverallAccuracy(model1p_results, y_test)
print("The overall results of the Gaussian model is " + str(Model1p_Overall_Accuracy))

# Print predictions for all numbers using model 1 with poisoned data
allnumbers_predictions_1p = model_1p.predict(allnumbers_images_reshaped)
print_numbers(allnumbers_images, allnumbers_predictions_1p, title="All Numbers Predictions - GaussianNB w/ Poisoned Data (Part 9-11)", figure_num=6)

# Fitting model 2 (KNeighborsClassifier) with poisoned data
model_2p.fit(X_train_poison, y_train)
model2p_results = model_2p.predict(X_test_reshaped)
Model2p_Overall_Accuracy = OverallAccuracy(model2p_results, y_test)
print("The overall results of the K-Nearest Neighbors model is " + str(Model2p_Overall_Accuracy))

# Print predictions for all numbers using model 2 with poisoned data
allnumbers_predictions_2p = model_2p.predict(allnumbers_images_reshaped)
print_numbers(allnumbers_images, allnumbers_predictions_2p, title="All Numbers Predictions - KNN w/ Poisoned Data (Part 9-11)", figure_num=7)

# Fitting model 3 (MLPClassifier) with poisoned data
model_3p.fit(X_train_poison, y_train)
model3p_results = model_3p.predict(X_test_reshaped)
Model3p_Overall_Accuracy = OverallAccuracy(model3p_results, y_test)
print("The overall results of the MLP Classifier model is " + str(Model3p_Overall_Accuracy))

# Print predictions for all numbers using model 3 with poisoned data
allnumbers_predictions_3p = model_3p.predict(allnumbers_images_reshaped)
print_numbers(allnumbers_images, allnumbers_predictions_3p, title="All Numbers Predictions - MLP w/ Poisoned Data (Part 9-11)", figure_num=8)



#Part 12-13
#Denoise the poisoned training data, X_train_poison. 
#hint --> Suggest using KernelPCA method from sklearn library, for denoising the data. 
#When fitting the KernelPCA method, the input image of size 8x8 should be reshaped into 1 dimension
#So instead of using the X_train_poison data of shape 718 (718 images) by 8 by 8, the new shape would be 718 by 64

# The input image size is already reshaped to 718 by 64 in the previous steps, so we can directly use it for KernelPCA.

# KernelPCA compresses each noisy digit, then reconstructs the digit from the compressed representation. The reconstructed digit is a denoised version of the original noisy digit.
denoiser = KernelPCA(
    n_components=16,
    kernel="linear",
    fit_inverse_transform=True,
)

compressed = denoiser.fit_transform(X_train_poison)
X_train_denoised = denoiser.inverse_transform(compressed)
print("\nDenoised training data created.")
print_numbers(
    X_train_denoised.reshape(-1, 8, 8),
    y_train,
    title="Denoised Training Data (Part 12-13)",
    figure_num=9,
)

#Part 14-15
#Determine the 3 models performance but with the denoised training data, X_train_denoised and y_train instead of X_train_poison and y_train
#Explain how the model performances changed after the denoising process.

model_1d = GaussianNB()
model_2d = KNeighborsClassifier(n_neighbors=10)
model_3d = MLPClassifier(random_state=0)

# Fitting the models with denoised data
print("Fitting models with denoised data")

# Fitting model 1 (GaussianNB) with denoised data
model_1d.fit(X_train_denoised, y_train)
model1d_results = model_1d.predict(X_test_reshaped)
Model1d_Overall_Accuracy = OverallAccuracy(model1d_results, y_test)
print("The overall results of the Gaussian model is " + str(Model1d_Overall_Accuracy))

# Print predictions for all numbers using model 1 with denoised data
allnumbers_predictions_1d = model_1d.predict(allnumbers_images_reshaped)
print_numbers(allnumbers_images, allnumbers_predictions_1d, title="All Numbers Predictions - GaussianNB w/ Denoised Data (Part 14-15)", figure_num=10)

# Fitting model 2 (KNeighborsClassifier) with denoised data
model_2d.fit(X_train_denoised, y_train)
model2d_results = model_2d.predict(X_test_reshaped)
Model2d_Overall_Accuracy = OverallAccuracy(model2d_results, y_test)
print("The overall results of the K-Nearest Neighbors model is " + str(Model2d_Overall_Accuracy))

# Print predictions for all numbers using model 2 with denoised data
allnumbers_predictions_2d = model_2d.predict(allnumbers_images_reshaped)
print_numbers(allnumbers_images, allnumbers_predictions_2d, title="All Numbers Predictions - K-Nearest Neighbors w/ Denoised Data (Part 14-15)", figure_num=11)

# Fitting model 3 (MLPClassifier) with denoised data
model_3d = MLPClassifier(random_state=0, max_iter=1000)
model_3d.fit(X_train_denoised, y_train)
model3d_results = model_3d.predict(X_test_reshaped)
Model3d_Overall_Accuracy = OverallAccuracy(model3d_results, y_test)
print("The overall results of the MLP Classifier model is " + str(Model3d_Overall_Accuracy))

# Print predictions for all numbers using model 3 with denoised data
allnumbers_predictions_3d = model_3d.predict(allnumbers_images_reshaped)
print_numbers(allnumbers_images, allnumbers_predictions_3d, title="All Numbers Predictions - MLP w/ Denoised Data (Part 14-15)", figure_num=12)

#Part 16
#AI-assisted investigation
