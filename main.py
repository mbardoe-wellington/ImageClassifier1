import torchvision
import torchvision.transforms as transforms

transform = transforms.ToTensor()

trainset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

testset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

classes = trainset.classes
print("Number of training images:", len(trainset))
print("Number of test images:", len(testset))
print("Classes:", trainset.classes)

import matplotlib.pyplot as plt

image, label = trainset[1]

# plt.imshow(image.permute(1,2,0))
# plt.title(classes[label])
# plt.show()

import numpy as np

X_train = []
y_train = []

for img, label in trainset:
    X_train.append(img.numpy().flatten())
    y_train.append(label)

X_train = np.array(X_train)
y_train = np.array(y_train)

import numpy as np

X_test = []
y_test = []

for img, label in testset:
    X_test.append(img.numpy().flatten())
    y_test.append(label)

X_test = np.array(X_test)
y_test = np.array(y_test)

from sklearn.neural_network import MLPClassifier

model = MLPClassifier(
    hidden_layer_sizes=(128,64),
    max_iter=30
)

model.fit(X_train[:10000], y_train[:10000])


from sklearn.metrics import classification_report

pred = model.predict(X_test)

print(classification_report(y_test, pred))

index = 100

image, true_label = testset[index]

#img = X_test[index].reshape(3, 32, 32).transpose(1, 2, 0)

prediction = model.predict([X_test[index]])

plt.imshow(image.permute(1,2,0))
plt.title(f"Prediction: {classes[prediction[0]]}, Truth: {classes[true_label]}")
plt.show()