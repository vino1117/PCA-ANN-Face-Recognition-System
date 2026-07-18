import os
import cv2
import numpy as np

DATASET_PATH = "dataset/dataset/faces"


def load_dataset(image_size=(100, 100)):
    images = []
    labels = []

    persons = sorted(os.listdir(DATASET_PATH))

    for label, person in enumerate(persons):

        person_path = os.path.join(DATASET_PATH, person)

        for image_name in os.listdir(person_path):

            image_path = os.path.join(person_path, image_name)

            image = cv2.imread(image_path)

            if image is None:
                continue

            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            image = cv2.resize(image, image_size)
            image = image.flatten()

            images.append(image)
            labels.append(label)

    return np.array(images), np.array(labels), persons