import numpy as np
import cv2


def predict_face(model, image_path, mean_face, eigenfaces, persons):
    """
    Predict person's name from a face image
    """

    image = cv2.imread(image_path)

    if image is None:
        print("Image not found!")
        return

    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(image, (100, 100))
    image = image.flatten()

    image = image - mean_face

    projected = np.dot(image, eigenfaces)

    prediction = model.predict([projected])[0]

    print("\nPrediction :", persons[prediction])