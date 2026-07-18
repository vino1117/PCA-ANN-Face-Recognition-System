from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def apply_pca(images, num_components=50):
    """
    Apply PCA using Scikit-Learn
    """

    # Standardize the features
    scaler = StandardScaler()
    images_scaled = scaler.fit_transform(images)

    # Apply PCA
    pca = PCA(
        n_components=num_components,
        whiten=True,
        random_state=42
    )

    projected_images = pca.fit_transform(images_scaled)

    return (
    projected_images,
    pca,
    scaler
)