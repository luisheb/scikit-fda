"""Tests for the centering and scaling functionality."""
import numpy as np
import pytest

from skfda import FDataGrid
from skfda.exploratory.stats import (
    grand_mean,
    individual_observation_mean,
    root_integrated_sample_variance,
    root_mean_square_l2,
)
from skfda.preprocessing.scaler import CustomScaler, StandardScaler


@pytest.fixture
def sample_fdgrid() -> FDataGrid:
    """Sample FDataGrid with 3 linear functions on [0, 1]."""
    t = np.linspace(0, 1, 5)
    data = np.array([
        t,
        t + 1,
        t + 2,
    ])
    return FDataGrid(data_matrix=data, grid_points=t)


def test_individual_observation_mean(sample_fdgrid: FDataGrid) -> None:
    """Test individual means match row-wise average over grid points."""
    means = individual_observation_mean(sample_fdgrid)
    expected = np.array([[0.5], [1.5], [2.5]])
    np.testing.assert_allclose(means, expected, rtol=1e-5)


def test_grand_mean(sample_fdgrid: FDataGrid) -> None:
    """Test grand mean matches average of all individual means."""
    gm = grand_mean(sample_fdgrid)
    np.testing.assert_allclose(gm, 1.5, rtol=1e-5)


def test_root_integrated_sample_variance(sample_fdgrid: FDataGrid) -> None:
    """Test RISV matches implementation logic."""
    risv = root_integrated_sample_variance(sample_fdgrid)
    np.testing.assert_allclose(risv, np.sqrt(2/3), rtol=1e-5)


def test_root_mean_square_l2(sample_fdgrid: FDataGrid) -> None:
    """Test RISV matches implementation logic."""
    risv = root_mean_square_l2(sample_fdgrid)
    np.testing.assert_allclose(risv, np.sqrt(3), rtol=1e-5)


def test_standard_scaler(sample_fdgrid: FDataGrid) -> None:
    """Test standard scaler result."""
    expected_mean = np.array([1., 1.25, 1.5, 1.75, 2.])
    expected_scale = np.array([0.81649658] * 5)

    # No scaling
    scaler = StandardScaler[FDataGrid](with_mean=False, with_std=False)
    transformed = scaler.fit_transform(sample_fdgrid)
    assert scaler.mean_ is None
    assert scaler.scale_ is None
    np.testing.assert_allclose(
        transformed.data_matrix[..., 0],
        [
            [0., 0.25, 0.5, 0.75, 1.],
            [1., 1.25, 1.5, 1.75, 2.],
            [2., 2.25, 2.5, 2.75, 3.],
        ],
    )

    # Only centering
    scaler = StandardScaler[FDataGrid](with_std=False)
    transformed = scaler.fit_transform(sample_fdgrid)
    assert scaler.mean_ is not None
    np.testing.assert_allclose(
        scaler.mean_.data_matrix[0, ..., 0],
        expected_mean,
    )
    assert scaler.scale_ is None
    np.testing.assert_allclose(
        transformed.data_matrix[..., 0],
        [
            [-1., -1., -1., -1., -1.],
            [ 0.,  0.,  0.,  0.,  0.],
            [ 1.,  1.,  1.,  1.,  1.],
        ],
    )

    # Only scaling
    scaler = StandardScaler[FDataGrid](with_mean=False)
    transformed = scaler.fit_transform(sample_fdgrid)
    assert scaler.mean_ is None
    assert scaler.scale_ is not None
    np.testing.assert_allclose(
        scaler.scale_.data_matrix[0, ..., 0],
        expected_scale,
    )
    np.testing.assert_allclose(
        transformed.data_matrix[..., 0],
        [
            [ 0.      ,  0.306186,  0.612372,  0.918559,  1.224745],
            [ 1.224745,  1.530931,  1.837117,  2.143304,  2.44949 ],
            [ 2.44949 ,  2.755676,  3.061862,  3.368048,  3.674235],
        ],
        atol=1e-5,
    )

    # Centering and scaling
    scaler = StandardScaler[FDataGrid]()
    transformed = scaler.fit_transform(sample_fdgrid)
    assert scaler.mean_ is not None
    np.testing.assert_allclose(
        scaler.mean_.data_matrix[0, ..., 0],
        expected_mean,
    )
    assert scaler.scale_ is not None
    np.testing.assert_allclose(
        scaler.scale_.data_matrix[0, ..., 0],
        expected_scale,
    )
    np.testing.assert_allclose(
        transformed.data_matrix[..., 0],
        [
            [-1.224745, -1.224745, -1.224745, -1.224745, -1.224745],
            [ 0.      ,  0.      ,  0.      ,  0.      ,  0.      ],
            [ 1.224745,  1.224745,  1.224745,  1.224745,  1.224745],
        ],
        atol=1e-5,
    )


def test_custom_scaler_constant(sample_fdgrid: FDataGrid) -> None:
    """Test custom scaler with constant mean and scale."""
    scaler = CustomScaler(
        center=FDataGrid(
            data_matrix=np.array([1.] * 5),
            grid_points=sample_fdgrid.grid_points,
        ),
        scale=FDataGrid(
            data_matrix=np.array([2.] * 5),
            grid_points=sample_fdgrid.grid_points,
        ),
    )
    transformed = scaler.fit_transform(sample_fdgrid)

    np.testing.assert_allclose(
        transformed.data_matrix[..., 0],
        [
            [-0.5, -0.375, -0.25, -0.125,  0. ],
            [ 0. ,  0.125,  0.25,  0.375,  0.5],
            [ 0.5,  0.625,  0.75,  0.875,  1. ],
        ],
    )