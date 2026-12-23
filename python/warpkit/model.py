"""Voxelwise linear models used by the MEDIC field-map fit."""

from typing import Any

import numpy as np
import numpy.typing as npt


def weighted_regression(
    x: npt.NDArray[np.floating[Any]],
    y: npt.NDArray[np.floating[Any]],
    w: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]:
    """Fit a single-parameter weighted linear regression independently for every voxel.

    For each column (voxel) ``v`` this fits the no-intercept model
    ``y[:, v] = beta[v] * x[:, v]`` by minimizing
    ``sum((w[:, v] * (y[:, v] - beta[v] * x[:, v])) ** 2)`` over the rows
    (echoes), using vectorized elementwise operations.

    Parameters
    ----------
    x : numpy.typing.NDArray
        Design matrix of shape ``(n_echoes, n_voxels)``, or ``(n_echoes, 1)``
        to use the same regressor (for example the echo times) for every
        voxel.
    y : numpy.typing.NDArray
        Observations of shape ``(n_echoes, n_voxels)``, for example unwrapped
        phase values.
    w : numpy.typing.NDArray
        Weights of shape ``(n_echoes, n_voxels)``, for example magnitude
        values.

    Returns
    -------
    model_weights : numpy.typing.NDArray
        Fitted slope for each voxel, shape ``(n_voxels,)``. Voxels whose
        weighted regressor is all zero get a slope of 0.
    residuals : numpy.typing.NDArray
        Unweighted sum of squared residuals ``sum((y - beta * x) ** 2)`` over
        echoes for each voxel, shape ``(n_voxels,)``.
    """
    # compute weighted x and y
    wy = w * y
    wx = w * x

    # now compute the weighted squared magnitude of the x
    sq_wx = np.sum(wx**2, axis=0, keepdims=True)

    # get the inverse x
    inv_wx = np.zeros(wx.shape)
    np.divide(wx, sq_wx, out=inv_wx, where=(sq_wx != 0))

    # compute the weights
    model_weights = (inv_wx * wy).sum(axis=0)

    # now compute residuals (on unweighted data)
    residuals = np.sum((y - model_weights * x) ** 2, axis=0)

    # return model weights and residuals
    return model_weights, residuals
