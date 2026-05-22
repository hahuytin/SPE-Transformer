import numpy as np

def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / np.clip(np.abs(true), 1e-8, None)))

def MSPE(pred, true):
    return np.mean(np.square((pred - true) / np.clip(np.abs(true), 1e-8, None)))


def metric(pred, true):
    mae = float(MAE(pred, true))
    mse = float(MSE(pred, true))
    rmse = float(RMSE(pred, true))
    mape = float(MAPE(pred, true))
    mspe = float(MSPE(pred, true))

    return mae, mse, rmse, mape, mspe