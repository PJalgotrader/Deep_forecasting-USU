"""
df_neuralforecast.py
Production-ready NeuralForecast forecasting module.

This module provides three forecasting strategies for neural models:
1. One-step ahead forecasting (cross_validation with h=1: each forecast from real data)
2. Multi-step recursive forecasting (RNN/LSTM/GRU with recurrent=True; a loop for the others)
3. Multi-output direct forecasting (default for most models like NBEATS, NHITS, MLP)

Author: Dr. Pedram Jahangiry, Deep Forecasting course
Models: MLP, RNN, LSTM, GRU, NBEATS, NHITS, TCN, TFT, and more
"""

from typing import Dict, List, Literal, Optional, Tuple, Union, Any
import pandas as pd
import numpy as np
from neuralforecast import NeuralForecast
from neuralforecast.models import (
    MLP,
    RNN,
    LSTM,
    GRU,
    NBEATS,
    NHITS,
    TCN,
)
from neuralforecast.losses.pytorch import MSE, MAE
import torch
import warnings
warnings.filterwarnings('ignore')


def default_accelerator() -> str:
    """'cpu' on an Apple Silicon Mac, 'auto' everywhere else.

    On a Mac, Lightning picks the Apple GPU (MPS) by itself, and PyTorch cannot run
    LSTM(recurrent=True) there ("LSTM with projections is not currently supported with MPS").
    These networks are small, so the Mac's CPU trains them fine. An NVIDIA GPU is still used.
    Pass accelerator='mps' (or 'gpu', 'cpu') to the forecaster to choose yourself.
    """
    return 'cpu' if torch.backends.mps.is_available() else 'auto'


# On a Mac, PyTorch, scikit-learn, XGBoost and LightGBM each load their own OpenMP library.
# In one process (the Streamlit app), PyTorch's first multi-threaded step after the other models
# can freeze for good or crash. One PyTorch thread avoids it; these networks are small.
if torch.backends.mps.is_available():
    torch.set_num_threads(1)


class NeuralForecastForecaster:
    """
    Production-ready forecaster using NeuralForecast neural network models.

    Supports MLP, RNN, LSTM, GRU, NBEATS, NHITS, TCN with three forecasting modes:
    - one_step: One-step ahead forecasting (cross_validation, h=1, step_size=1)
    - multi_step: Multi-step recursive forecasting (recurrent=True for RNN/LSTM/GRU, a loop for the others)
    - multi_output: Multi-output direct forecasting (default for NBEATS, NHITS, MLP, TCN)

    Parameters
    ----------
    model_type : str
        Type of model to use. Options: 'mlp', 'rnn', 'lstm', 'gru',
        'nbeats', 'nhits', 'tcn'
    freq : str
        Frequency of the time series (e.g., 'MS', 'D', 'H')
    input_size : int
        Number of lagged observations to use as input window
    horizon : int
        Forecast horizon (h parameter)
    **model_params : dict
        Additional model-specific parameters (hidden_size, num_layers, etc.).
        random_seed defaults to 42. A network's score moves with the seed, so before you trust
        a small difference between two models, rerun with a few seeds (e.g. 1, 2, 3) and
        report the spread.
    """

    def __init__(
        self,
        model_type: Literal['mlp', 'rnn', 'lstm', 'gru', 'nbeats', 'nhits', 'tcn'],
        freq: str = 'MS',
        input_size: int = 12,
        horizon: int = 1,
        **model_params
    ):
        self.model_type = model_type.lower()
        self.freq = freq
        self.input_size = input_size
        self.horizon = horizon
        self.model_params = model_params
        self.nf = None

    def _create_model(self, h: int, recurrent: bool = False):
        """
        Create the NeuralForecast model instance.

        Parameters
        ----------
        h : int
            Forecast horizon
        recurrent : bool
            Whether to use recursive forecasting (only for RNN/LSTM/GRU)

        Returns
        -------
        NeuralForecast model instance
        """
        # Common parameters
        common_params = {
            'h': h,
            'input_size': self.input_size,
            'scaler_type': self.model_params.get('scaler_type', 'robust'),
            'max_steps': self.model_params.get('max_steps', 100),
            'learning_rate': self.model_params.get('learning_rate', 0.001),
            'batch_size': self.model_params.get('batch_size', 32),
            'random_seed': self.model_params.get('random_seed', 42),
            'accelerator': self.model_params.get('accelerator', default_accelerator()),
        }

        # Loss function
        loss_type = self.model_params.get('loss', 'mae')
        loss = MAE() if loss_type == 'mae' else MSE()
        common_params['loss'] = loss

        if self.model_type == 'mlp':
            # Multi-Layer Perceptron
            return MLP(
                **common_params,
                num_layers=self.model_params.get('num_layers', 2),
                hidden_size=self.model_params.get('hidden_size', 32),
            )

        elif self.model_type == 'rnn':
            # Simple RNN
            rnn_params = common_params.copy()
            if recurrent and h > 1:
                # Only RNN/LSTM/GRU support recurrent parameter
                rnn_params['recurrent'] = True

            return RNN(
                **rnn_params,
                encoder_n_layers=self.model_params.get('encoder_n_layers', 1),
                encoder_hidden_size=self.model_params.get('encoder_hidden_size', 16),
                decoder_hidden_size=self.model_params.get('decoder_hidden_size', 16),
            )

        elif self.model_type == 'lstm':
            # LSTM
            lstm_params = common_params.copy()
            if recurrent and h > 1:
                lstm_params['recurrent'] = True

            return LSTM(
                **lstm_params,
                encoder_n_layers=self.model_params.get('encoder_n_layers', 1),
                encoder_hidden_size=self.model_params.get('encoder_hidden_size', 16),
                decoder_hidden_size=self.model_params.get('decoder_hidden_size', 16),
            )

        elif self.model_type == 'gru':
            # GRU
            gru_params = common_params.copy()
            if recurrent and h > 1:
                gru_params['recurrent'] = True

            return GRU(
                **gru_params,
                encoder_n_layers=self.model_params.get('encoder_n_layers', 1),
                encoder_hidden_size=self.model_params.get('encoder_hidden_size', 16),
                decoder_hidden_size=self.model_params.get('decoder_hidden_size', 16),
            )

        elif self.model_type == 'nbeats':
            # NBEATS - Neural Basis Expansion Analysis
            return NBEATS(
                **common_params,
                stack_types=self.model_params.get('stack_types', ['trend', 'seasonality']),
                n_blocks=self.model_params.get('n_blocks', [1, 1]),
                mlp_units=self.model_params.get('mlp_units', [[512, 512]] * 2),
            )

        elif self.model_type == 'nhits':
            # NHITS - Neural Hierarchical Interpolation for Time Series
            return NHITS(
                **common_params,
                stack_types=self.model_params.get('stack_types', ['identity', 'identity', 'identity']),
                n_blocks=self.model_params.get('n_blocks', [1, 1, 1]),
                mlp_units=self.model_params.get('mlp_units', [[512, 512]] * 3),
            )

        elif self.model_type == 'tcn':
            # TCN - Temporal Convolutional Network
            return TCN(
                **common_params,
                kernel_size=self.model_params.get('kernel_size', 3),
                dilations=self.model_params.get('dilations', [1, 2, 4, 8]),
                encoder_hidden_size=self.model_params.get('encoder_hidden_size', 32),
            )

        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def _prepare_data(
        self,
        data: pd.DataFrame,
        target_col: str = 'y',
        date_col: str = 'ds',
        unique_id: str = 'series_1'
    ) -> pd.DataFrame:
        """
        Prepare data in NeuralForecast format.

        Parameters
        ----------
        data : pd.DataFrame
            Input dataframe
        target_col : str
            Name of target column
        date_col : str
            Name of date column
        unique_id : str
            Unique identifier for the series

        Returns
        -------
        pd.DataFrame
            Data in NeuralForecast format with columns [unique_id, ds, y]
        """
        df = data.copy()

        # Handle index as date column if needed
        if date_col not in df.columns and isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            df = df.rename(columns={df.columns[0]: 'ds'})
        elif date_col in df.columns:
            df = df.rename(columns={date_col: 'ds'})

        # Rename target column
        if target_col in df.columns:
            df = df.rename(columns={target_col: 'y'})

        # Add unique_id
        df['unique_id'] = unique_id

        # Ensure correct column order
        df = df[['unique_id', 'ds', 'y']]

        # Ensure ds is datetime
        df['ds'] = pd.to_datetime(df['ds'])

        return df

    def one_step_forecast(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_col: str = 'y',
        date_col: str = 'ds',
        unique_id: str = 'series_1',
        refit: Union[bool, int] = False
    ) -> Dict[str, Union[pd.DataFrame, Dict[str, float]]]:
        """
        One-step ahead forecasting: every test period is forecast from the ACTUAL values before it.

        Runs NeuralForecast's cross_validation with h=1 and one window per test period (step_size=1), so
        each forecast is exactly one step ahead of real data and no forecast is ever fed back in.
        Same idea as the Nixtla walkthrough on the channel (Deep Forecasting 2027).

        refit=False (default): the model is trained once, on the training data, and then reused
            for every window. Each window's input is the real values before it.
        refit=True: the model is re-trained before every forecast (expanding window). Also one step
            ahead, but it trains a new network for every test period, which is slow.
        refit=n (int): re-trained every n windows.

        Docs: https://nixtlaverse.nixtla.io/neuralforecast/core.html#neuralforecast-cross_validation

        Parameters
        ----------
        train_df : pd.DataFrame
            Training data
        test_df : pd.DataFrame
            Test data (its actual values are used as inputs for the later forecasts)
        target_col, date_col : str
            Names of the target and date columns
        unique_id : str
            Series identifier
        refit : bool or int
            See above.

        Returns
        -------
        dict
            'forecasts': DataFrame [unique_id, ds, y_true, y_pred]; 'metrics': MAE, RMSE, MAPE
        """
        train_long = self._prepare_data(train_df, target_col, date_col, unique_id)
        test_long = self._prepare_data(test_df, target_col, date_col, unique_id)
        full = pd.concat([train_long, test_long], ignore_index=True)

        nf = NeuralForecast(models=[self._create_model(h=1, recurrent=False)], freq=self.freq)
        cv = nf.cross_validation(df=full, n_windows=len(test_long), step_size=1, refit=refit)

        # Columns other than these hold the model's forecasts
        pred_col = [c for c in cv.columns if c not in ('unique_id', 'ds', 'cutoff', 'y')][0]
        forecast_df = pd.DataFrame({
            'unique_id': unique_id,
            'ds': cv['ds'].values,
            'y_true': cv['y'].values,
            'y_pred': cv[pred_col].values,
        })
        metrics = evaluate_forecasts(forecast_df['y_true'].values, forecast_df['y_pred'].values)

        return {
            'forecasts': forecast_df,
            'metrics': metrics
        }

    def multi_step_forecast(
        self,
        train_df: pd.DataFrame,
        horizon: int,
        target_col: str = 'y',
        date_col: str = 'ds',
        unique_id: str = 'series_1',
        test_df: Optional[pd.DataFrame] = None,
        use_recurrent: Optional[bool] = None
    ) -> Dict[str, Union[pd.DataFrame, Dict[str, float]]]:
        """
        Multi-step recursive forecasting: a one-step model fed its own forecasts, `horizon` times.

        - RNN, LSTM, GRU: NeuralForecast does the recursion itself with recurrent=True
          (the model trains on one step ahead, h_train=1, and feeds each forecast back in).
          Docs: https://nixtlaverse.nixtla.io/neuralforecast/models.lstm.html
        - MLP, NBEATS, NHITS, TCN have no recurrent switch, so the recursion is a loop here:
          a model with h=1 predicts one period, that forecast is appended to the history,
          and it predicts again.

        This method is always recursive. For one network that outputs all `horizon` values
        at once (multi-output), use multi_output_forecast().

        Parameters
        ----------
        train_df : pd.DataFrame
            Training data
        horizon : int
            Forecast horizon
        target_col, date_col : str
            Names of the target and date columns
        unique_id : str
            Series identifier
        test_df : pd.DataFrame, optional
            Test data for metric calculation
        use_recurrent : bool, optional
            Kept for compatibility and ignored: RNN/LSTM/GRU always use recurrent=True here,
            the other models always use the loop.

        Returns
        -------
        dict
            'forecasts': DataFrame with y_pred (and y_true if test_df given); 'metrics' if test_df given
        """
        train_long = self._prepare_data(train_df, target_col, date_col, unique_id)

        if self.model_type in ('rnn', 'lstm', 'gru'):
            # Built-in recursion: recurrent=True
            nf = NeuralForecast(models=[self._create_model(h=horizon, recurrent=True)], freq=self.freq)
            nf.fit(df=train_long)
            forecast = nf.predict(df=train_long)
        else:
            # No recurrent switch: a one-step model in a loop, each forecast fed back in
            nf = NeuralForecast(models=[self._create_model(h=1, recurrent=False)], freq=self.freq)
            nf.fit(df=train_long)
            history = train_long.copy()
            steps = []
            for _ in range(horizon):
                nxt = nf.predict(df=history)
                col = [c for c in nxt.columns if c not in ('unique_id', 'ds')][0]
                steps.append(nxt)
                history = pd.concat([history, nxt[['unique_id', 'ds', col]].rename(columns={col: 'y'})],
                                    ignore_index=True)
            forecast = pd.concat(steps, ignore_index=True)

        # Extract predictions
        pred_col = [c for c in forecast.columns if c not in ('unique_id', 'ds')][0]
        forecast_df = forecast.copy()
        forecast_df = forecast_df.rename(columns={pred_col: 'y_pred'})

        # Calculate metrics if test data provided
        metrics = None
        if test_df is not None:
            test_long = self._prepare_data(test_df, target_col, date_col, unique_id)

            # Merge with actuals
            forecast_df = forecast_df.merge(
                test_long[['ds', 'y']],
                on='ds',
                how='left'
            )
            forecast_df = forecast_df.rename(columns={'y': 'y_true'})

            # Calculate metrics
            actuals = forecast_df['y_true'].values
            predictions = forecast_df['y_pred'].values

            # Only calculate where we have actuals
            mask = ~pd.isna(actuals)
            if mask.sum() > 0:
                metrics = evaluate_forecasts(actuals[mask], predictions[mask])

        return {
            'forecasts': forecast_df,
            'metrics': metrics
        }

    def multi_output_forecast(
        self,
        train_df: pd.DataFrame,
        horizon: int,
        target_col: str = 'y',
        date_col: str = 'ds',
        unique_id: str = 'series_1',
        test_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, Union[pd.DataFrame, Dict[str, float]]]:
        """
        Multi-output direct forecasting (default for most NeuralForecast models).

        Direct forecast models produce all steps in the forecast horizon at once.
        This is the DEFAULT approach for most NeuralForecast models.

        How it works:
        1. Takes an entire window of past values (input_size)
        2. Computes all forecast timepoint values in a single forward pass
        3. The neural network architecture outputs h values simultaneously

        Advantages:
        - Better accuracy than recursive (less error propagation)
        - All predictions made simultaneously
        - Default behavior for NBEATS, NHITS, MLP, TCN

        Parameters
        ----------
        train_df : pd.DataFrame
            Training data
        horizon : int
            Forecast horizon
        target_col : str
            Name of target column
        date_col : str
            Name of date column
        unique_id : str
            Series identifier
        test_df : pd.DataFrame, optional
            Test data for metric calculation

        Returns
        -------
        dict
            Dictionary with keys:
            - 'forecasts': DataFrame with predictions
            - 'metrics': Dictionary with MAE, MAPE, RMSE (if test_df provided)
        """
        # Prepare data
        train_long = self._prepare_data(train_df, target_col, date_col, unique_id)

        # Create model with specified horizon (recurrent=False for multi-output)
        model = self._create_model(h=horizon, recurrent=False)
        nf = NeuralForecast(models=[model], freq=self.freq)

        # Fit model
        nf.fit(df=train_long)

        # Multi-output prediction
        forecast = nf.predict(df=train_long)

        # Extract predictions
        pred_col = forecast.columns[-1]
        forecast_df = forecast.copy()
        forecast_df = forecast_df.rename(columns={pred_col: 'y_pred'})

        # Calculate metrics if test data provided
        metrics = None
        if test_df is not None:
            test_long = self._prepare_data(test_df, target_col, date_col, unique_id)

            # Merge with actuals
            forecast_df = forecast_df.merge(
                test_long[['ds', 'y']],
                on='ds',
                how='left'
            )
            forecast_df = forecast_df.rename(columns={'y': 'y_true'})

            # Calculate metrics
            actuals = forecast_df['y_true'].values
            predictions = forecast_df['y_pred'].values

            # Only calculate where we have actuals
            mask = ~pd.isna(actuals)
            if mask.sum() > 0:
                metrics = evaluate_forecasts(actuals[mask], predictions[mask])

        return {
            'forecasts': forecast_df,
            'metrics': metrics
        }


def train_test_split_ts(
    data: pd.DataFrame,
    test_size: Union[int, float] = 0.2,
    target_col: str = 'y'
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split time series data into train and test sets.

    Parameters
    ----------
    data : pd.DataFrame
        Time series data
    test_size : int or float
        If int, number of observations for test set
        If float, proportion of data for test set
    target_col : str
        Name of target column

    Returns
    -------
    tuple
        (train_df, test_df)
    """
    if isinstance(test_size, float):
        test_size = int(len(data) * test_size)

    train_df = data.iloc[:-test_size].copy()
    test_df = data.iloc[-test_size:].copy()

    return train_df, test_df


def evaluate_forecasts(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Calculate forecast evaluation metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Actual values
    y_pred : np.ndarray
        Predicted values

    Returns
    -------
    dict
        Dictionary with MAE, MAPE, RMSE

    Notes
    -----
    MAPE (in percent) is averaged over the nonzero actuals only: a zero actual has no percentage
    error. It is NaN only if every actual is zero. MAPE also blows up when actuals are close to
    zero, so report MASE next to it (backtest.py and the Streamlit app compute MASE).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    errors = y_true - y_pred
    nonzero = y_true != 0

    metrics = {
        'mae': float(np.mean(np.abs(errors))),
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'mape': float(np.mean(np.abs(errors[nonzero] / y_true[nonzero])) * 100) if nonzero.any() else np.nan
    }

    return metrics


# Example usage functions
def example_one_step():
    """Example of one-step ahead forecasting with MLP."""
    # Load sample data
    data = pd.DataFrame({
        'ds': pd.date_range('2020-01-01', periods=144, freq='MS'),
        'y': np.random.randn(144).cumsum() + 100
    })

    # Split data
    train, test = train_test_split_ts(data, test_size=12)

    # Create forecaster
    forecaster = NeuralForecastForecaster(
        model_type='mlp',
        freq='MS',
        input_size=12,
        horizon=1,
        hidden_size=32,
        num_layers=2,
        max_steps=50,
        random_seed=42
    )

    # One-step ahead forecast
    print("Training MLP model for one-step ahead forecasting...")
    results = forecaster.one_step_forecast(train, test)

    print("\nOne-step Ahead Forecasting Results (MLP):")
    print(f"MAE: {results['metrics']['mae']:.2f}")
    print(f"RMSE: {results['metrics']['rmse']:.2f}")
    print(f"MAPE: {results['metrics']['mape']:.2f}%")

    return results


def example_multi_step_recursive():
    """Example of multi-step recursive forecasting with LSTM."""
    # Load sample data
    data = pd.DataFrame({
        'ds': pd.date_range('2020-01-01', periods=144, freq='MS'),
        'y': np.random.randn(144).cumsum() + 100
    })

    # Split data
    train, test = train_test_split_ts(data, test_size=12)

    # Create forecaster
    forecaster = NeuralForecastForecaster(
        model_type='lstm',
        freq='MS',
        input_size=12,
        horizon=12,
        encoder_hidden_size=16,
        max_steps=100,
        random_seed=42
    )

    # Multi-step recursive forecast
    print("Training LSTM model for multi-step recursive forecasting...")
    results = forecaster.multi_step_forecast(
        train,
        horizon=12,
        test_df=test,
        use_recurrent=True  # Enable recursive forecasting
    )

    print("\nMulti-step Recursive Forecasting Results (LSTM):")
    print(f"MAE: {results['metrics']['mae']:.2f}")
    print(f"RMSE: {results['metrics']['rmse']:.2f}")
    print(f"MAPE: {results['metrics']['mape']:.2f}%")

    return results


def example_multi_output():
    """Example of multi-output direct forecasting with NBEATS."""
    # Load sample data
    data = pd.DataFrame({
        'ds': pd.date_range('2020-01-01', periods=144, freq='MS'),
        'y': np.random.randn(144).cumsum() + 100
    })

    # Split data
    train, test = train_test_split_ts(data, test_size=12)

    # Create forecaster
    forecaster = NeuralForecastForecaster(
        model_type='nbeats',
        freq='MS',
        input_size=24,
        horizon=12,
        max_steps=100,
        random_seed=42
    )

    # Multi-output direct forecast
    print("Training NBEATS model for multi-output forecasting...")
    results = forecaster.multi_output_forecast(
        train,
        horizon=12,
        test_df=test
    )

    print("\nMulti-output Direct Forecasting Results (NBEATS):")
    print(f"MAE: {results['metrics']['mae']:.2f}")
    print(f"RMSE: {results['metrics']['rmse']:.2f}")
    print(f"MAPE: {results['metrics']['mape']:.2f}%")

    return results


if __name__ == "__main__":
    print("="*80)
    print("NeuralForecast Forecasting Module - Examples")
    print("="*80)

    print("\n1. One-Step Ahead Forecasting:")
    print("-" * 80)
    example_one_step()

    print("\n2. Multi-Step Recursive Forecasting:")
    print("-" * 80)
    example_multi_step_recursive()

    print("\n3. Multi-Output Direct Forecasting:")
    print("-" * 80)
    example_multi_output()
