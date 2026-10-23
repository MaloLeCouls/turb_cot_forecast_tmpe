import pytest
import pandas as pd
import numpy as np
from turb_cot_forecast.utils.utils import (
    build_features_daily,
    build_features_hourly,
    remove_sudden_spikes,
    search_optuna,
    selection_features,
    train_models_multi_horizon
)


class TestBuildFeaturesDaily:
    """Test build_features_daily function."""
    
    @pytest.fixture
    def sample_df_daily(self):
        """Create sample daily DataFrame."""
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        df = pd.DataFrame({
            'TURB': np.random.uniform(2, 4, 100),
            'COT': np.random.uniform(4, 6, 100),
            'TMPE': np.random.uniform(10, 20, 100),
            'flow_primary': np.random.uniform(90, 110, 100),
            'precipitation_sum': np.random.uniform(0, 5, 100),
            'surface_temperature_celsius_max': np.random.uniform(10, 25, 100),
            'relative_humidity_percent_max': np.random.uniform(60, 85, 100),
        }, index=dates)
        return df
    
    def test_build_features_daily_training(self, sample_df_daily):
        """Test building features for training."""
        df_features, target_cols = build_features_daily(
            target='TURB',
            df_input=sample_df_daily,
            horizon=7,
            is_inference=False
        )
        
        assert isinstance(df_features, pd.DataFrame)
        assert isinstance(target_cols, list)
        assert len(target_cols) == 7
        assert all(f'TURB_t+{h}' in target_cols for h in range(1, 8))
    
    def test_build_features_daily_inference(self, sample_df_daily):
        """Test building features for inference."""
        forecast_df = pd.DataFrame({
            'precipitation_sum': np.random.uniform(0, 3, 7),
            'surface_temperature_celsius_max': np.random.uniform(12, 22, 7),
            'relative_humidity_percent_max': np.random.uniform(65, 80, 7),
        })
        
        df_features, target_cols = build_features_daily(
            target='TURB',
            df_input=sample_df_daily,
            horizon=7,
            is_inference=True,
            df_forecast=forecast_df
        )
        
        assert isinstance(df_features, pd.DataFrame)
        assert len(df_features) == 1  # Only last row for inference
    
    def test_build_features_daily_creates_lags(self, sample_df_daily):
        """Test that lags are created."""
        df_features, _ = build_features_daily(
            target='TURB',
            df_input=sample_df_daily,
            horizon=7,
            is_inference=False
        )
        
        # Check for lag features
        lag_features = [col for col in df_features.columns if 'lag' in col]
        assert len(lag_features) > 0
    
    def test_build_features_daily_creates_rolling(self, sample_df_daily):
        """Test that rolling features are created."""
        df_features, _ = build_features_daily(
            target='TURB',
            df_input=sample_df_daily,
            horizon=7,
            is_inference=False
        )
        
        # Check for rolling features
        rolling_features = [col for col in df_features.columns if 'roll' in col]
        assert len(rolling_features) > 0
    
    def test_build_features_daily_cot_target(self, sample_df_daily):
        """Test building features with COT target."""
        df_features, target_cols = build_features_daily(
            target='COT',
            df_input=sample_df_daily,
            horizon=7,
            is_inference=False
        )
        
        assert all(f'COT_t+{h}' in target_cols for h in range(1, 8))


class TestBuildFeaturesHourly:
    """Test build_features_hourly function."""
    
    @pytest.fixture
    def sample_df_hourly(self):
        """Create sample hourly DataFrame."""
        dates = pd.date_range('2023-01-01', periods=720, freq='h')
        df = pd.DataFrame({
            'TURB': np.random.uniform(2, 4, 720),
            'COT': np.random.uniform(4, 6, 720),
            'flow_primary': np.random.uniform(90, 110, 720),
            'precipitation_sum': np.random.uniform(0, 1, 720),
            'surface_temperature_celsius_max': np.random.uniform(10, 25, 720),
            'relative_humidity_percent_max': np.random.uniform(60, 85, 720),
        }, index=dates)
        return df
    
    def test_build_features_hourly_training(self, sample_df_hourly):
        """Test building hourly features for training."""
        df_features, target_cols = build_features_hourly(
            target='TURB',
            df_input=sample_df_hourly,
            horizon=24,
            is_inference=False
        )
        
        assert isinstance(df_features, pd.DataFrame)
        assert len(target_cols) == 24
    
    def test_build_features_hourly_inference(self, sample_df_hourly):
        """Test building hourly features for inference."""
        forecast_df = pd.DataFrame({
            'precipitation_sum': np.random.uniform(0, 0.5, 24),
            'surface_temperature_celsius_max': np.random.uniform(12, 22, 24),
            'relative_humidity_percent_max': np.random.uniform(65, 80, 24),
        })
        
        df_features, target_cols = build_features_hourly(
            target='TURB',
            df_input=sample_df_hourly,
            horizon=24,
            is_inference=True,
            df_forecast=forecast_df
        )
        
        assert len(df_features) == 1
    
    def test_build_features_hourly_cot_target(self, sample_df_hourly):
        """Test building hourly features with COT target."""
        df_features, target_cols = build_features_hourly(
            target='COT',
            df_input=sample_df_hourly,
            horizon=24,
            is_inference=False
        )
        
        assert all(f'COT_t+{h}' in target_cols for h in range(1, 25))


class TestRemoveSuddenSpikes:
    """Test remove_sudden_spikes function."""
    
    def test_remove_sudden_spikes_turb(self):
        """Test spike removal for TURB."""
        dates = pd.date_range('2023-01-01', periods=20, freq='h')
        values = [2.5] * 20
        values[10] = 50.0  # Sudden spike
        
        df = pd.DataFrame({
            'TURB': values
        }, index=dates)
        
        result = remove_sudden_spikes('TURB', df)
        
        assert isinstance(result, pd.DataFrame)
        assert 'TURB' in result.columns
        # Spike should be replaced
        assert result.iloc[10, 0] != 50.0
    
    def test_remove_sudden_spikes_cot(self):
        """Test spike removal for COT."""
        dates = pd.date_range('2023-01-01', periods=20, freq='h')
        values = [5.2] * 20
        values[10] = 20.0  # Sudden spike
        
        df = pd.DataFrame({
            'COT': values
        }, index=dates)
        
        result = remove_sudden_spikes('COT', df)
        
        assert isinstance(result, pd.DataFrame)
        assert 'COT' in result.columns
    
    def test_remove_sudden_spikes_with_nan(self):
        """Test spike removal with NaN values."""
        dates = pd.date_range('2023-01-01', periods=20, freq='h')
        values = [2.5] * 20
        values[5] = np.nan
        
        df = pd.DataFrame({
            'TURB': values
        }, index=dates)
        
        result = remove_sudden_spikes('TURB', df)
        
        assert isinstance(result, pd.DataFrame)
    
    def test_remove_sudden_spikes_no_spikes(self):
        """Test spike removal with no spikes."""
        dates = pd.date_range('2023-01-01', periods=20, freq='h')
        values = [2.5 + i * 0.01 for i in range(20)]
        
        df = pd.DataFrame({
            'TURB': values
        }, index=dates)
        
        result = remove_sudden_spikes('TURB', df)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(df)


class TestSearchOptuna:
    """Test search_optuna function."""
    
    @pytest.mark.slow
    def test_search_optuna_basic(self):
        """Test Optuna hyperparameter search."""
        from sklearn.model_selection import TimeSeriesSplit
        
        # Create sample data with multiple targets (multi-output)
        X = pd.DataFrame(np.random.randn(100, 10))
        y = pd.DataFrame({
            'target_1': np.random.randn(100),
            'target_2': np.random.randn(100),
            'target_3': np.random.randn(100),
        })
        
        tscv = TimeSeriesSplit(n_splits=2)
        
        best_params = search_optuna(tscv, X, y)
        
        assert isinstance(best_params, dict)
        assert 'n_estimators' in best_params
        assert 'learning_rate' in best_params
        assert 'num_leaves' in best_params
        assert best_params['n_estimators'] > 0
        assert best_params['learning_rate'] > 0


class TestSelectionFeatures:
    """Test selection_features function."""
    
    @pytest.mark.slow
    def test_selection_features_basic(self):
        """Test feature selection."""
        from sklearn.model_selection import TimeSeriesSplit
        
        # Create sample data with enough features
        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(150, 30))
        X.columns = [f'feature_{i}' for i in range(30)]
        
        # Add SHADOW_RANDOM_NOISE feature
        X['SHADOW_RANDOM_NOISE'] = np.random.normal(0, 1, 150)
        
        y = pd.DataFrame({
            'TURB_t+1': np.random.randn(150),
            'TURB_t+2': np.random.randn(150),
            'TURB_t+3': np.random.randn(150),
        })
        
        tscv = TimeSeriesSplit(n_splits=2)
        best_params = {
            'n_estimators': 50,
            'learning_rate': 0.1,
            'num_leaves': 20,
            'max_depth': 3,
            'min_child_samples': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 1.0,
            'reg_lambda': 1.0,
        }
        
        final_features = selection_features(
            target='TURB',
            horizon=3,
            tscv=tscv,
            X_trainval=X,
            y_trainval=y,
            best_params=best_params
        )
        
        assert isinstance(final_features, dict)
        assert 'TURB_t+1' in final_features
        assert isinstance(final_features['TURB_t+1'], list)
        assert len(final_features['TURB_t+1']) > 0
        # Shadow noise should not be in selected features
        assert 'SHADOW_RANDOM_NOISE' not in final_features['TURB_t+1']


class TestTrainModelsMultiHorizon:
    """Test train_models_multi_horizon function."""
    
    def test_train_models_multi_horizon(self):
        """Test multi-horizon model training."""
        # Create sample data with actual feature names
        np.random.seed(42)
        n_samples = 100
        n_features = 10
        
        X = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        
        y = pd.DataFrame({
            'TURB_t+1': np.random.randn(n_samples),
            'TURB_t+2': np.random.randn(n_samples),
            'TURB_t+3': np.random.randn(n_samples),
        })
        
        best_params = {
            'n_estimators': 50,
            'learning_rate': 0.1,
            'num_leaves': 20,
            'max_depth': 3,
            'min_child_samples': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 1.0,
            'reg_lambda': 1.0,
        }
        
        # Use actual feature names from X
        final_features = {
            'TURB_t+1': ['feature_0', 'feature_1', 'feature_2'],
            'TURB_t+2': ['feature_0', 'feature_1', 'feature_2'],
            'TURB_t+3': ['feature_0', 'feature_1', 'feature_2'],
        }
        
        models = train_models_multi_horizon(
            best_params=best_params,
            X_train=X,
            y_train=y,
            final_features=final_features,
            target='TURB',
            horizon=3
        )
        
        assert isinstance(models, dict)
        assert 1 in models
        assert 2 in models
        assert 3 in models
        # Check that models have predict method
        assert hasattr(models[1], 'predict')
        assert hasattr(models[2], 'predict')
        assert hasattr(models[3], 'predict')
    
    def test_train_models_multi_horizon_predictions(self):
        """Test that trained models can make predictions."""
        np.random.seed(42)
        n_samples = 100
        n_features = 10
        
        X = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        
        y = pd.DataFrame({
            'TURB_t+1': np.random.randn(n_samples),
            'TURB_t+2': np.random.randn(n_samples),
            'TURB_t+3': np.random.randn(n_samples),
        })
        
        best_params = {
            'n_estimators': 50,
            'learning_rate': 0.1,
            'num_leaves': 20,
            'max_depth': 3,
            'min_child_samples': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 1.0,
            'reg_lambda': 1.0,
        }
        
        final_features = {
            'TURB_t+1': ['feature_0', 'feature_1', 'feature_2'],
            'TURB_t+2': ['feature_0', 'feature_1', 'feature_2'],
            'TURB_t+3': ['feature_0', 'feature_1', 'feature_2'],
        }
        
        models = train_models_multi_horizon(
            best_params=best_params,
            X_train=X,
            y_train=y,
            final_features=final_features,
            target='TURB',
            horizon=3
        )
        
        # Test predictions
        X_test = X.iloc[:5]
        for h in range(1, 4):
            preds = models[h].predict(X_test[final_features[f'TURB_t+{h}']])
            assert len(preds) == 5
            assert all(isinstance(p, (int, float, np.number)) for p in preds)
