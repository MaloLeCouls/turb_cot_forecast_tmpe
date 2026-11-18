import dataclasses
from datetime import datetime
import json
import pytest
import pandas as pd
import numpy as np
from turb_cot_forecast_tmpe.schemas.data_pred import Pred
from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp
from turb_cot_forecast_tmpe.schemas.data_weather import Weather
from turb_cot_forecast_tmpe.utils.utils import (
    DAILY_CLEANING,
    HOURLY_CLEANING,
    build_features_daily,
    build_features_hourly,
    clean_water_temp,
    flag_flatline,
    flag_out_of_range,
    flag_spikes,
    remove_sudden_spikes,
    search_optuna,
    selection_features,
    train_models_multi_horizon,
    water_temp_to_series,
    fit_diurnal_profile,
    diurnal_offset,
    hourly_forecast,
    residual_bounds,
    bulletins_to_series,
    daily_features,
    preds_to_json,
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


class TestWaterTempToSeries:
    """Test water_temp_to_series function."""

    def test_to_series_grille_horaire(self):
        """Vérifie l'arrondi à l'heure pleine ('h') et l'apparition d'un NaN sur l'heure manquante (02:00)."""
        objets = [
            WaterTemp(measure_timestamp=datetime(2020, 1, 1, 0, 0), value=10.0),
            WaterTemp(measure_timestamp=datetime(2020, 1, 1, 1, 30), value=11.0),
            WaterTemp(measure_timestamp=datetime(2020, 1, 1, 3, 0), value=12.0),
        ]

        serie = water_temp_to_series(objets, freq="h")

        index_attendu = pd.date_range("2020-01-01 00:00", "2020-01-01 03:00", freq="h")
        assert list(serie.index) == list(index_attendu)
        np.testing.assert_array_equal(serie.to_numpy(), [10.0, 11.0, np.nan, 12.0])

    def test_to_series_doublon(self):
        """Vérifie qu'en cas de deux mesures à la même heure, seule la première est gardée."""
        objets = [
            WaterTemp(measure_timestamp=datetime(2020, 1, 1, 5, 0), value=7.0),
            WaterTemp(measure_timestamp=datetime(2020, 1, 1, 5, 0), value=8.0),
        ]

        serie = water_temp_to_series(objets, freq="h")

        assert len(serie) == 1
        assert serie.iloc[0] == 7.0

    def test_to_series_journalier(self):
        """Vérifie qu'en journalier ('D'), des mesures prises à 06:00 sont bien ramenées à minuit (00:00)."""
        objets = [
            WaterTemp(measure_timestamp=datetime(2020, 1, 1, 6, 0), value=6.01352),
            WaterTemp(measure_timestamp=datetime(2020, 1, 2, 6, 0), value=5.70417),
        ]

        serie = water_temp_to_series(objets, freq="D")

        assert list(serie.index) == [datetime(2020, 1, 1, 0, 0), datetime(2020, 1, 2, 0, 0)]
        np.testing.assert_allclose(serie.to_numpy(), [6.01352, 5.70417])


class TestWaterTempCleaning:
    """Test water temperature cleaning rules."""

    def test_cleaning_gele(self):
        """Vérifie que les seuils de nettoyage ne peuvent pas être modifiés après coup."""
        with pytest.raises(dataclasses.FrozenInstanceError):
            HOURLY_CLEANING.min_c = 3

    def test_cleaning_journalier(self):
        """Vérifie les seuils spécifiques au pas journalier."""
        assert DAILY_CLEANING.spike_guard is False
        assert DAILY_CLEANING.flatline_min_run == 5

    def test_flag_out_of_range(self):
        """Rejette hors de [min_c ; max_c] sans marquer les NaN."""
        serie = pd.Series([0.0, 12.3, 60.0, -291666.0, np.nan])
        masque = flag_out_of_range(serie, 0.5, 50.0)
        assert list(masque) == [True, False, True, True, False]

    def test_flag_spikes_hampel(self):
        """Détecte un pic par la médiane glissante centrée malgré un voisin NaN."""
        index = pd.date_range("2020-01-15 10:00", periods=7, freq="h")
        serie = pd.Series([8.5, 8.546, 8.6, 9.786, np.nan, 8.7, 8.7], index=index)
        masque = flag_spikes(serie, 0.5, 0.35, 7)
        assert list(masque) == [False, False, False, True, False, False, False]

    def test_flag_spikes_isole(self):
        """Détecte un aller-retour isolé trop petit pour Hampel."""
        index = pd.date_range("2020-02-28 09:00", periods=7, freq="h")
        serie = pd.Series([8.416, 8.302, 8.3, 8.702, 8.3, 8.3, 8.259], index=index)
        masque = flag_spikes(serie, 0.5, 0.35, 7)
        assert list(masque) == [False, False, False, True, False, False, False]

    def test_flag_flatline(self):
        """Rejette une plage d'au moins min_run valeurs identiques consécutives ; un NaN coupe la plage."""
        serie = pd.Series([5.0, 5.0, 5.0, np.nan, 5.0, 5.0, 6.0])
        masque = flag_flatline(serie, 3)
        assert list(masque) == [True, True, True, False, False, False, False]

    def test_clean_tout_fige(self):
        """60 heures identiques avec HOURLY_CLEANING doivent être entièrement rejetées."""
        index = pd.date_range("2025-01-01", periods=60, freq="h")
        serie = pd.Series([12.0] * 60, index=index)
        propre = clean_water_temp(serie, HOURLY_CLEANING)
        assert propre.notna().sum() == 0

    def test_clean_journalier_sans_pics(self):
        """Un saut de 14.0 est gardé en journalier (DAILY_CLEANING) mais rejeté en horaire (HOURLY_CLEANING)."""
        valeurs = [10.0, 10.1, 14.0, 10.2, 10.3, 10.4, 10.5]
        serie_j = pd.Series(valeurs, index=pd.date_range("2025-01-01", periods=7, freq="D"))
        serie_h = pd.Series(valeurs, index=pd.date_range("2025-01-01", periods=7, freq="h"))

        assert clean_water_temp(serie_j, DAILY_CLEANING).iloc[2] == 14.0
        assert pd.isna(clean_water_temp(serie_h, HOURLY_CLEANING).iloc[2])


class TestWaterTempHourly:
    """Test hourly water temperature model utilities."""

    def test_profil_diurne(self):
        """Vérifie le calcul de P[heure, mois - 1] et le remplissage à 0 des mois absents."""
        index = pd.date_range("2025-07-01 00:00", periods=48, freq="h")
        serie = pd.Series(10.0, index=index)
        serie[serie.index.hour == 14] = 11.0

        profil = fit_diurnal_profile(serie)

        assert profil.shape == (24, 12)
        assert profil[14, 6] == pytest.approx(0.9583, abs=1e-4)
        assert profil[3, 6] == pytest.approx(-0.0417, abs=1e-4)
        assert profil[3, 0] == 0.0

    def test_diurnal_offset(self):
        """Vérifie la lecture vectorisée de P[heure, mois - 1] sur plusieurs horodatages."""
        index = pd.date_range("2025-07-01 00:00", periods=48, freq="h")
        serie = pd.Series(10.0, index=index)
        serie[serie.index.hour == 14] = 11.0
        profil = fit_diurnal_profile(serie)

        horodatages = pd.DatetimeIndex(["2025-07-01 14:00", "2025-07-01 03:00"])
        offsets = diurnal_offset(profil, horodatages)

        assert offsets == pytest.approx([0.9583, -0.0417], abs=1e-4)

    def test_hourly_forecast_h6(self):
        """À 08:00 (10 °C), prévoir H+6 (14:00) redonne 10 - (-1/24) + (23/24) = 11.0 °C."""
        index = pd.date_range("2025-07-01 00:00", periods=48, freq="h")
        serie = pd.Series(10.0, index=index)
        serie[serie.index.hour == 14] = 11.0
        profil = fit_diurnal_profile(serie)

        origines = pd.DatetimeIndex(["2025-07-01 08:00"])
        preds = hourly_forecast(serie, profil, origines, horizon=6)

        assert preds == pytest.approx([11.0], abs=1e-4)

    def test_hourly_forecast_h24(self):
        """À H+24 dans le même mois, les décalages s'annulent et on retrouve T(origine)."""
        index = pd.date_range("2025-07-01 00:00", periods=48, freq="h")
        serie = pd.Series(10.0, index=index)
        serie[serie.index.hour == 14] = 11.0
        profil = fit_diurnal_profile(serie)

        preds = hourly_forecast(serie, profil, serie.index, horizon=24)

        assert preds == pytest.approx(serie.to_numpy(), abs=1e-12)

    def test_residual_bounds_quantiles(self):
        """Vérifie l'interpolation des quantiles 2.5 % et 97.5 % sur 5 résidus."""
        bornes = residual_bounds([-0.2, -0.1, 0.0, 0.1, 0.3])
        assert bornes == pytest.approx([-0.19, 0.28])

    def test_residual_bounds_ignore_nan(self):
        """Vérifie que les NaN sont ignorés sans modifier les bornes."""
        bornes = residual_bounds([-0.2, -0.1, np.nan, 0.0, 0.1, 0.3])
        assert bornes == pytest.approx([-0.19, 0.28])

    def test_residual_bounds_types_python(self):
        """Vérifie que le résultat est une liste de float Python."""
        bornes = residual_bounds([-0.2, -0.1, 0.0, 0.1, 0.3])
        assert isinstance(bornes, list)
        assert type(bornes[0]) is float
        assert type(bornes[1]) is float


class TestWaterTempDaily:
    """Test daily water temperature model utilities."""

    def test_bulletins_dernier_recu(self):
        # Multiple entries for the same target date (unsorted dates + duplicate target) -> keep last in list order
        w1 = Weather(
            precipitation_sum=0.0,
            surface_temperature_celsius_max=25.0,
            measure_timestamp=datetime(2025, 7, 15),
            surface_temperature_celsius_mean=20.0,
        )
        w2 = Weather(
            precipitation_sum=0.0,
            surface_temperature_celsius_max=24.0,
            measure_timestamp=datetime(2025, 7, 14),
            surface_temperature_celsius_mean=19.5,
        )
        w3 = Weather(
            precipitation_sum=0.0,
            surface_temperature_celsius_max=25.0,
            measure_timestamp=datetime(2025, 7, 15),
            surface_temperature_celsius_mean=21.4,
        )
        # Entry without surface_temperature_celsius_mean should be ignored
        w4 = Weather(
            precipitation_sum=0.0,
            surface_temperature_celsius_max=25.0,
            measure_timestamp=datetime(2025, 7, 15),
            surface_temperature_celsius_mean=None,
        )
        serie = bulletins_to_series([w1, w2, w3, w4])
        assert len(serie) == 2
        assert isinstance(serie.index, pd.DatetimeIndex)
        assert list(serie.index) == [pd.Timestamp("2025-07-14"), pd.Timestamp("2025-07-15")]
        assert serie.loc[pd.Timestamp("2025-07-15")] == 21.4

    def test_bulletins_vides(self):
        serie = bulletins_to_series([])
        assert serie.empty
        assert isinstance(serie.index, pd.DatetimeIndex)
        assert serie.index.name == "cible"

    def test_bulletins_meteo_reelle(self):
        # real observed weather series
        w1 = Weather(
            precipitation_sum=0.0,
            surface_temperature_celsius_max=25.0,
            measure_timestamp=datetime(2025, 7, 14),
            surface_temperature_celsius_mean=20.5,
        )
        w2 = Weather(
            precipitation_sum=0.0,
            surface_temperature_celsius_max=26.0,
            measure_timestamp=datetime(2025, 7, 15),
            surface_temperature_celsius_mean=21.4,
        )
        serie = bulletins_to_series([w1, w2])
        assert len(serie) == 2
        assert isinstance(serie.index, pd.DatetimeIndex)
        assert serie.loc[pd.Timestamp("2025-07-15")] == 21.4

        # test daily_features with real weather series
        index = pd.date_range("2025-07-12", "2025-07-14", freq="D")
        water = pd.Series([19.0, 20.0, 21.0], index=index)
        features = daily_features(water, serie, horizon=1)
        row = features.loc["2025-07-14"].to_numpy()
        expected = [21.4, 20.0, 19.0, 0.0, -1.0]
        assert row == pytest.approx(expected, abs=1e-9)

    def test_daily_features_ligne(self):
        index = pd.date_range("2025-07-12", "2025-07-14", freq="D")
        water = pd.Series([19.0, 20.0, 21.0], index=index)
        bulletins = pd.Series(
            [21.4],
            index=pd.DatetimeIndex([pd.Timestamp("2025-07-15")], name="cible"),
        )
        features = daily_features(water, bulletins, horizon=1)
        row = features.loc["2025-07-14"].to_numpy()
        expected = [21.4, 20.0, 19.0, 0.0, -1.0]
        assert row == pytest.approx(expected, abs=1e-9)

    def test_hourly_to_daily_series(self):
        from datetime import timedelta
        from turb_cot_forecast_tmpe.utils.utils import hourly_to_daily_series
        base = datetime(2025, 1, 1, 0, 0)
        # 48 hours of varying temperature (to avoid flatline detection)
        objs = [WaterTemp(measure_timestamp=base + timedelta(hours=i), value=15.0 + 0.1 * np.sin(i)) for i in range(48)]
        d_series = hourly_to_daily_series(objs)
        assert len(d_series) == 2
        assert d_series.iloc[0] == pytest.approx(15.0, abs=0.1)
        assert d_series.iloc[1] == pytest.approx(15.0, abs=0.1)

        # Test min_hours threshold (18h)
        # Day 1: 18 hours -> valid
        # Day 2: 17 hours -> NaN
        base2 = datetime(2025, 2, 1, 0, 0)
        objs_thresh = [
            WaterTemp(measure_timestamp=base2 + timedelta(hours=i), value=14.0 + 0.1 * np.sin(i))
            for i in range(18)
        ] + [
            WaterTemp(measure_timestamp=base2 + timedelta(days=1, hours=i), value=14.0 + 0.1 * np.sin(i))
            for i in range(17)
        ]
        d_series_thresh = hourly_to_daily_series(objs_thresh, min_hours=18)
        assert pd.notna(d_series_thresh.iloc[0])
        assert pd.isna(d_series_thresh.iloc[1])

    def test_preds_to_json(self):
        p1 = Pred(
            prediction_date=datetime(2025, 7, 15, 9, 0),
            predicted_date=datetime(2025, 7, 15, 9, 0),
            time_horizon_in_days=0,
            pred=23.5,
            lower_bound_95=22.8,
            upper_bound_95=24.2,
        )
        p2 = Pred(
            prediction_date=datetime(2025, 7, 15, 9, 0),
            predicted_date=datetime(2025, 7, 15, 10, 0),
            time_horizon_in_days=0,
            pred=23.7,
            lower_bound_95=23.0,
            upper_bound_95=24.4,
        )
        res = preds_to_json([p1, p2])
        data = json.loads(res)
        assert len(data) == 2
        assert data[0]["prediction_date"] == "2025-07-15T09:00:00"
        assert data[0]["pred"] == 23.5
        assert data[1]["predicted_date"] == "2025-07-15T10:00:00"


