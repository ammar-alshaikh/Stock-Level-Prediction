"""
Simplified Forecasting and Stock Calculation - Combined into One File
"""
import logging
import math
from typing import Dict, Tuple, Optional, List, Any
import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import warnings

import config

# Suppress Prophet warnings
warnings.filterwarnings('ignore', category=UserWarning, module='prophet')
logging.getLogger('prophet').setLevel(logging.WARNING)
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


class ForecastingEngine:
    """Prophet-based forecasting engine with fallback logic"""
    
    def __init__(self):
        """Initialize forecasting engine"""
        self.prophet_config = config.PROPHET_CONFIG.copy()
    
    def forecast_demand(self, sku_data: Dict[str, pd.DataFrame], 
                       sku_stats: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        """Forecast demand for all SKUs"""
        logger.info(f"Starting demand forecasting for {len(sku_data)} SKUs")
        
        forecast_results = {}
        prophet_success = 0
        fallback_used = 0
        
        for sku, df in sku_data.items():
            try:
                logger.debug(f"Forecasting demand for SKU: {sku}")
                
                # Get forecast result
                forecast_result = self._forecast_sku(sku, df, sku_stats.get(sku, {}))
                
                if forecast_result:
                    forecast_results[sku] = forecast_result
                    
                    if forecast_result['method'] == 'prophet':
                        prophet_success += 1
                    else:
                        fallback_used += 1
                else:
                    logger.error(f"Failed to forecast demand for SKU: {sku}")
                    
            except Exception as e:
                logger.error(f"Error forecasting SKU {sku}: {str(e)}")
                continue
        
        logger.info(f"Forecasting completed: {prophet_success} Prophet, {fallback_used} fallback, "
                   f"{len(forecast_results)} total successful")
        
        return forecast_results
    
    def _forecast_sku(self, sku: str, df: pd.DataFrame, 
                     stats: Dict[str, float]) -> Optional[Dict[str, float]]:
        """Forecast demand for a single SKU"""
        try:
            # Check if we have enough data for Prophet
            if len(df) >= config.MIN_DATA_DAYS and self._should_use_prophet(df, stats):
                result = self._prophet_forecast(sku, df, stats)
                if result:
                    return result
            
            # Fallback to rolling average
            return self._fallback_forecast(sku, df, stats)
            
        except Exception as e:
            logger.error(f"Error in _forecast_sku for {sku}: {str(e)}")
            return None
    
    def _should_use_prophet(self, df: pd.DataFrame, stats: Dict[str, float]) -> bool:
        """Determine if Prophet should be used or fallback method"""
        try:
            # Check for minimum non-zero consumption days
            non_zero_ratio = (df['y'] > 0).mean()
            if non_zero_ratio < 0.05:  # Less than 5% non-zero days
                return False
            
            # Check for recent activity (last 30 days)
            recent_consumption = df.tail(30)['y'].sum()
            if recent_consumption == 0:
                return False
            
            # Check if data is too old (no data in last 60 days)
            recent_60_days = df.tail(60)['y'].sum()
            if recent_60_days == 0:
                return False
            
            # Check for sufficient variance
            if stats.get('std', 0) <= 0:
                return False
            
            return True
            
        except Exception as e:
            logger.debug(f"Error in _should_use_prophet: {str(e)}")
            return False
    
    def _prophet_forecast(self, sku: str, df: pd.DataFrame, 
                         stats: Dict[str, float]) -> Optional[Dict[str, float]]:
        """Generate forecast using Prophet"""
        try:
            # Prepare data for Prophet
            prophet_df = df.copy()
            
            # Handle zero values - Prophet works better with small positive values
            prophet_df['y'] = prophet_df['y'].replace(0, 0.001)
            
            # Initialize Prophet model
            model = Prophet(**self.prophet_config)
            
            # Add custom seasonalities if needed
            if len(df) > 365:  # Only if we have enough data
                model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
            
            # Fit the model
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(prophet_df)
            
            # Make future dataframe for 1 day ahead
            future = model.make_future_dataframe(periods=1, freq='D')
            
            # Generate forecast
            forecast = model.predict(future)
            
            # Get the forecasted value for tomorrow
            forecast_value = max(0, forecast.iloc[-1]['yhat'])  # Ensure non-negative
            
            # Calculate prediction interval width as uncertainty measure
            prediction_interval = forecast.iloc[-1]['yhat_upper'] - forecast.iloc[-1]['yhat_lower']
            uncertainty = max(0, prediction_interval / 2)
            
            # Calculate residuals and accuracy metrics
            residuals = self._calculate_residuals(model, prophet_df)
            residual_std = np.std(residuals) if len(residuals) > 0 else stats.get('std', 0)
            
            # Calculate accuracy metrics
            accuracy_metrics = self._calculate_accuracy_metrics(model, prophet_df)
            
            logger.debug(f"SKU {sku}: Prophet forecast = {forecast_value:.2f}, "
                        f"MAE = {accuracy_metrics.get('mae', 0):.2f}, "
                        f"MAPE = {accuracy_metrics.get('mape', 0):.1%}")
            
            return {
                'daily_forecast': forecast_value,
                'daily_std': max(residual_std, uncertainty, stats.get('std', 0)),
                'method': 'prophet',
                'confidence': self._calculate_confidence(residuals, stats),
                'trend': forecast.iloc[-1].get('trend', 0),
                'seasonal': forecast.iloc[-1].get('seasonal', 0),
                'accuracy_metrics': accuracy_metrics,
                'model_performance': self._evaluate_model_performance(model, prophet_df)
            }
            
        except Exception as e:
            logger.debug(f"Prophet forecast failed for SKU {sku}: {str(e)}")
            return None
    
    def _fallback_forecast(self, sku: str, df: pd.DataFrame, 
                          stats: Dict[str, float]) -> Dict[str, float]:
        """Generate forecast using rolling average fallback"""
        try:
            # Use rolling average based on available data
            rolling_days = min(config.FALLBACK_ROLLING_DAYS, len(df))
            recent_data = df.tail(rolling_days)['y']
            
            # Calculate rolling average
            daily_forecast = recent_data.mean()
            
            # Calculate standard deviation
            daily_std = max(recent_data.std(), stats.get('std', 0))
            
            # If std is still 0, use a small default based on mean
            if daily_std <= 0:
                daily_std = max(0.1, daily_forecast * 0.1)
            
            logger.debug(f"SKU {sku}: Fallback forecast = {daily_forecast:.2f} (rolling {rolling_days} days)")
            
            return {
                'daily_forecast': daily_forecast,
                'daily_std': daily_std,
                'method': 'rolling_average',
                'confidence': 0.7,  # Lower confidence for fallback method
                'rolling_days': rolling_days
            }
            
        except Exception as e:
            logger.error(f"Fallback forecast failed for SKU {sku}: {str(e)}")
            # Last resort - use overall mean
            return {
                'daily_forecast': stats.get('mean', 0.1),
                'daily_std': max(stats.get('std', 0.1), 0.1),
                'method': 'mean_fallback',
                'confidence': 0.5
            }
    
    def _calculate_residuals(self, model: Prophet, df: pd.DataFrame) -> np.ndarray:
        """Calculate residuals for model evaluation"""
        try:
            # Generate in-sample predictions
            forecast = model.predict(df)
            
            # Calculate residuals
            residuals = df['y'] - forecast['yhat']
            
            return residuals.values
            
        except Exception as e:
            logger.debug(f"Error calculating residuals: {str(e)}")
            return np.array([])
    
    def _calculate_accuracy_metrics(self, model: Prophet, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate accuracy metrics for the model"""
        try:
            # Generate in-sample predictions
            forecast = model.predict(df)
            
            # Calculate metrics
            y_true = df['y'].values
            y_pred = forecast['yhat'].values
            
            mae = mean_absolute_error(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            mape = mean_absolute_percentage_error(y_true, y_pred)
            
            return {
                'mae': float(mae),
                'mse': float(mse),
                'mape': float(mape)
            }
            
        except Exception as e:
            logger.debug(f"Error calculating accuracy metrics: {str(e)}")
            return {'mae': 0.0, 'mse': 0.0, 'mape': 0.0}
    
    def _evaluate_model_performance(self, model: Prophet, df: pd.DataFrame) -> Dict[str, Any]:
        """Evaluate overall model performance"""
        try:
            # Basic performance metrics
            performance = {
                'training_data_points': len(df),
                'model_parameters': len(model.params),
                'seasonality_detected': bool(model.seasonalities)
            }
            
            return performance
            
        except Exception as e:
            logger.debug(f"Error evaluating model performance: {str(e)}")
            return {}
    
    def _calculate_confidence(self, residuals: np.ndarray, stats: Dict[str, float]) -> float:
        """Calculate confidence score based on residuals and data quality"""
        try:
            if len(residuals) == 0:
                return 0.6  # Default confidence
            
            # Calculate metrics
            mape = np.mean(np.abs(residuals)) / max(stats.get('mean', 1), 0.1)
            
            # Base confidence on error rate
            if mape < 0.1:
                confidence = 0.9
            elif mape < 0.3:
                confidence = 0.8
            elif mape < 0.5:
                confidence = 0.7
            else:
                confidence = 0.6
            
            # Adjust based on data quality
            non_zero_ratio = stats.get('non_zero_days', 0) / max(stats.get('total_days', 1), 1)
            confidence *= (0.5 + 0.5 * non_zero_ratio)  # Penalize sparse data
            
            return max(0.3, min(0.95, confidence))  # Clamp between 0.3 and 0.95
            
        except Exception as e:
            logger.debug(f"Error calculating confidence: {str(e)}")
            return 0.6


class StockCalculator:
    """Calculate minimum and maximum stock levels based on demand forecasts"""
    
    def __init__(self):
        """Initialize stock calculator with configuration"""
        self.lead_time = config.LEAD_TIME_DAYS
        self.service_level_z = config.SERVICE_LEVEL_Z_SCORE
    
    def calculate_stock_levels(self, forecast_results: Dict[str, Dict[str, float]]) -> List[Dict[str, Any]]:
        """Calculate minimum and maximum stock levels for all SKUs"""
        logger.info(f"Calculating stock levels for {len(forecast_results)} SKUs")
        
        stock_levels = []
        
        for sku, forecast in forecast_results.items():
            try:
                stock_level = self._calculate_sku_stock_level(sku, forecast)
                if stock_level:
                    stock_levels.append(stock_level)
                else:
                    logger.error(f"Failed to calculate stock level for SKU: {sku}")
                    
            except Exception as e:
                logger.error(f"Error calculating stock level for SKU {sku}: {str(e)}")
                continue
        
        logger.info(f"Successfully calculated stock levels for {len(stock_levels)} SKUs")
        return stock_levels
    
    def _calculate_sku_stock_level(self, sku: str, forecast: Dict[str, float]) -> Dict[str, Any]:
        """Calculate stock levels for a single SKU"""
        try:
            # Extract forecast data
            daily_forecast = forecast.get('daily_forecast', 0)
            daily_std = forecast.get('daily_std', 0)
            
            # Ensure positive values
            daily_forecast = max(0, daily_forecast)
            daily_std = max(0, daily_std)
            
            # If std is 0, use a minimum based on forecast
            if daily_std <= 0:
                daily_std = max(0.1, daily_forecast * 0.1)
            
            # Calculate safety stock components
            safety_stock = self._calculate_safety_stock(daily_std)
            cycle_stock = self._calculate_cycle_stock(daily_forecast)
            
            # Calculate final stock levels
            min_level = self._calculate_min_level(safety_stock)
            max_level = self._calculate_max_level(safety_stock, cycle_stock, min_level)
            
            # Log calculation details
            logger.debug(f"SKU {sku}: forecast={daily_forecast:.2f}, std={daily_std:.2f}, "
                        f"safety={safety_stock:.2f}, cycle={cycle_stock:.2f}, "
                        f"min={min_level}, max={max_level}")
            
            return {
                'SKU': sku,
                'MinLevel': min_level,
                'MaxLevel': max_level,
                'DailyForecast': round(daily_forecast, 2),
                'DailyStd': round(daily_std, 2),
                'SafetyStock': round(safety_stock, 2),
                'CycleStock': round(cycle_stock, 2),
                'Method': forecast.get('method', 'unknown'),
                'Confidence': round(forecast.get('confidence', 0), 2)
            }
            
        except Exception as e:
            logger.error(f"Error in _calculate_sku_stock_level for {sku}: {str(e)}")
            return None
    
    def _calculate_safety_stock(self, daily_std: float) -> float:
        """Calculate safety stock using service level and lead time"""
        try:
            # Standard safety stock formula
            safety_stock = self.service_level_z * daily_std * math.sqrt(self.lead_time)
            
            # Ensure minimum safety stock
            safety_stock = max(0.1, safety_stock)
            
            return safety_stock
            
        except Exception as e:
            logger.error(f"Error calculating safety stock: {str(e)}")
            return 1.0  # Default fallback
    
    def _calculate_cycle_stock(self, daily_forecast: float) -> float:
        """Calculate cycle stock based on average demand during lead time"""
        try:
            cycle_stock = daily_forecast * self.lead_time
            
            # Ensure minimum cycle stock
            cycle_stock = max(0, cycle_stock)
            
            return cycle_stock
            
        except Exception as e:
            logger.error(f"Error calculating cycle stock: {str(e)}")
            return 0.0  # Default fallback
    
    def _calculate_min_level(self, safety_stock: float) -> int:
        """Calculate minimum stock level"""
        try:
            min_level = math.ceil(safety_stock / 2)
            
            # Ensure minimum of 1
            min_level = max(1, min_level)
            
            return min_level
            
        except Exception as e:
            logger.error(f"Error calculating min level: {str(e)}")
            return 1  # Default fallback
    
    def _calculate_max_level(self, safety_stock: float, cycle_stock: float, min_level: int) -> int:
        """Calculate maximum stock level"""
        try:
            max_level = math.ceil(safety_stock + cycle_stock)
            
            # Ensure max is at least min + 1
            max_level = max(min_level + 1, max_level)
            
            return max_level
            
        except Exception as e:
            logger.error(f"Error calculating max level: {str(e)}")
            return min_level + 1  # Default fallback
